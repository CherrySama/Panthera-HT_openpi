# This regression test directly exercises the pinned LeRobot override points.
# ruff: noqa: SLF001

from types import SimpleNamespace

import datasets
import jax
import numpy as np
import torch

from openpi.training import data_loader
from openpi.training.data_loader import ColumnCompatibleHfDataset
from openpi.training.data_loader import CompatibleLeRobotDataset


def test_column_queries_preserve_action_padding_and_video_timestamps():
    reader = CompatibleLeRobotDataset.__new__(CompatibleLeRobotDataset)
    reader.hf_dataset = datasets.Dataset.from_dict(
        {"actions": [[1.0, 2.0], [3.0, 4.0]], "timestamp": [0.0, 0.1]}
    ).with_format("torch")
    reader.meta = SimpleNamespace(video_keys=["camera"])
    result = reader._query_hf_dataset({"actions": [0, 1, 1], "camera": [0, 1]})
    assert set(result) == {"actions"}
    torch.testing.assert_close(result["actions"], torch.tensor([[1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]))
    timestamps = reader._get_query_timestamps(0.5, {"camera": [0, 1, 1]})
    torch.testing.assert_close(torch.tensor(timestamps["camera"]), torch.tensor([0.0, 0.1, 0.1]))
    assert reader._get_query_timestamps(0.5) == {"camera": [0.5]}


def test_numeric_column_queries_do_not_decode_unrelated_images():
    source = datasets.Dataset.from_dict({"timestamp": [0.0, 0.1], "image": ["unused", "unused"]})
    dataset = ColumnCompatibleHfDataset(source.data)

    def transform(batch):
        assert "image" not in batch, "Numeric query unexpectedly decoded camera data"
        return {key: [torch.tensor(value) for value in values] for key, values in batch.items()}

    dataset.set_transform(transform)
    torch.testing.assert_close(torch.stack(dataset["timestamp"]), torch.tensor([0.0, 0.1]))
    reader = CompatibleLeRobotDataset.__new__(CompatibleLeRobotDataset)
    reader.hf_dataset = dataset
    reader.meta = SimpleNamespace(video_keys=[])
    torch.testing.assert_close(reader._query_hf_dataset({"timestamp": [1, 1]})["timestamp"], torch.tensor([0.1, 0.1]))


def test_lerobot_dataset_selection(monkeypatch):
    assert data_loader._lerobot_dataset_cls() is CompatibleLeRobotDataset

    class NativeDataset:
        pass

    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDataset", NativeDataset)
    assert data_loader._lerobot_dataset_cls() is NativeDataset


def test_pytorch_collates_tensors_before_pinning():
    items = [{"image": {"left": np.ones((2, 3), dtype=np.uint8)}, "mask": np.True_}] * 2
    loader = data_loader.TorchDataLoader(items, local_batch_size=2, framework="pytorch", pin_memory=True)
    assert loader.torch_loader.pin_memory
    batch = next(iter(loader.torch_loader))
    assert all(isinstance(leaf, torch.Tensor) for leaf in jax.tree.leaves(batch))
    assert batch["image"]["left"].shape == (2, 2, 3)
    assert batch["mask"].dtype == torch.bool

    jax_loader = data_loader.TorchDataLoader(items, local_batch_size=2, framework="jax")
    arrays = next(iter(jax_loader.torch_loader))
    assert all(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves(arrays))


def test_resume_epoch_matches_continuous_shuffle():
    def batches(start_epoch, count):
        loader = data_loader.TorchDataLoader(
            range(12),
            local_batch_size=4,
            shuffle=True,
            seed=17,
            start_epoch=start_epoch,
            num_batches=count,
            framework="pytorch",
        )
        return torch.cat(list(loader))

    continuous = batches(0, 9)
    assert not torch.equal(continuous[:12], continuous[24:])
    torch.testing.assert_close(batches(2, 3), continuous[24:])
    torch.testing.assert_close(continuous[24:], torch.randperm(12, generator=torch.Generator().manual_seed(19)))


def test_resume_distributed_sampler_epoch():
    dataset = range(16)
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=2, rank=1, seed=17)
    loader = data_loader.TorchDataLoader(dataset, local_batch_size=2, sampler=sampler, framework="pytorch")
    wrapped = data_loader.DataLoaderImpl(None, loader)
    assert len(wrapped) == 4
    wrapped.set_start_epoch(9 // len(wrapped))
    iterator = iter(loader)
    next(iterator)
    assert sampler.epoch == 2
    for _ in range(len(wrapped)):
        next(iterator)
    assert sampler.epoch == 3
