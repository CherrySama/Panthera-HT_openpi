# 导出合并后的 PyTorch 权重

`scripts/merge_lora_checkpoint.py` 用于本项目 `train_pytorch.py` 保存的完整 LoRA checkpoint
（同时包含基座权重、`lora_A` 和 `lora_B`）。不支持仅含适配器的 `adapter.safetensors`。

PyTorch 训练请使用普通 Gemma variant、默认的 `nnx.Nothing()` 和正数 `pytorch_lora_rank`。
JAX 的 `get_freeze_filter()` 根据 variant 选择要冻结的语言模型或动作专家参数，通常保留投影头可训练。
PyTorch LoRA 默认只训练两个 Gemma 的适配器，冻结视觉塔和投影头。设置
`pytorch_lora_train_heads=True` 可额外训练 `action_in_proj`、`action_out_proj`，
以及 π0.5 的 `time_mlp_*` 或 π0 的 `state_proj` 和 `action_time_mlp_*`。合并时会保留这些权重。

将 `CONFIG_NAME`、`EXPERIMENT` 和步数替换为训练时使用的值，在项目根目录运行

```bash
python scripts/merge_lora_checkpoint.py \
  --checkpoint-dir checkpoints/CONFIG_NAME/EXPERIMENT/16000 \
  --output-dir exports/CONFIG_NAME/EXPERIMENT/16000
```

`--checkpoint-dir` 也可以指向实验目录；脚本会选择其中含 `model.safetensors` 的最大数字步数目录，
忽略 `tmp_*`。训练程序在完整保存后才将临时目录改为数字目录。导出会固定使用启动时选中的一步。
LoRA checkpoint 的 safetensors 文件头记录 `pytorch_lora_alpha` 和 `pytorch_lora_rank`。
脚本优先读取文件头的 alpha，若显式传入的 `--lora-alpha` 与之冲突则报错。
旧 checkpoint 缺少 alpha 时，必须追加训练时的值，例如 `--lora-alpha 32`。rank 从每层矩阵形状读取。
脚本不读取 pickle 格式的训练元数据，也不猜测 alpha。

脚本仅使用 CPU，默认使用 4 个线程，可用 `--num-threads` 调整。合并公式为
`W_merged = W + (alpha / rank) * (B @ A)`，乘法和加法在 FP32 中完成。
默认 `--dtype preserve` 保留每个基座张量原有精度，BF16 权重会产生正常的舍入误差；
`--dtype float32` 可保留 FP32 合并结果，但文件和内存占用会增大。
本项目的 policy 加载流程还会将部分参数转为 BF16，FP32 导出不代表推理全程使用 FP32。

输出目录包含：

- `model.safetensors`：移除所有 LoRA 参数的完整权重，保留共享权重映射。
- `assets/`：原 checkpoint 的归一化数据（如果存在）。
- `export_manifest.json`：来源步数、alpha、各层 rank、精度和导出统计。

原 checkpoint 不会被修改；输出目录已存在时会报错。写入成功后才发布输出目录。
训练用的 `optimizer.pt` 和 `metadata.pt` 不会复制到推理目录。

## 加载

加载时沿用原训练配置，仅将 `pytorch_lora_rank` 设为 0。合并 RTC 模型后必须保留
`pytorch_rtc_config`，以便策略验证前缀长度并使用训练时的延迟范围。

```python
import dataclasses
from openpi.training import config
from openpi.policies import policy_config

train_config = config.get_config("CONFIG_NAME")
train_config = dataclasses.replace(
    train_config,
    model=dataclasses.replace(train_config.model, pytorch_lora_rank=0),
)
policy = policy_config.create_trained_policy(train_config, "exports/CONFIG_NAME/EXPERIMENT/16000")
```

`export_manifest.json` 供查阅使用，现有加载器不会自动读取它来覆盖模型配置。
输出兼容本项目的普通 PyTorch 模型结构，不是 Hugging Face `AutoModel` 模型包或 JAX checkpoint。
