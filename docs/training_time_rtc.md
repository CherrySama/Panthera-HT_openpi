# Training-time RTC（PyTorch π0 / π0.5）

RTC 训练让模型在已知动作前缀的条件下预测后续动作。每个样本独立采样
`d ∈ [0, max_delay)`，前 d 步保留真实动作，时间条件设为 0（OpenPI 的干净端）。
后续动作按原 Flow Matching 方法加噪。前缀不计入损失，每个样本按剩余步数
归一化，因此训练脚本仍可直接使用 `losses.mean()`。

实现参考 FluxVLA 的训练时 RTC 方法。支持 PyTorch π0 和 π0.5，包括 LoRA；
JAX 配置开启此功能会明确报错。默认 `pytorch_rtc_config=None`，原配置行为不变。

## 环境

先按项目 README 安装完整的 Transformers 补丁。已有环境可用以下命令更新 Gemma，
然后重启 Python。开启 RTC 后，模型会在分配主干权重前检查 adaRMSNorm 能否处理
形状为 `[B, H, D]` 的逐动作条件。

```bash
cp src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py \
  "$(python -c 'from transformers.models.gemma import modeling_gemma; print(modeling_gemma.__file__)')"
```

## 配置

在 `src/openpi/training/config.py` 的 `_CONFIGS` 中注册自己的训练配置。以
`pi05_libero` 为例，复制该配置，命名为 `my_pi05_rtc`，将其中的 `model` 改为

```python
model=pi0_config.Pi0Config(
    pi05=True,
    action_horizon=10,
    discrete_state_input=False,
    pytorch_compile_mode=None,
    pytorch_lora_rank=16,
    pytorch_lora_alpha=32.0,
    pytorch_rtc_config=pi0_config.RTCConfig(max_delay=7),
),
```

全量微调时将 `pytorch_lora_rank` 设为 0。默认延迟为 0 到 6 步，采用
`distribution="exponential"` 和 `temperature=1.0`。提高温度可增加长延迟的概率，
也可选 `distribution="uniform"`。`max_delay` 必须为正整数且不超过动作序列长度。

要从已有 LoRA 微调权重继续学习，可另起实验并添加
`--pytorch-weight-path /绝对路径/原checkpoint步数目录`，目录内应有
`model.safetensors`。这会加载已有权重并重新建立优化器与学习率调度；
它不同于 `--resume` 恢复同一实验的训练状态。已有 checkpoint 不会因代码修改
自动获得 RTC 训练；必须执行新的训练。

## 推理接口

模型级 `PI0Pytorch.sample_actions` 新增可选参数：

```python
actions = model.sample_actions(
    device, observation,
    prev_actions=aligned_model_actions,  # [B, H, A]，与新观测对齐的动作
    prefix_len=torch.tensor(delay_steps, dtype=torch.long),  # [B]，每个样本一个延迟值
)
```

采样过程每一步都锁定前缀，并给这些位置传入零时间条件；最终输出也保留前缀。
RTC 模型始终使用 `[B, H]` 的时间条件。省略前缀时，动作与前缀长度均使用全零张量。
长度变化只改变掩码，避免按长度编译新图。启用 `torch.compile` 时建议先预热，
也可设置 `pytorch_compile_mode=None`。未启用 RTC 的模型沿用每个样本一个时间值的采样路径。
训练的 forward 还支持 `rtc_delays` 参数，
用于可复现测试；正常训练由模型自动采样。

`prev_actions` 必须是模型使用的归一化、补齐维度后的动作，不能直接传机器人命令。
尤其对于相对当前状态的 delta actions，旧 chunk 必须先转换到新观测对应的
动作坐标系，再归一化。该接口不包含机器人异步执行循环、延迟估计或
WebSocket 协议扩展；部署接入需另外处理这些部分。

对外调用 `Policy.infer` 时，在观测中添加 `rtc_prefix_len` 和 `rtc_prev_actions`。
后者使用策略输出坐标系中的绝对动作，形状为 `[steps, action_dim]`。调用方负责时间对齐，
策略会基于当前观测重新计算相对动作并应用归一化。前缀长度必须小于训练的 `max_delay`。

动作列数必须等于 `norm_stats["actions"].mean.shape[-1]`，请勿预先补齐到模型宽度。
直接构造 `Policy` 时建议提供 `rtc_action_dim`。缺少此值时仅检查列数不超过模型宽度并记录警告。
自定义 `repack_transforms` 必须透传注入的 `"actions"`，例如在 `RepackTransform` 的映射中添加
`"actions": "actions"`。若还需要处理无前缀请求，应在输入存在该字段时才转发。

## 验证

先执行单元测试。两步训练示例还需注册上述配置，准备相同数据与归一化统计，
并将权重路径指向包含 `model.safetensors` 的目录。

```bash
JAX_PLATFORMS=cpu pytest -q src/openpi/models_pytorch/rtc_test.py \
  src/openpi/models_pytorch/lora_test.py src/openpi/policies/rtc_policy_test.py

JAX_PLATFORMS=cpu python scripts/train_pytorch.py my_pi05_rtc \
  --exp-name rtc_check --batch-size 1 --num-workers 0 --num-train-steps 2 \
  --pytorch-weight-path /path/to/pi05_base_pytorch --no-wandb-enabled
```

检查训练日志中的 RTC 配置、有限损失和梯度范数，并确认第 2 步生成了完整 checkpoint。
