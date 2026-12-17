# PyTorch 原生 RLT（Route B）实现计划（基于 `feat/pytorch-training`）

> **执行对象**：A100 服务器（`XN-a100-GPU15`）上的 **Codex 6.3 Astra**  
> **目标仓库**：`/data3/panghaoyun/project/openpi`（基线分支：`feat/pytorch-training`，基线提交：`531429d`）  
> **运行环境**：`/data3/panghaoyun/miniconda/envs/openpi`（Python 3.11，`torch 2.9.1+cu128`，`transformers==4.53.2` + `transformers_replace` 已就绪）  
> **下游对接协议基准**：`/data3/panghaoyun/project/openpi-RLT`（commit `c1e40ac`，与 `rlt_online_rl` 的 `MachineAFeatureClient` WebSocket 协议 100% 兼容）

---

## 1. 背景与目标

当前 A100 上的 `/data3/panghaoyun/project/openpi`（`feat/pytorch-training` 分支）已经沉淀了完整的 **PyTorch 训练与部署栈**：
- `PI0Pytorch`（`src/openpi/models_pytorch/pi0_pytorch.py`）
- 无额外依赖的 PyTorch LoRA（`src/openpi/models_pytorch/lora.py`）与离线合并工具（`scripts/merge_lora_checkpoint.py`）
- 训练期与推理期 RTC（`src/openpi/models_pytorch/rtc.py`、`src/openpi/policies/policy.py`）
- DDP、梯度累积、WSD / Cosine 调度、可选 Gradient Checkpointing 模式（`scripts/train_pytorch.py`）
- Panthera 单臂/双臂 LeRobot 数据与 Sim+Real DAgger 混合数据管线（`src/openpi/policies/panthera_policy.py`、`src/openpi/training/panthera_data.py`）
- 多组已训练完成的 `.safetensors` 权重（位于 `/data3/panghaoyun/ckpts/pi05/`）

而开源仓库 `openpi-RLT` 的 Stage 1（RL Token 表示压缩）与远程推理服务（`serve_rlt_policy.py`）全部基于 **JAX / Flax / Orbax** 实现，无法直接加载上述 PyTorch / LoRA `.safetensors` 权重。

**本任务（Route B）的目标**：在 `feat/pytorch-training` 基础上实现 **原生 PyTorch 版 RLT 全链路（模型 + 训练 + 重建评估 + WebSocket 策略与特征服务 + 单测与真权重冒烟）**，做到：
1. **直接复用现有全部 PyTorch `.safetensors` 权重**（包括 `pi05_base_pytorch`、未合并的 LoRA checkpoint、已合并的 `deploy_lora_export`、全参微调 checkpoint）。
2. **完整兼容现有 PyTorch 特性**：支持冻结 VLA 训练 RLT（`rlt_alpha = 0.0`）与联合微调 VLA + RLT（`rlt_alpha > 0.0`，同时兼容 LoRA、RTC、梯度累积、DDP、Panthera 混合数据集）。
3. **100% 兼容下游 `rlt_online_rl` 通信协议**：对外提供与 `openpi-RLT/scripts/serve_rlt_policy.py` 完全一致的 WebSocket 单条/批量推理接口（`z_rl`、`proprio`、`ref_chunk`、`batch_results`、`/healthz` 与握手 `metadata`），并修复原版 `openpi-RLT` 在双相机掩码和 `proprio` 归一化坐标上的两处缺陷。
4. **零回归**：不破坏现有 `train_pytorch.py`、`Policy`、LoRA、RTC 及全部已有 `pytest` 用例。

---

## 2. 前置实测结论与必须规避的 5 个工程陷阱（必读）

在编写代码前，已在 A100 `openpi` 环境中完成源码审计与前向实测，Codex 实现时**必须严格遵守以下约束**：

### 陷阱 1：双相机场景下 `image_prefix_mask` 不可省略（实测已证实）
- Panthera 单臂只有 2 路有效相机（`base_0_rgb`、`left_wrist_0_rgb`，共 `2 × 256 = 512` 个图像 Token），第 3 路 `right_wrist_0_rgb`（`256` 个 Token）全零填充且 `image_mask = False`。
- 在 `make_att_2d_masks(pad_masks, att_masks)` 中，`pad_mask == False` 的查询行整行皆为 `False`（转 4D mask 后全为 `-2.3819763e38`），softmax 在整行等值时会退化为均匀平均：
  - **Prefix-only 前向**（`[prefix_embs, None]`，总长 800）对该 256 个无效位做 800 项均匀平均；
  - **联合前向**（`[prefix_embs, suffix_embs]`，总长 850）对该 256 个无效位做 **850 项均匀平均（把含噪动作 Suffix 泄漏进了无效图像位！）**。
- **A100 实测结果**：
  - 有效位（`pad_mask == True`）上，Prefix-only 与联合前向 `prefix_out` 最大绝对误差为 **`4.77e-7`（完全等价）**；
  - 无效填充位（`pad_mask == False`）上，bfloat16 下最大绝对误差达 **`1.23`**。
- **强制要求**：原版 `openpi-RLT` 在 `train_rlt.py` 和 `serve_rlt_policy.py` 中给 `rlt_module` 传了 `mask=None`；**PyTorch 实现必须在训练（冻结/联合）、评估、推理服务（常规/共享 KV Cache）全路径强制传入 `image_prefix_mask`（形状 `bool[B, num_img_tokens]`）**，并在进入 `RLTokenEncoder` 时先把 `~mask` 位置的输入特征清零（`torch.where(mask[..., None], prefix_embs, 0.0)`）。

### 陷阱 2：原版 `serve_rlt_policy.py` 的 `proprio` 归一化坐标错误
- 原版 `openpi-RLT/scripts/serve_rlt_policy.py` 把经过 `_input_transform`（含 `Normalize`）后的 `inputs["state"]` 赋给了返回字典的 `"proprio"`。在线 `EnvDriver` 会用原始 `obs["state"]` 覆盖它所以没暴露，但离线回放导出（`_normalize_cached_feature_payload`）直接读取服务端返回的 `"proprio"`，会导致拿到**归一化后**而非**机器人物理空间**的关节状态。
- **强制要求**：在 `serve_rlt_policy.py` 中，`"proprio"` **必须取自未归一化的原始观测 `obs["state"]`（或经过 `_output_transform` 反归一化后的 `outputs["state"]`）** 的前 `proprio_dim` 维（`float32`）。

### 陷阱 3：`Observation.from_dict` 的图像通道顺序（`uint8` vs `float32`）
- `src/openpi/models/model.py` 的 `Observation.from_dict` 仅在 `data["image"][key].dtype == torch.uint8` 时执行 `.permute(0, 3, 1, 2)`（`NHWC -> NCHW`）；而 `preprocessing_pytorch.py` 依赖 `image.shape[1] == 3` 判断是否保持 `NCHW` 送入 HuggingFace SigLIP `Conv2d`。
- 若测试或服务端 Warmup 传入 `float32` 的 `[B, 224, 224, 3]` 张量，`Observation.from_dict` 不会 permute，`SigLIP` 会直接报 `RuntimeError: expected input[B, 224, 224, 3] to have 3 channels, but got 224`。
- **强制要求**：
  1. `serve_rlt_policy.py` 启动自检/Warmup 构造 `fake_obs` 时，图像必须使用 `np.uint8`、形状 `(224, 224, 3)`；
  2. 在 `PI0Pytorch._preprocess_observation`（或 `RLTPolicy` 入口）对 `float32` 且 `img.ndim == 4 and img.shape[-1] == 3 and img.shape[1] != 3` 的输入兼容处理（在 `preprocessing_pytorch.py` 输出给 `embed_prefix` 前统一保证为 `[B, 3, H, W]`，同时不破坏任何已有调用）。

### 陷阱 4：LoRA 末层投影跳过规则与 DDP 静态图兼容
- `src/openpi/models_pytorch/lora.py` 的 `configure_lora` 特意跳过了 PaliGemma 语言模型最后一层（`layers.17`）除 `k_proj`、`v_proj` 以外的投影（因为纯 VLA loss 只消费 `suffix_out`）。
- 由于 RLT 论文与实现中重建损失 $\mathcal{L}_{\text{ro}}$ **始终对 `prefix_embs` 执行 `detach()`（`stop_gradient`）**，即使在 `rlt_alpha > 0` 联合微调时，$\mathcal{L}_{\text{ro}}$ 也**不会**向 VLA 回传梯度，VLA 仅受 $\alpha \cdot \mathcal{L}_{\text{vla}}$ 驱动。
- **强制要求**：
  1. **严禁修改 `lora.py` 的 `configure_lora` 目标层集合**——既保证 100% 兼容已有全部 Panthera LoRA `.safetensors` 权重，又保证联合 LoRA 训练时无悬空零梯度 LoRA 参数；
  2. 当 `rlt_alpha == 0.0`（冻结 VLA）时，`vla.requires_grad_(False)` 且固定 `vla.eval()`，**DDP 仅包装 `rlt_module`（不要把全冻结的 `vla` 包进 `DistributedDataParallel`）**，且 `vla.extract_prefix_embeddings` 包在 `torch.no_grad()` 内运行以节省 ~30 GB 激活显存；
  3. 当 `rlt_alpha > 0.0`（联合训练）时，用复合模块 `RLTTrainWrapper(vla, rlt_module)` 包进 DDP，沿用 `train_pytorch.py` 的 `find_unused_parameters=not fast_ddp`（注意全参 `pytorch_lora_rank == 0` 时不要开 `fast_ddp`，因为 HF `PaliGemma` 存在未参与 loss 的 `lm_head` 和末层 `q/o/mlp`）。

### 陷阱 5：`dummy` 模型在 PyTorch 单测中的两处硬编码
- `src/openpi/models_pytorch/gemma_pytorch.py` 第 38 行写死了 `vlm_config_hf.vision_config.projection_dim = 2048`（对于 `gemma_2b`，`vlm_config.width == 2048`；但对于 `dummy` 变体 `vlm_config.width == 64`，会导致图像投影维度 2048 与文本嵌入维度 64 拼接报错）。
- 将第 38 行改为 `vlm_config_hf.vision_config.projection_dim = vlm_config.width` 对正式 `gemma_2b` 完全等价（仍是 `2048`），但能让 `paligemma_variant="dummy", action_expert_variant="dummy"` 在 CPU 上 1 秒内跑完完整视觉+语言+RLT 单元测试。

---

## 3. Git 分支与工作区保护规范（第一步先做）

当前 `/data3/panghaoyun/project/openpi` 位于 `feat/pytorch-training`（`531429d`），且工作区有 2 处未提交的本地 DAgger 改动：
- `M src/openpi/training/config.py`（新增 `pi05_panthera_dagger_lora`）
- `?? scripts/data/panthera/clean_dagger_to_hdf5.py`

**操作要求**：
1. **绝不丢弃现有未提交文件，也不直接改写 `feat/pytorch-training` 分支指针**。
2. 从当前状态切出新分支 `feat/pytorch-rlt`：
   ```bash
   cd /data3/panghaoyun/project/openpi
   git checkout -b feat/pytorch-rlt
   ```
3. 先把上述 2 个已有本地 DAgger 文件单独提交为第 1 个前置 commit（如 `feat(panthera): save local dagger lora config and cleaning script`），或者在 `feat/pytorch-rlt` 上保留 `pi05_panthera_dagger_lora` 并在此基础上做 RLT 提交，确保 `git diff feat/pytorch-training..feat/pytorch-rlt` 层次清晰、随时可拆可合。
4. 全程使用 `/data3/panghaoyun/miniconda/envs/openpi/bin/python` 与 `/data3/panghaoyun/miniconda/envs/openpi/bin/pytest` 执行验证，**不要**运行 `uv sync` 覆盖现有 `openpi` conda 环境。

---

## 4. 代码改动总览

```mermaid
flowchart LR
    subgraph Model["src/openpi/models_pytorch/"]
        RLT["rl_token_pytorch.py (新增)\nRLTokenConfig / Encoder / Decoder / Model"]
        PI0["pi0_pytorch.py (扩展)\nforward_with_prefix\nextract_prefix_embeddings\nprepare_prefix_for_inference\nsample_actions_from_prefix_cache"]
        GEM["gemma_pytorch.py (1行兼容)\nprojection_dim = vlm_config.width"]
    end

    subgraph TrainEvalServe["scripts/ & training/ & serving/"]
        CFG["src/openpi/training/config.py (扩展)\nTrainConfig RLT 字段 + debug/panthera RLT 配置"]
        TR["scripts/train_rlt_pytorch.py (新增)\n支持冻结 (alpha=0) 与联合 (alpha>0) DDP 训练"]
        EV["scripts/eval_rlt_pytorch.py (新增)\nMasked MSE/MAE/Cosine + PCA 2D 图"]
        SV["scripts/serve_rlt_policy.py (新增)\n单条/批量推理 + Shared Prefix KV Cache"]
        WS["src/openpi/serving/websocket_policy_server.py (+2行)\nping_interval=None, ping_timeout=None"]
    end

    PI0 --> TR
    RLT --> TR
    CFG --> TR
    PI0 --> EV
    RLT --> EV
    PI0 --> SV
    RLT --> SV
    WS --> SV
```

| 操作 | 文件路径 | 说明 |
| :---: | --- | --- |
| 新增 | `src/openpi/models_pytorch/rl_token_pytorch.py` | PyTorch 版 `RLTokenConfig`、`GeGLU`、`CrossAttentionLayer`、`RLTokenEncoder`、`RLTokenDecoder`、`RLTokenModelPytorch` |
| 修改 | `src/openpi/models_pytorch/gemma_pytorch.py` | `projection_dim = vlm_config.width`，解锁 `dummy` 模型 CPU 快速单测 |
| 修改 | `src/openpi/models_pytorch/preprocessing_pytorch.py` | 确保 `float32` `NHWC` 输入在输出时也统一转为 `NCHW` `[B, 3, H, W]` |
| 修改 | `src/openpi/models_pytorch/pi0_pytorch.py` | 新增 `PrefixInferenceCachePytorch` 及 4 个 RLT 训练/推理方法（保持原 `forward`/`sample_actions` 零破坏） |
| 修改 | `src/openpi/serving/websocket_policy_server.py` | `websockets.serve` 增加 `ping_interval=None, ping_timeout=None` |
| 修改 | `src/openpi/training/config.py` | `TrainConfig` 增加 RLT 可选字段，并注册 `debug_rlt_pytorch*` 与 `rlt_pi05_panthera_*` 配置 |
| 新增 | `scripts/train_rlt_pytorch.py` | PyTorch Stage 1 训练主脚本（冻结/联合、LoRA/全参、RTC、梯度累积、DDP、原子化 safetensors 保存） |
| 新增 | `scripts/eval_rlt_pytorch.py` | PyTorch RLT 离线重建质量评估与 PCA 可视化脚本 |
| 新增 | `scripts/serve_rlt_policy.py` | 兼容 `rlt_online_rl` 协议的 PyTorch RLT WebSocket 推理服务（支持单条/批量与 `--shared-prefix-inference`） |
| 新增 | `src/openpi/models_pytorch/rl_token_pytorch_test.py` | `RLTokenModelPytorch` 形状、掩码不变性、`detach` 梯度隔离、微批次过拟合测试 |
| 新增 | `src/openpi/models_pytorch/pi0_rlt_pytorch_test.py` | `PI0Pytorch` 三路径 Prefix 一致性、Shared KV Cache 采样一致性、LoRA+RTC+RLT 联合反向测试 |
| 新增 | `scripts/train_and_serve_rlt_pytorch_test.py` | 训练 → Checkpoint 续训 → `eval_rlt_pytorch` → `RLTPolicyPytorch` 单条/批量协议端到端测试 |

---

## 5. 分模块详细设计规范

### 5.1 `src/openpi/models_pytorch/rl_token_pytorch.py`（新建）

严格对齐 `openpi-RLT/src/openpi/models/rl_token.py` 与 `src/openpi/models/utils/fsq_tokenizer.py` 的数学结构，全部参数与计算固定使用 **`torch.float32`**：

1. **`RLTokenConfig`（`@dataclasses.dataclass(frozen=True)`）**：
   ```python
   @dataclasses.dataclass(frozen=True)
   class RLTokenConfig:
       num_rl_tokens: int = 1
       num_layers: int = 2
       embed_dim: int = 512      # 常用正式配置设为 2048
       input_dim: int = 2048     # PaliGemma 2B width = 2048（dummy 为 64）
       mlp_ratio: float = 4.0
       num_heads: int = 8
       dropout_rate: float = 0.0

       def __post_init__(self) -> None:
           if self.num_rl_tokens < 1 or self.num_layers < 1:
               raise ValueError("num_rl_tokens and num_layers must be >= 1")
           if self.embed_dim <= 0 or self.input_dim <= 0:
               raise ValueError("embed_dim and input_dim must be positive")
           if self.embed_dim % 2 != 0:
               raise ValueError(f"embed_dim ({self.embed_dim}) must be even for sinusoidal PE")
           if self.embed_dim % self.num_heads != 0:
               raise ValueError(f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})")

       @property
       def z_dim(self) -> int:
           return self.num_rl_tokens * self.embed_dim
   ```

2. **正弦位置编码初始化函数 `sinusoidal_pe_tensor(seq_len: int, d_embed: int) -> torch.Tensor`**：
   - 对齐 `fsq_tokenizer.py:sinusoidal_pe_init`（前一半 `sin`，后一半 `cos`）：
     ```python
     position = torch.arange(0, seq_len, dtype=torch.float32)
     div_term = torch.exp(torch.arange(0, d_embed, 2, dtype=torch.float32) * -(math.log(10000.0) / d_embed))
     pe = torch.cat([torch.sin(position[:, None] * div_term), torch.cos(position[:, None] * div_term)], dim=-1)
     ```
   - **注意**：Flax Linen 中 `self.param("q_embed", sinusoidal_pe_init, ...)` 和 `self.param("y_pos_enc", sinusoidal_pe_init, ...)` 都是**可学习参数（`nn.Parameter`）**，不是冻结 buffer！在 `__init__` 中必须用 `nn.Parameter(sinusoidal_pe_tensor(...))` 注册。

3. **`GeGLU` 与 `CrossAttentionLayer`（对齐 `fsq_tokenizer.py:242-325`）**：
   - **Pre-LN Self-Attention**：
     `skip = x` → `q = LayerNorm(x)` → `MultiheadAttention(q, q, q)` → `x = skip + out`
   - **Pre-LN Cross-Attention**：
     `skip = x` → `q = LayerNorm(x)`（注意 `y` 不做 LayerNorm，与 `fsq_tokenizer.py:309-314` 一致） → `MultiheadAttention(q, y, y, key_padding_mask=~mask_kv)` → `x = skip + out`
   - **Pre-LN GeGLU MLP**（对齐 `fsq_tokenizer.py:319-324`）：
     `hidden_dim = int(d_embed * mlp_ratio)`
     `skip = x` → `h = LayerNorm(x)` → `h = Linear(d_embed, hidden_dim)(h)` → `Dropout(dropout_rate)` → `u, gate = Linear(hidden_dim, 2 * hidden_dim)(h).chunk(2, dim=-1); h = u * F.gelu(gate)` → `h = Linear(hidden_dim, d_embed)(h)` → `return skip + h`
   - **Attention 实现细节**：可自行实现清晰的 Q/K/V/O 线性投影 + `F.scaled_dot_product_attention`（推荐，便于精确控制 boolean `attn_mask` `[B, 1, Q, KV]`，其中 `True` 表示参与注意力、`False` 表示屏蔽，且天然避免 `nn.MultiheadAttention` 的 `key_padding_mask` 符号混淆与 nested tensor 怪癖）。
   - **全 False 掩码保护**：若 `mask is not None` 且存在某个样本 `~mask.any(dim=-1)`（整条样本没有任何有效前缀 Token），立即抛出 `ValueError("Each sample must have at least one valid prefix token in mask")`，杜绝 `SDPA` 产生 `NaN`。

4. **`RLTokenEncoder`、`RLTokenDecoder` 与 `RLTokenModelPytorch`**：
   - `__init__(self, config: RLTokenConfig, prefix_seq_len: int = 768)`：
     - 显式传入 `prefix_seq_len`（PaliGemma 3 路 `224×224` 图像固定为 `3 × 256 = 768`），在 `__init__` 中立即完成所有 `nn.Parameter` 与线性层的注册（不使用 lazy init，确保 DDP、`safetensors`、优化器创建完全确定）。
     - 当 `config.input_dim != config.embed_dim` 时，Encoder 含 `self.input_proj = nn.Linear(input_dim, embed_dim)`，Decoder 含 `self.output_proj = nn.Linear(embed_dim, input_dim)`；相等时设为 `None`。
     - Encoder 持可学习 `q_embed: Parameter[num_rl_tokens, embed_dim]`、`y_pos_enc: Parameter[prefix_seq_len, embed_dim]` 与 `num_layers` 层 `CrossAttentionLayer`。
     - Decoder 持可学习 `q_embed: Parameter[prefix_seq_len, embed_dim]`、`y_pos_enc: Parameter[num_rl_tokens, embed_dim]` 与 `num_layers` 层 `CrossAttentionLayer`。
   - `encode(self, prefix_embs: Tensor, mask: Tensor | None = None) -> Tensor`：
     - 将 `prefix_embs` 转为 `torch.float32`；
     - 若 `mask is not None`：校验 `mask.shape == prefix_embs.shape[:2]`、`mask.dtype == torch.bool`，且每行至少有一个 `True`，然后先执行 `prefix_embs = torch.where(mask[..., None], prefix_embs, 0.0)`；
     - 若序列长度 `S <= prefix_seq_len`，对 `y_pos_enc[:S]` 切片相加（若 `S > prefix_seq_len` 则报错）；
     - 返回 `rl_tokens: float32[B, num_rl_tokens, embed_dim]`。
   - `decode(self, rl_tokens: Tensor, target_seq_len: int | None = None) -> Tensor`：
     - `target_seq_len` 默认取 `self.prefix_seq_len`，使用 `q_embed[:target_seq_len]` 作为 Query 交叉注意 `rl_tokens + y_pos_enc`，返回 `reconstructed: float32[B, target_seq_len, input_dim]`。
   - `loss(self, prefix_embs: Tensor, mask: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]`：
     - **强制隔离梯度**：`target = prefix_embs.detach().to(dtype=torch.float32)`；
     - `rl_tokens = self.encode(target, mask=mask)`；
     - `reconstructed = self.decode(rl_tokens, target_seq_len=target.shape[1])`；
     - 计算 Masked MSE：
       ```python
       sq_error = (reconstructed - target).square()
       if mask is not None:
           mask_f = mask.to(dtype=sq_error.dtype).unsqueeze(-1)  # [B, S, 1]
           denom = (mask_f.sum() * target.shape[-1]).clamp_min(1.0)
           mse = (sq_error * mask_f).sum() / denom
       else:
           mse = sq_error.mean()
       ```
     - 同时在 `torch.no_grad()` 下计算有效 Token 的平均余弦相似度 `cosine_sim` 放入返回 `info = {"mse": mse.detach(), "cosine_sim": cosine_sim}`，返回 `(mse, info)`。

---

### 5.2 `src/openpi/models_pytorch/gemma_pytorch.py` 与 `preprocessing_pytorch.py`（最小兼容修改）

1. **`gemma_pytorch.py`**：
   - 第 38 行：`vlm_config_hf.vision_config.projection_dim = vlm_config.width`（原为 `2048`）。
   - 第 222 行：`num_heads = self.paligemma.language_model.config.num_attention_heads`，`att_output = att_output.reshape(batch_size, -1, num_heads * head_dim)`（原为 `1 * 8 * head_dim`）。
   - 这两处对 `gemma_2b`（`width=2048, num_attention_heads=8`）完全无变化，同时使 `dummy` 配置可在单测中直接运行。

2. **`preprocessing_pytorch.py`**：
   - 当前若输入图像是 `float32` 的 `[B, H, W, 3]`（`is_channels_first == False`），函数末尾不会转成 `[B, 3, H, W]`，导致后续 `SigLIP` 卷积报错。
   - 在 `out_images[key] = image` 前，若 `not is_channels_first`（即当前 `image` 为 `[B, H, W, 3]`），同样执行 `image = image.permute(0, 3, 1, 2)`，保证 `preprocess_observation_pytorch` 的输出在任何输入布局下恒为 `[B, 3, H, W]`（对原本就是 `[B, 3, H, W]` 的训练/推理路径零影响）。

---

### 5.3 `src/openpi/models_pytorch/pi0_pytorch.py`（扩展 RLT 接口）

**保留现有 `forward`、`sample_actions`、`denoise_step` 的函数签名和行为完全不变**，新增 1 个数据类和 4 个方法（以及一个计算 `prefix_seq_len` 的轻量辅助函数）：

1. **`PrefixInferenceCachePytorch`**：
   ```python
   @dataclasses.dataclass(frozen=True)
   class PrefixInferenceCachePytorch:
       state: Tensor
       prefix_pad_masks: Tensor
       image_prefix_out: Tensor
       image_prefix_mask: Tensor
       past_key_values: Any
   ```

2. **`infer_image_prefix_seq_len(model_config) -> int`（辅助函数）**：
   - 对于标准 3 路 `224×224` SigLIP（patch size 14），图像 Token 数恒为 `len(IMAGE_KEYS) * (224 // 14) * (224 // 14) = 3 * 256 = 768`。可通过常量计算或对已实例化的 `vla` 用 1 个 dummy 空输入算一次，无需额外实例化第二个 3B 模型。

3. **`forward_with_prefix(self, observation, actions, noise=None, time=None, *, rtc_delays=None, image_only: bool = True) -> tuple[Tensor, Tensor, Tensor]`**：
   - 与现有 `forward` 共享全部前向逻辑（支持 `pytorch_rtc_config`、LoRA、`gradient_checkpointing`、`bfloat16` 转换）；
   - 唯一区别：`forward_func` 返回 `(prefix_out, suffix_out)` 而非丢弃 `prefix_out`；
   - `num_lang_tokens = lang_tokens.shape[1]`，`num_img_tokens = prefix_embs.shape[1] - num_lang_tokens`；
   - 若 `image_only=True`，截取 `prefix_out = prefix_out[:, :num_img_tokens]`，`prefix_mask = prefix_pad_masks[:, :num_img_tokens]`；否则返回完整 `prefix_out, prefix_pad_masks`；
   - 原 `forward(...)` 可直接复用该实现并返回 `losses`，消除重复代码；
   - 返回 `(losses, prefix_out, prefix_mask)`，其中 `losses` 与原 `forward` 返回形状一致（`[B, H, A]`，已按需应用 `_rtc.mask_loss`）。

4. **`extract_prefix_embeddings(self, observation, *, train: bool = False, image_only: bool = True) -> tuple[Tensor, Tensor]`**：
   - 跑 `_preprocess_observation(observation, train=train)` 与 `embed_prefix(images, img_masks, lang_tokens, lang_masks)`；
   - 若 `language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16`，将 `prefix_embs` 转为 `torch.bfloat16`；
   - 构造 `prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)`、`prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1`、`prefix_att_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)`；
   - 显式设置 `self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"`；
   - 调用 `(prefix_out, _), _ = self.paligemma_with_expert.forward(attention_mask=prefix_att_4d, position_ids=prefix_position_ids, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=False)`；
   - 按 `image_only` 切片 `[:num_img_tokens]`，返回 `(prefix_out, prefix_mask)`。

5. **`@torch.no_grad() def prepare_prefix_for_inference(self, observation) -> PrefixInferenceCachePytorch`**：
   - 与 `sample_actions` 的前半段一致：`train=False` 预处理 → `embed_prefix` →（必要时转 `bfloat16`）→ `_attn_implementation = "eager"` → `use_cache=True` 单次前向同时捕获 `(prefix_out, _), past_key_values`；
   - 截取前 `num_img_tokens` 得到 `image_prefix_out` 与 `image_prefix_mask`，封装返回 `PrefixInferenceCachePytorch`。

6. **`@torch.no_grad() def sample_actions_from_prefix_cache(self, cache: PrefixInferenceCachePytorch, noise=None, num_steps: int = 10, *, prev_actions=None, prefix_len: int = 0) -> Tensor`**：
   - 复用 `cache.state`、`cache.prefix_pad_masks`、`cache.past_key_values` 执行与 `sample_actions` 完全相同的 Euler 去噪循环（包括 `prefix_len` / `prev_actions` RTC 锁定逻辑），返回 `[B, action_horizon, action_dim]`。

---

### 5.4 `src/openpi/training/config.py`（新增配置字段与预设）

1. 在 `TrainConfig` 中新增以下默认兼容字段（不影响任何已有配置）：
   ```python
   # RLT (RL Token) Stage 1 configuration fields.
   rlt_num_tokens: int | None = None
   rlt_num_layers: int | None = None
   rlt_embed_dim: int | None = None
   rlt_input_dim: int | None = None
   rlt_alpha: float | None = None
   rlt_image_only: bool = True
   # Multiplier applied to VLA trainable parameters' LR when rlt_alpha > 0 (e.g. RLT=1e-4, VLA=2e-5 -> 0.2).
   rlt_vla_lr_scale: float = 1.0
   ```

2. 新增预设配置（确保所有 `config.name` 唯一）：
   - **`debug_rlt_pytorch`**：`Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", pytorch_compile_mode=None, pytorch_image_augmentation=False)`，`FakeDataConfig()`，`batch_size=2`，`num_train_steps=4`，`save_interval=2`，`log_interval=1`，`wandb_enabled=False`，`rlt_num_tokens=1, rlt_num_layers=2, rlt_embed_dim=64, rlt_input_dim=64, rlt_alpha=0.0`。
   - **`debug_rlt_pytorch_joint`**：在 `debug_rlt_pytorch` 基础上设 `rlt_alpha=1.0`。
   - **`rlt_pi05_panthera_lora_frozen`**：基于 `_panthera_lora`（`pytorch_lora_rank=16, pytorch_lora_alpha=32.0, pytorch_compile_mode=None`），`rlt_num_tokens=1, rlt_num_layers=2, rlt_embed_dim=2048, rlt_input_dim=2048, rlt_alpha=0.0`，`batch_size=32`，`num_train_steps=5000`，`save_interval=1000`，`CosineDecaySchedule(warmup_steps=200, peak_lr=1e-4, decay_steps=5000, decay_lr=1e-5)`，`pytorch_weight_path="/data3/panghaoyun/ckpts/pi05/pillbottle_lora_6gpu_bs24_20261028_210555/15000"`（可通过 CLI `--pytorch-weight-path` 覆盖为任意 LoRA checkpoint）。
   - **`rlt_pi05_panthera_base_frozen`**：`pytorch_lora_rank=0`，面向已合并 LoRA（如 `deploy_lora_export`）或全参 SFT 权重的冻结 RLT 训练配置（`rlt_alpha=0.0`，`peak_lr=1e-4`，`5000` 步）。
   - **`rlt_pi05_panthera_lora_joint`**：基于 `_panthera_lora`，`rlt_num_tokens=1, rlt_num_layers=2, rlt_embed_dim=2048, rlt_input_dim=2048, rlt_alpha=1.0, rlt_vla_lr_scale=0.2`，`peak_lr=1e-4`（即 RLT `1e-4`、VLA LoRA `2e-5`），`num_train_steps=5000`。
   - **`rlt_pi05_panthera_dagger_lora_frozen`**（若 `pi05_panthera_dagger_lora` 保留在同一分支）：继承 `pi05_panthera_dagger_lora` 的 80% Sim + 20% Real `PantheraMixedDataConfig`，将 `pytorch_weight_path` 指向 `/data3/panghaoyun/ckpts/pi05/pillbottle_dagger_r1_80sim20hum_bs32_lr1e5_20261208/checkpoints/pi05_panthera_dagger_lora/pillbottle_dagger_r1_80sim20hum_bs32_lr1e5/2000`，`rlt_alpha=0.0`，`num_train_steps=5000`，`peak_lr=1e-4`。

---

### 5.5 `scripts/train_rlt_pytorch.py`（新建 Stage 1 训练入口）

复用 `scripts/train_pytorch.py` 的基础设施（DDP 初始化、随机种子、`build_datasets`、`learning_rate_at_step`、`configure_gradient_checkpointing`、`backward_accumulated`、按步数或按秒保存），核心规范如下：

1. **前置校验**：
   - `if config.rlt_num_tokens is None: raise ValueError("TrainConfig must set rlt_num_tokens (and RLT fields) for train_rlt_pytorch.py")`
   - `alpha = 0.0 if config.rlt_alpha is None else float(config.rlt_alpha)`，若 `alpha < 0` 报错。
   - 自动解析 `input_dim`：若 `config.rlt_input_dim is not None` 用配置值，否则从 `_gemma.get_config(model_cfg.paligemma_variant).width` 自动推导，并断言二者一致！

2. **模型构建、权重加载与冻结/联合分支**：
   - 实例化 `vla = PI0Pytorch(model_cfg).to(device)` 与 `rlt_module = RLTokenModelPytorch(rlt_cfg, prefix_seq_len=768).to(device=device, dtype=torch.float32)`。
   - 当 `not resuming` 且 `config.pytorch_weight_path is not None` 时：
     - 支持 `config.pytorch_weight_path` 既可传目录（含 `model.safetensors`）也可直接传 `.safetensors` 文件路径；
     - 调用 `_lora.load_training_weights(vla, vla_safetensors_path)` 加载 VLA（自动兼容 base 权重或完整 LoRA 权重）；
     - 若同目录下还存在 `rlt_model.safetensors`，一并加载进 `rlt_module` 并打印日志（支持从已有 RLT checkpoint 二次微调）。
   - **分支 A：`alpha == 0.0`（冻结 VLA，仅训 RLT）**
     - `vla.requires_grad_(False)`，`vla.eval()`（主循环内保持 `vla.eval()`，`rlt_module.train()`）；
     - 若 `use_ddp`：**只用 `DistributedDataParallel` 包装 `rlt_module`**（`find_unused_parameters=False`）；
     - 优化器仅包含 `rlt_module.parameters()`（单参数组，`lr_scale=1.0`）；
     - 前向时：
       ```python
       with torch.no_grad():
           prefix_embs, prefix_mask = vla.extract_prefix_embeddings(
               observation,
               train=bool(model_cfg.pytorch_image_augmentation),
               image_only=config.rlt_image_only,
           )
       rlt_loss, rlt_info = rlt_ddp_or_mod(prefix_embs, prefix_mask)
       total_loss = rlt_loss
       ```
   - **分支 B：`alpha > 0.0`（联合训练 VLA + RLT）**
     - 定义轻量包装模块 `RLTJointModule(vla, rlt_module)`，其 `forward(observation, actions)` 在**一次 VLA 前向**内完成：
       ```python
       vla_losses, prefix_embs, prefix_mask = self.vla.forward_with_prefix(
           observation, actions, image_only=self.image_only
       )
       vla_loss = vla_losses.mean()
       rlt_loss, rlt_info = self.rlt_module.loss(prefix_embs, prefix_mask)
       total_loss = rlt_loss + self.alpha * vla_loss
       return total_loss, {"rlt_loss": rlt_loss.detach(), "vla_loss": vla_loss.detach(), **rlt_info}
       ```
     - 若 `use_ddp`：将 `RLTJointModule` 包装入 `DistributedDataParallel`（`find_unused_parameters=(not fast_ddp) or (model_cfg.pytorch_lora_rank == 0)`）；
     - 优化器采用双 `param_groups`：
       - Group 0（`rlt_module` 可训参数）：`lr = lr_schedule(step) * 1.0`
       - Group 1（`vla` 可训参数）：`lr = lr_schedule(step) * config.rlt_vla_lr_scale`

3. **原子化 Checkpoint 目录结构（`<checkpoint_dir>/<step>/`）**：
   每个保存步先写入 `tmp_<step>/` 再原子 `rename` 到 `<step>/`，内含：
   - `rlt_model.safetensors`：`RLTokenModelPytorch` 权重（FP32，约几十 MB）。
   - `rlt_config.json`：记录 `asdict(rlt_cfg)`、`prefix_seq_len`、`image_only`、`rlt_alpha`、`rlt_vla_lr_scale`、`global_step`、`source_pytorch_weight_path`。
   - `model.safetensors`：标准 `PI0Pytorch` 权重（键名与 `train_pytorch.py` 100% 一致）：
     - 若 `alpha > 0.0`：直接 `safetensors.torch.save_model(vla, tmp_dir / "model.safetensors")`。
     - 若 `alpha == 0.0`：由于 VLA 未发生任何参数变化，若 `config.pytorch_weight_path` 存在源 `model.safetensors`，优先尝试**同盘硬链接 `os.link(src, dst)`**（0 耗时、0 额外磁盘占用；跨文件系统时回退为相对/绝对软链接；若无源权重路径如 `debug_rlt_pytorch`，则正常 `save_model`）。这样每个 `<step>/` 目录都是**完全自包含**的推理/评估/导出目录，同时也兼容 `merge_lora_checkpoint.py` 和 `create_trained_policy`！
   - `optimizer.pt`、`metadata.pt`、`assets/<asset_id>/norm_stats.json`（及 `panthera_mixture` 的 provenance 文件，与 `train_pytorch.py` 一致）。
   - 支持 `--resume` 无缝恢复 `rlt_model.safetensors`、（联合模式下）`model.safetensors`、`optimizer.pt` 与 `global_step`。

4. **日志指标**：
   - 每 `log_interval` 输出并按需记录到 WandB：`loss`（总损失）、`rlt_loss`、`mse`、`cosine_sim`、`vla_loss`（当 `alpha > 0`）、`lr_rlt`、`lr_vla`（当 `alpha > 0`）、`grad_norm`。

---

### 5.6 `scripts/eval_rlt_pytorch.py`（新建离线评估脚本）

对齐 `openpi-RLT/scripts/eval_rlt.py` 的 CLI 与产物格式：
- **CLI 参数**：
  - `--config <CONFIG_NAME>`（必填）
  - `--checkpoint-dir <STEP_DIR>`（必填，读取 `<STEP_DIR>/rlt_model.safetensors` 与 `<STEP_DIR>/model.safetensors`；同时提供可选 `--vla-weight-path` 允许外部覆盖 VLA 权重）
  - `--output-dir <DIR>`（必填）
  - `--num-samples <INT>`（默认 `32`）
  - `--device <STR>`（默认 `"cuda"` 若可用否则 `"cpu"`）
- **评估计算**：
  - 使用 `_data_loader.create_data_loader(eval_config, framework="pytorch", shuffle=False)` 读取样本；
  - `with torch.no_grad():` 提取 `(prefix_embs, prefix_mask)`（`train=False, image_only=config.rlt_image_only`），转 `float32`，执行 `rl_tokens = rlt_module.encode(prefix_f32, prefix_mask)` 与 `recon = rlt_module.decode(rl_tokens, prefix_f32.shape[1])`；
  - **所有逐样本指标严格只在 `prefix_mask == True` 的有效图像 Token 上统计**（排除 Panthera 第 3 路填充相机）：
    - `mse`：每样本有效 Token 元素的均方误差
    - `mae`：每样本有效 Token 元素的平均绝对误差
    - `cosine_sim`：每样本有效 Token 的逐位置余弦相似度均值
    - `explained_variance`（附加诊断项）：`1.0 - mse / var(valid_prefix)`
- **输出产物**：
  - `<output-dir>/reconstruction_metrics.json`：包含 `mse_mean`, `mse_std`, `mae_mean`, `mae_std`, `cosine_sim_mean`, `cosine_sim_std`, `explained_variance_mean`, `num_samples`, `config`, `checkpoint`（保留原版全部字段名以兼容自动化脚本）。
  - `<output-dir>/pca_2d.png`：当样本数 `>= 3` 时对 `rl_tokens.mean(dim=1)` 做 SVD 2D PCA 散点图。

---

### 5.7 `scripts/serve_rlt_policy.py` 与 `websocket_policy_server.py`（新建推理与特征服务）

确保下游 `rlt_online_rl` 的 `MachineAFeatureClient`（`ws://<IP>:<PORT>` + `http://<IP>:<PORT>/healthz`）**零改动直连**：

1. **`src/openpi/serving/websocket_policy_server.py`**：
   - 在 `_server.serve(...)` 参数中加入 `ping_interval=None, ping_timeout=None`。

2. **模型加载（`load_rlt_pytorch_model`）**：
   - 从 `--checkpoint-dir` 读取 `rlt_model.safetensors`（及可选 `rlt_config.json`）与 `model.safetensors`（支持可选 `--vla-weight-path` 覆盖）。
   - **自动兼容已合并 LoRA 导出目录**：若 VLA 权重目录存在 `export_manifest.json` 且含 `"inference_model_overrides": {"pytorch_lora_rank": 0}`，自动将 `model_cfg` 的 `pytorch_lora_rank` 覆盖为 `0` 再构建 `PI0Pytorch`！否则按 `config.model` 构建（直接支持未合并的 `pytorch_lora_rank=16` checkpoint）。
   - 调用 `vla.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")`（在 CUDA 上；CPU 上保持 `float32`），`vla.eval()`，`rlt_module.eval()`。

3. **推理执行（`RLTInferenceModelPytorch`）**：
   - `--shared-prefix-inference`（支持开启/关闭，推荐提供 `--shared-prefix-inference` 与 `--no-shared-prefix-inference`，默认 `True` 或保持与原 CLI 兼容的布尔开关）：
     - **开启时（单次 Prefix 前向 + KV Cache 复用）**：
       ```python
       cache = self.vla.prepare_prefix_for_inference(observation)
       rl_token = self.rlt_module.encode(cache.image_prefix_out.float(), cache.image_prefix_mask)
       actions = self.vla.sample_actions_from_prefix_cache(cache, num_steps=self.num_steps)
       ```
     - **关闭时（双路径独立前向，用于对照校验）**：
       ```python
       prefix_embs, prefix_mask = self.vla.extract_prefix_embeddings(
           observation, train=False, image_only=self.image_only
       )
       rl_token = self.rlt_module.encode(prefix_embs.float(), prefix_mask)
       actions = self.vla.sample_actions(self.device, observation, num_steps=self.num_steps)
       ```

4. **输入/输出变换与协议字段（`RLTPolicyPytorch`）**：
   - **Transform 组装**（对齐 `policy_config.py:create_trained_policy`，注意包含 `repack_transforms` 或兼容客户端已解包格式！）：
     - 注意检查 `PantheraInputs` / `AgilexBagImageInputs` / `LiberoInputs` 的输入键名（例如客户端传 `{"image": ..., "state": ..., "prompt": ...}` 还是 `{"images": ...}` 或原始相机键名）：在 `serve_rlt_policy.py` 中同原版一致，默认组装 `[InjectDefaultPrompt(args.default_prompt), *data_config.data_transforms.inputs, Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm), *data_config.model_transforms.inputs]`，并提供可选 `--apply-repack`（当客户端直接发数据集原始键名时启用）。
     - `norm_stats` 加载优先级：先找 `<checkpoint_dir>/assets/<asset_id>`，若不存在则回退到 `config.assets_dirs / <asset_id>`（解决部分导出目录未拷 `assets/` 的情况）。
   - **单条请求 `obs -> dict`**：
     - 在执行 `self._input_transform` **之前**提取原始未归一化 `orig_state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)`；
     - 推理得到 `actions`、`rl_token`，将 `{"state": norm_state, "actions": actions}` 送入 `self._output_transform` 得到反归一化且还原为绝对关节空间的 `vla_actions = outputs["actions"]`；
     - 动态维度（均可被 CLI `--proprio-dim`、`--action-dim`、`--chunk-len` 显式覆盖）：
       - `action_dim = args.action_dim or vla_actions.shape[-1]`（Panthera 单臂自动为 `7`，双臂自动为 `14`）
       - `proprio_dim = args.proprio_dim or action_dim`
       - `chunk_len = args.chunk_len or config.model.action_horizon`
       - `z_dim = rlt_config.z_dim`（即 `num_rl_tokens * embed_dim`，通常 `2048`）
     - 返回字典（键名、形状、dtype 与 `rlt_online_rl` 严格一致）：
       ```python
       {
           "z_rl": rl_token.reshape(-1).astype(np.float32),               # shape: (z_dim,)
           "proprio": proprio.astype(np.float32),                         # shape: (proprio_dim,), 未归一化物理坐标!
           "ref_chunk": vla_actions[:chunk_len, :action_dim].astype(np.float32),  # shape: (chunk_len, action_dim)
           "policy_timing": {"infer_ms": infer_time * 1000.0},
           "_raw_actions": np.asarray(vla_actions, dtype=np.float32),
           "_raw_rl_token": np.asarray(rl_token, dtype=np.float32),
       }
       ```
   - **批量请求 `{"batch": [obs_1, ..., obs_N]} -> dict`**：
     - 支持任意 `N >= 0`（`N == 0` 返回 `{"batch_results": []}`）；
     - PyTorch Eager 模式下默认无需浪费算力做桶填充（`padded_size = N`）；同时保留可选 `--pad-batch` 开关（开启时按 `[1, 2, 4, 6, 8, 10, 12, 16]` 填充，供 `torch.compile` 场景使用）；
     - 返回：
       ```python
       {
           "batch_results": results,                 # len == N，每项结构与单条返回一致
           "batch_size": real_batch_size,
           "padded_size": padded_size,
           "total_infer_ms": infer_time * 1000.0,
           "per_sample_infer_ms": (infer_time * 1000.0) / real_batch_size,
       }
       ```
   - **握手 `metadata`**：
     ```python
     {
         **(config.policy_metadata or {}),
         "has_rl_token": True,
         "z_dim": z_dim,
         "proprio_dim": proprio_dim,
         "chunk_len": chunk_len,
         "action_dim": action_dim,
         "supports_batch": True,
         "shared_prefix_inference": args.shared_prefix_inference,
         "backend": "pytorch",
     }
     ```
   - **启动自检 Warmup**：
     - 根据 `data_config` 自动构造匹配输入 Transform 键名的 `uint8 (224, 224, 3)` 假图像（例如 Panthera 为 `{"image": ..., "wrist_image": ..., "state": ..., "prompt": "warmup"}`；Agilex 为 3 相机键名；Aloha/Droid/Libero 按各自键名或通用回退），跑 1 次单条 + 1 次 `batch_size=2` CUDA Warmup，确认无报错后再进入 `serve_forever()`。

---

## 6. 分阶段实施步骤与验收标准（Codex 执行清单）

请按以下 5 个阶段顺序推进，每完成一阶段立即跑对应测试，全部通过后再进入下一阶段：

### Phase 1：模型层实现与单元测试
1. 修改 `src/openpi/models_pytorch/gemma_pytorch.py`（`projection_dim` 与 `num_heads`）与 `preprocessing_pytorch.py`（`NCHW` 统一输出）。
2. 实现 `src/openpi/models_pytorch/rl_token_pytorch.py`。
3. 扩展 `src/openpi/models_pytorch/pi0_pytorch.py`（`PrefixInferenceCachePytorch`、`forward_with_prefix`、`extract_prefix_embeddings`、`prepare_prefix_for_inference`、`sample_actions_from_prefix_cache`）。
4. 编写并运行单元测试：
   - `src/openpi/models_pytorch/rl_token_pytorch_test.py`：
     - 覆盖 `embed_dim == input_dim` 与 `embed_dim != input_dim` 两种投影分支；
     - **掩码不变性断言**：随机篡改 `mask == False` 位置的 `prefix_embs`（例如改成 `1e4`），`encode()` 输出差异必须严格等于 `0.0`，`loss()` 输出及参数梯度差异 `< 1e-7`；
     - **梯度隔离断言**：令 `prefix_embs.requires_grad_(True)`，对 `loss(prefix_embs, mask)` 反向传播后断言 `prefix_embs.grad is None`，且 Encoder / Decoder 全部参数梯度非零且有限；
     - **全零掩码异常断言**：传入全 `False` 行时抛出 `ValueError` 而非产生 `NaN`；
     - **微批次收敛断言**：固定随机种子对 `[2, 16, 64]` 目标优化 50 步，MSE 下降 `> 90%`。
   - `src/openpi/models_pytorch/pi0_rlt_pytorch_test.py`：
     - 使用 `dummy` 配置在 CPU 上验证：
       1. `extract_prefix_embeddings`、`forward_with_prefix`、`prepare_prefix_for_inference` 三条路径在 `image_prefix_mask == True` 位置的 `prefix_out` 最大误差 `< 1e-5`；
       2. 固定初始噪声 `noise`，`sample_actions` 与 `sample_actions_from_prefix_cache` 输出动作最大误差 `< 1e-5`（同时测试 `prefix_len=0` 和 `prefix_len=2` RTC 模式）；
       3. 开启 `pytorch_lora_rank=4` + `pytorch_rtc_config=RTCConfig(max_delay=3)` 执行联合 loss 反向传播，断言 `rlt_module` 与 `lora_B` 收到有效梯度，而 VLA 基座非 LoRA 权重 `grad is None`。

### Phase 2：配置、训练与评估脚本实现
1. 修改 `src/openpi/training/config.py`，新增 `TrainConfig` RLT 字段及 `debug_rlt_pytorch*`、`rlt_pi05_panthera_*` 配置。
2. 实现 `scripts/train_rlt_pytorch.py` 与 `scripts/eval_rlt_pytorch.py`。

### Phase 3：WebSocket 推理服务与端到端集成测试
1. 修改 `src/openpi/serving/websocket_policy_server.py`（`ping_interval=None, ping_timeout=None`）。
2. 实现 `scripts/serve_rlt_policy.py`。
3. 编写并运行 `scripts/train_and_serve_rlt_pytorch_test.py`：
   - 用 `tmp_path` 跑 `debug_rlt_pytorch`（冻结）与 `debug_rlt_pytorch_joint`（联合）各 4 步，校验 `<step>/` 下 `rlt_model.safetensors`、`model.safetensors`、`rlt_config.json`、`optimizer.pt`、`metadata.pt` 齐全，并测试 `resume=True` 从 step 2 续训到 step 4；
   - 调用 `eval_rlt_pytorch.py` 生成并校验 `reconstruction_metrics.json` 与 `pca_2d.png`；
   - 实例化 `RLTPolicyPytorch`（同时测试 `shared_prefix_inference=True` 与 `False`）：
     - 校验单条请求返回 `z_rl` `(64,)`、`proprio`、`ref_chunk`，且 `proprio` 严格等于未归一化输入 `state`；
     - 校验批量请求 `{"batch": [obs_0, obs_1, obs_2]}` 返回 `batch_results` 长度为 3，且固定噪声下 `single` 与 `batch[0]` 的 `z_rl` 误差 `< 1e-5`。

### Phase 4：全量回归测试（确保零破坏）
在 `/data3/panghaoyun/project/openpi` 下运行现有全部 PyTorch 相关测试，必须 **100% 通过**：
```bash
/data3/panghaoyun/miniconda/envs/openpi/bin/pytest \
  src/openpi/models_pytorch/lora_test.py \
  src/openpi/models_pytorch/rtc_test.py \
  src/openpi/models_pytorch/rl_token_pytorch_test.py \
  src/openpi/models_pytorch/pi0_rlt_pytorch_test.py \
  src/openpi/policies/rtc_policy_test.py \
  scripts/train_pytorch_checkpoint_test.py \
  scripts/train_pytorch_accumulation_test.py \
  scripts/merge_lora_checkpoint_test.py \
  scripts/train_and_serve_rlt_pytorch_test.py
```

### Phase 5：A100 真实 Panthera 权重与数据集 GPU 冒烟验收
1. **先检查空闲 GPU**（切勿抢占他人正在满载运行的卡）：
   ```bash
   nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
   ```
   选取一张空闲 A100（例如 `GPU_ID=1` 或 `5`）。
2. **用真实 Panthera LoRA 权重 + 本地 `local/panthera_pillbottle` 数据集跑 20 步冻结 RLT 训练冒烟**：
   ```bash
   HF_LEROBOT_HOME=/data3/panghaoyun/datasets/lerobot_home \
   OPENPI_DATA_HOME=/data3/panghaoyun/.cache/openpi \
   WANDB_MODE=disabled \
   CUDA_VISIBLE_DEVICES=${GPU_ID} \
   /data3/panghaoyun/miniconda/envs/openpi/bin/python scripts/train_rlt_pytorch.py \
     rlt_pi05_panthera_lora_frozen \
     --exp-name _smoke_rlt_panthera_frozen \
     --num-train-steps 20 \
     --save-interval 10 \
     --log-interval 5 \
     --batch-size 8 \
     --num-workers 2 \
     --no-wandb-enabled \
     --overwrite
   ```
   - **验收指标**：20 步内无 NaN/OOM，单卡显存峰值 `< 20 GB`，`rlt_loss`（`mse`）呈明显下降趋势，`checkpoints/rlt_pi05_panthera_lora_frozen/_smoke_rlt_panthera_frozen/20/` 生成完整产物。
3. **跑 `eval_rlt_pytorch.py` 真数据重建评估**：
   ```bash
   HF_LEROBOT_HOME=/data3/panghaoyun/datasets/lerobot_home \
   OPENPI_DATA_HOME=/data3/panghaoyun/.cache/openpi \
   CUDA_VISIBLE_DEVICES=${GPU_ID} \
   /data3/panghaoyun/miniconda/envs/openpi/bin/python scripts/eval_rlt_pytorch.py \
     --config rlt_pi05_panthera_lora_frozen \
     --checkpoint-dir checkpoints/rlt_pi05_panthera_lora_frozen/_smoke_rlt_panthera_frozen/20 \
     --output-dir work/_smoke_rlt_panthera_eval \
     --num-samples 16
   ```
   - **验收指标**：正常输出 `work/_smoke_rlt_panthera_eval/reconstruction_metrics.json` 与 `pca_2d.png`，各项指标有限无 NaN。
4. **跑 `serve_rlt_policy.py` 真实 WebSocket 联调冒烟**：
   - 在本机空闲端口（如 `--port 18089`）后台拉起 `serve_rlt_policy.py --config rlt_pi05_panthera_lora_frozen --checkpoint-dir .../20 --shared-prefix-inference`；
   - 用一段内联 Python 客户端脚本验证：
     1. `GET http://127.0.0.1:18089/healthz` 返回 `200`；
     2. WebSocket 握手 `metadata` 含 `"has_rl_token": True, "z_dim": 2048, "proprio_dim": 7, "chunk_len": 50, "action_dim": 7, "supports_batch": True`；
     3. 发送单条观测与 `{"batch": [obs] * 4}` 批量观测，返回 `z_rl` `(2048,)`、`proprio` `(7,)`、`ref_chunk` `(50, 7)` 全部 `float32` 且无 NaN；
   - 测试完毕后立即关闭后台服务进程并清理临时 `_smoke_*` 大目录（或仅保留评估 JSON 摘要），保持磁盘整洁。

---

## 7. 交付要求

Codex 完成全部编码与 Phase 1–5 验收后，请：
1. 运行 `ruff check`（遵循项目 `pyproject.toml` 的 ruff 规则）处理新增/修改文件的代码规范问题；
2. 在 `feat/pytorch-rlt` 分支整理清晰的 Git 提交（确认未将临时 checkpoint / `work/_smoke_*` 提交进仓库）；
3. 输出简洁的完成报告，列出：
   - 分支名与 commit hash 列表
   - 全部 `pytest` 用例通过数量与耗时
   - Phase 5 真权重 20 步冒烟的起止 `mse` / `cosine_sim`、单卡峰值显存，以及 `serve_rlt_policy.py` 单条与 `batch=4` 的实测推理延迟（`ms`）
