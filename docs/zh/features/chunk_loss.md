# 分块损失计算

分块损失（Chunk Loss）将损失计算分块流水处理，避免大词表场景下logits全量物化带来的显存峰值。

## 功能原理

大词表模型中，`lm_head`的完整logits形状为`[batch, seq_len, vocab_size]`。普通`chunk_loss`按`chunk_size`分块计算logits和损失。冻结`lm_head.weight`时（例如仅训练LoRA适配器），每块仍计算传回隐藏层的梯度，但跳过输出层权重梯度的分配和累加。此优化适用于普通`chunk_loss`和CCE融合实现。

## 配置方法

Chunk Loss通过`config.yaml`的`memory`段开启。开关是否生效取决于所用训练入口的
接线（各示例接法不同，以对应示例的README为准）；完成接线的入口会按配置自动设置
模型属性`enable_chunk_loss` / `chunk_size`，无需手工改模型：

```yaml
memory:
  chunk_loss: true
  chunk_loss_size: 512   # 每块处理的token数
```

`chunk_loss_size` 是每块的序列token数，必须为正整数，建议不超过4096，默认值为512。字段校验在`FSDPTurboConfig.__post_init__`的`validate_chunk_loss_config`中；chunk loss不能与head/root的recompute/swap_activation钩子叠加（启动时报错）。开启后模型前向按块计算lm_head与交叉熵，`logits=None`。

## CCE融合实现

公共入口`fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused.chunk_loss_cce_fused`提供基于Cut Cross-Entropy的词表分块实现。NPU Triton后端按词表tile执行投影和在线softmax，默认只保存反向重算所需的输入与logsumexp，不物化完整logits。标签移位和loss归一化由调用方负责。

```python
loss = chunk_loss_cce_fused(
    hidden_states,
    head_weight,
    shift_labels,
    vt=4096,
    seq_chunk_size=1024,
    store_logits=False,
    enable_dynamic_weight_grad_tiling=False,
)
```

`enable_dynamic_weight_grad_tiling`默认关闭。关闭时，NPU Triton后端保留原始整表非原地乘法，隐藏梯度先转为输入类型再缩放。设为`True`后，隐藏梯度先在FP32下缩放再转换，舍入结果可能略有不同。权重梯度按行原地缩放，按192 MiB单块数据预算、隐藏维度和乘法提升后的数据类型计算行数，最少1行、最多8192行。该预算不限制后端总临时显存。此选项独立于`vt`和`seq_chunk_size`，不改变eager后端。

`store_logits`默认值为`False`。开启后，前向以hidden states的dtype保存完整logits，反向直接读回并跳过词表tile重算，以减少矩阵乘。该模式额外占用`N_valid * vocab_size * element_size`字节显存，其中`N_valid`为过滤忽略标签后的token数。使用`seq_chunk_size`时，各分块logits均保留到反向，因此减小分块不会降低这部分总显存占用。

`store_logits`由训练调用方通过Python API传入，不属于`FSDPTurboConfig.memory`字段。在`no_grad`评估或输入均不要求梯度时不会保存完整logits。未开启该选项时，反向仍按原路径重算logits。

## 与上下文并行（CP）的关系

Qwen3.8和Kimi K3的Chunk Loss均支持与CP组合。Kimi K3在超长序列（100k+）下推荐同时开启。CP前向（`fsdp_turbo/models/kimi/kimi_k3/kimi_k3_cp.py`）检测到
`memory.chunk_loss`后走`cp_chunk_lm_loss`（`fsdp_turbo/distributed/context_parallel/loss.py`）：

- CP的`loss_function_patches`负责全局label shift对齐与跨rank loss规约，仍会在本rank物化完整的local logits。
- Chunk Loss通过逐块计算规避全量logits物化，需要接管完整的hidden states → lm_head → loss计算流程。
- 标签仍按**完整序列**全局移位后切分到本rank（与CP感知损失同一套`_shift_and_shard_labels`），跨rank边界样本不丢失。
- hidden states按`chunk_size`分块，逐块通过`torch.func.grad_and_value`计算logits与梯度，任意时刻只物化一个`[chunk_size, vocab]`块。
- 跨rank归一化沿用CP损失机制：loss和在forward内all-reduce（反向乘`world_size`补偿FSDP平均），分母为全局有效token数。
- 输出`logits=None`（训练器只消费`loss`）。

此外，GLM-5.2的原生KV-AllGather在模型内完成label对齐，允许与`memory.chunk_loss`组合使用。

DeepSeek-V4.1的原生KV-AllGather CP支持`memory.chunk_loss: true`，并以`memory.chunk_loss_size`控制每次输出头投影的token数。它通过输出头回调复用`cp_chunk_lm_loss`的标签移位、CP切分和全局归一化，同时保留DeepSeek输出头的计算精度设置。这样既保留跨rank边界的下一个token目标，也避免物化完整本地序列的logits。用法见[上下文并行](./context_parallel.md)。

DeepSeek-V4.1的packed-TND CP也支持`memory.chunk_loss: true`。完整labels先全局移位并屏蔽文档边界，再按runtime切点取本地目标；分母使用整条打包流的有效目标数，CP汇总loss并补偿FSDP梯度平均。支持不等长shard和全忽略标签，后者返回零loss及零梯度。padding标签须由上游数据处理设为`-100`。输出采用Transformers的`ModelOutput`，使FSDP能够识别loss并安装反向钩子。可与Block级重计算同时启用，须设置`flatten_inputs: true`、`early_stop: false`，且重计算范围不能包含head或根模块；详见[激活重计算](recompute.md)。

BSND与TND共用`cp_chunk_lm_loss`完成分块计算、CP归约和全局归一化。TND通过可选参数`local_shift_labels`传入已移位、已屏蔽文档边界且已按runtime切分的本地标签，形状须与`hidden_states.shape[:-1]`一致；该参数优先于`labels`，函数不再对其移位、补齐或切分。TND同时通过`num_items_in_batch`传入全局有效目标数。未提供`local_shift_labels`时，函数保持原有的完整标签移位及等长CP切分行为。

其他模型或CP实现仍需检查各自的接线，不能据此直接开启两者组合。

## 适用场景

- 大词表模型（vocab_size > 100k）
- 超长序列训练（seq_len > 32k）
- 显存紧张、无法承受全量logits物化的场景
