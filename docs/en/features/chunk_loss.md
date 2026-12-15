# Chunk Loss Computation

Chunk loss computation (Chunk Loss) processes the loss computation in pipelined chunks, avoiding the device memory peaks caused by fully materializing logits in large-vocabulary scenarios.

## How It Works

In large-vocabulary models (e.g., vocabulary 150k+), the logits output by `lm_head` have the shape `[batch, seq_len, vocab_size]`, and fully materializing them occupies a large amount of device memory. Chunk Loss splits the hidden states along the sequence dimension by `chunk_size`, computes the logits and loss chunk by chunk through `lm_head`, uses `torch.func.grad_and_value` to compute and accumulate gradients chunk by chunk, and finally aggregates them into the total loss.

## Configuration

Chunk Loss is enabled through the `memory` section of `config.yaml`. Whether the switch takes effect depends on the
wiring of the training entry point used (each example is wired differently; refer to the README of the corresponding example); an entry point that has completed the wiring automatically sets the
model attributes `enable_chunk_loss` / `chunk_size` according to the configuration, with no manual model modification required:

```yaml
memory:
  chunk_loss: true
  chunk_loss_size: 512   # Number of tokens processed per chunk
```

`chunk_loss_size` is the number of sequence tokens per chunk; it must be a positive integer, is recommended not to exceed 4096, and defaults to 512. Field validation is performed in `validate_chunk_loss_config` of `FSDPTurboConfig.__post_init__`; chunk loss cannot be stacked with the recompute/swap_activation hooks of the head/root (an error is raised at startup). Once enabled, the model forward pass computes `lm_head` and the cross-entropy chunk by chunk, with `logits=None`.

## Relationship with Context Parallelism (CP)

Qwen3.8 and Kimi K3 both support combining Chunk Loss with CP. For ultra-long sequences (100k+), Kimi K3 recommends enabling both at the same time. The CP forward pass (`fsdp_turbo/models/kimi/kimi_k3/kimi_k3_cp.py`) detects
`memory.chunk_loss` and then uses `cp_chunk_lm_loss` (`fsdp_turbo/distributed/context_parallel/loss.py`):

- CP's `loss_function_patches` is responsible for global label shift alignment and cross-rank loss reduction, but it still materializes the full local logits on the local rank.
- Chunk Loss avoids fully materializing logits by computing chunk by chunk, and needs to take over the entire hidden states → lm_head → loss computation flow.
- Labels are still globally shifted over the **complete sequence** and then split to the local rank (using the same `_shift_and_shard_labels` as the CP-aware loss), so samples crossing rank boundaries are not lost.
- The hidden states are chunked by `chunk_size`, and the logits and gradients are computed chunk by chunk with `torch.func.grad_and_value`, so only one `[chunk_size, vocab]` chunk is materialized at any time.
- Cross-rank normalization follows the CP loss mechanism: the loss is all-reduced within the forward pass (and the backward pass multiplies by `world_size` to compensate for FSDP averaging), and the denominator is the global number of valid tokens.
- The output is `logits=None` (the trainer only consumes `loss`).

In addition, GLM-5.2's native KV-AllGather performs label alignment inside the model and can be combined with `memory.chunk_loss`.

DeepSeek-V4.1's native KV-AllGather CP supports `enable_chunk_loss: true` and controls the number of tokens output by the head projection each time with `chunk_loss_size`. It reuses the label shift, CP splitting, and global normalization of `cp_chunk_lm_loss` through an output head callback, while retaining the precision settings of the DeepSeek output head. This preserves the next-token targets across rank boundaries and also avoids materializing the logits of the complete local sequence. See [Context Parallelism](./context_parallel.md) for usage.

DeepSeek-V4.1's packed-TND CP also supports `memory.chunk_loss: true`. The complete labels are first globally shifted and masked at document boundaries, and then the local targets are taken according to the runtime split points; the denominator uses the number of valid targets of the entire packed stream, and CP aggregates the loss and compensates for FSDP gradient averaging. It supports uneven-length shards and fully ignored labels, the latter of which returns zero loss and zero gradients. Padding labels must be set to `-100` by upstream data processing. The output uses the Transformers `ModelOutput`, enabling FSDP to recognize the loss and install the backward hooks. It can be enabled together with block-level recomputation, but `flatten_inputs: true` and `early_stop: false` must be set, and the recomputation scope must not include the head or the root module; see [Activation Recomputation](recompute.md) for details.

BSND and TND share `cp_chunk_lm_loss` to perform chunked computation, CP reduction, and global normalization. TND passes the local labels—already shifted, masked at document boundaries, and split according to runtime—through the optional argument `local_shift_labels`, whose shape must match `hidden_states.shape[:-1]`; this argument takes precedence over `labels`, and the function no longer shifts, pads, or splits it. TND also passes the global number of valid targets through `num_items_in_batch`. When `local_shift_labels` is not provided, the function keeps the original behavior of complete label shifting and equal-length CP splitting.

Other models or CP implementations still need to check their own wiring and cannot enable the combination based on this alone.

## Applicable Scenarios

- Large-vocabulary models (vocab_size > 100k)
- Ultra-long-sequence training (seq_len > 32k)
- Scenarios with tight device memory that cannot afford fully materializing logits
