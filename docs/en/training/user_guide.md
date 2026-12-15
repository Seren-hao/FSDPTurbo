# User Guide

FSDPTurbo provides an end-to-end large language model training solution covering distributed pretraining and distributed fine-tuning.

In [Quick Start](./quick_start_fsdpturbo.md), you can quickly master the pretraining and fine-tuning tasks of large language models based on the Qwen3.5-27B model. The following table describes in detail how to use models with FSDPTurbo.

**Table 1** Model training solutions and usage instructions

| Category | Content | Application Scenarios | Description |
|---|---|---|---|
| Pretraining | [Distributed Pretraining of Large Models](./pretrain/pretrain.md) | Offline pretraining of models based on large-scale unlabeled corpora | FSDPTurbo directly loads Hugging Face-format weights with no offline weight conversion; the dtype conversion is done by the training script according to the `torch_dtype` configuration. Data is automatically loaded and tokenized at startup, with no preprocessing required. |
| Fine-tuning | [Model Fine-Tuning](./finetune/finetune.md) | Full-parameter fine-tuning based on a pretrained model using instruction/conversation data | The model size, sequence length, batch size, and parallelism scale need to be adjusted according to the number of devices and device memory capacity. |

## Training Workflow Overview

The FSDPTurbo training workflow is as follows:

1. **Write the training entry point** (`train.py`): Load the model in the native Transformers way and apply parallelization with `FSDPTurbo(config, model)`.
2. **Write the training configuration** (`config.yaml`): Configure the model path, optimizer, dataset, parallel strategy, and memory optimization.
3. **Write the launch script** (`run.sh`): Launch distributed training via `torchrun`.

Core code:

```python
import torch
from transformers import AutoModelForCausalLM

from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import load_config_from_yaml
from fsdp_turbo.training.trainer import BaseTrainer


class MyTrainer(BaseTrainer):
    def build_model(self):
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model.model_name_or_path,
            torch_dtype=torch.bfloat16,
        )
        return FSDPTurbo(self.config, model)   # Apply parallelization with one line of code


config = load_config_from_yaml("config.yaml")
trainer = MyTrainer(config=config)
trainer.setup()
trainer.train()
```

## Optimizer Configuration

Common learning rate, weight decay, and training control items are located in `optimizer`. To combine multiple optimizers, list them by name under `optimizer.optimizers`; the `type` of each entry selects the implementation, and the remaining keys serve as constructor arguments; `lr` and `weight_decay` are the default values used when an entry does not set them. For all configurable fields and default values of `type: AdamW`, see `AdamWOptimizerConfig` in `fsdp_turbo/fsdp_turbo_config.py`; an incorrect field name will cause an error when the configuration is loaded. For example, to enable AdamW state swapping:

```yaml
optimizer:
  lr: 1.0e-4
  weight_decay: 0.01
  optimizers:
    adamw:
      type: AdamW
      betas: [0.9, 0.95]
      swap: true
```

When `optimizers` is not specified, the original `optimizer_type`, `adam_beta1`, `adam_beta2`, and `adam_epsilon` approach is used, and `optimizer_type: AdamWSwap` still uses the original swapping implementation. Custom optimizers are also written as `optimizers` entries, with parameters specified via `optimizer.routes`.

## Differences from Native Transformers Training

The main differences between FSDPTurbo and native Hugging Face Transformers training:

- **Parallelization**: FSDP2/TP/EP/CP multi-dimensional parallelism is applied automatically through `FSDPTurbo(config, model)`, with no need to write distributed code manually.
- **Configuration**: Training parameters and parallel strategies are managed centrally through YAML configuration files.
- **Data loading**: A built-in data loader based on Hugging Face `datasets` supports plain text and multimodal conversation data.
- **Training workflow**: `BaseTrainer` encapsulates the training loop, providing capabilities such as checkpoint-based resumable training, gradient clipping, and log monitoring.

## Typical Training Scenarios

- **Dense model training**: Dense models such as Qwen3.5-27B, configured with FSDP2 + TP + Ulysses CP + recomputation.
- **MoE model training**: MoE models such as Qwen3.5-35B-A3B, adding EP + EFSDP on top of the dense configuration.
- **Multimodal model training**: Multimodal models such as Qwen3.5, loading image-text data through `is_multimodal` and the conversation column configuration.
- **Online packing**: At startup, multiple multimodal samples are merged into packed-TND records. Enable it via `data.pack_online`. For details, see [Online Packing](../features/online_packing.md).

## Data and Online Packing Configuration

Data loading configuration items are validated in `validate_data_config` of `FSDPTurboConfig.__post_init__`.

| Configuration Item | Default Value | Description |
|---|---|---|
| `data.pack_online` | `false` | Builds the pack plan at startup without writing it to disk; corresponds to Megatron `--pack` |
| `data.max_documents_per_pack` | `0` | Maximum number of documents in a single pack; `0` means unlimited |
| `data.pack_oversized_policy` | `"error"` | Policy for oversized documents: `error` reports an error, `skip` skips, `truncate` truncates to `max_seq_length` |
| `data.balance_sample_lengths` | `false` | When the `batch_size` of each data rank is an integer greater than 1, balances the number of valid tokens within the same global micro-batch |
| `data.sample_length_column` | `null` | Optional precomputed token count column used for sample length balancing |

`data.pack_online: true` requires `data.is_multimodal: true` and `data.sfa_layout: "TND"`;
`data.max_documents_per_pack` must be a non-negative integer; `data.pack_oversized_policy` can only be
`error`, `skip`, or `truncate`. For the complete behavior and limitations, see [Online Packing](../features/online_packing.md).

Sample length balancing applies to unpacked data. For details, see [Sample Length Balancing](../features/sample_length_balancing.md).

For details, see the [Supported Models list](../models/supported_models.md) and the [Model Adaptation Guide](../develop/model_adaptation.md).

For DeepSeek-V4.1, when `data.sfa_layout: "TND"` is set, you can also enable `memory.chunk_loss: true`,
and control the number of tokens per chunk of the output head via `memory.chunk_loss_size`. Labels are shifted along the complete packed stream, document boundaries are masked, and global normalization is applied,
supporting unequal-length CP shards and fully ignored labels; padding labels must be set to `-100` by upstream data processing.
This combination can also enable block-level recomputation, which requires setting `flatten_inputs: true` and `early_stop: false`, and the recomputation scope must not include the head or root modules. For details, see [Chunk Loss Computation](../features/chunk_loss.md) and [Activation Recomputation](../features/recompute.md).

The EP communication method is selected via `distributed.ep_plan.dispatcher` (default `all2all`); fused operators are controlled via
`use_fused_ops` (default `true`).
An invalid dispatcher directly reports an error during configuration initialization. For detailed usage, see [Expert Parallelism](../features/expert_parallel.md).
When MoonEP is used on Ascend, you can set `*_use_udma` per operator in `distributed.ep_plan.moonep_config`, for example, `dispatch_use_udma: true`. Each switch is disabled by default.

The Engram backend of DeepSeek-V4.1 is selected via `ops.engram_gate`: `eager` (default),
`pypto`, or `tilekernels`; other values are rejected during configuration initialization. This parameter replaces
`model.use_fused_engram` and `model.tilekernels.engram_gate`, and the three implementations are mutually exclusive.
Native KV-AllGather CP requires `eager`. For the migration approach and TileKernels input constraints, see
[TileKernels Engram Gate](../features/tilekernels.md#engram-gate).

Kimi K3's Hybrid P2P is enabled via `distributed.cp_plan.kda_backend: hybrid_p2p`;
`distributed.ulysses_parallel_size` and `distributed.kda_p2p_parallel_size` set the Ulysses and P2P parallelism, respectively, and the total CP size is the product of the two.
`kda_p2p_parallel_size` defaults to 1, and `kcp_parallel_size` of Hybrid P2P remains 1.
When using Ulysses or KCP, keep `kda_p2p_parallel_size` at 1. For configuration examples, see [Context Parallelism](../features/context_parallel.md).
After enabling `memory.recompute`, you can use a module list or structured configuration in `memory.recompute_plan`.
When using operator replay, specify the cache scope and an optional `quantizer` via `op_replay_scopes`, and configure the swap capacity and prefetch via `memory.swap_plan`. For details, see [Activation Recomputation](../features/recompute.md).
Setting `memory.recompute_plan.swap_inputs: true` swaps the checkpoint boundary inputs specified by `apply_modules`. Input swapping and operator replay share `memory.swap_plan`. For details, see [Activation Recomputation](../features/recompute.md).
The sparse attention and Lightning Indexer tuning items of MiniMax-M3.1-Flash are configured via `model.minimax_plan`, including `index_chunk_size` (default `2048`, must be a positive integer), `enable_msa_fast_opt` (default `true`), `enable_skip_fa_indexer` (default `false`), `enable_fa_build_block_mask` (default `false`), `enable_indexer_bf16` (default `false`), `msa_direct_fwd_cache_layer_num` (default `0`), and the optional `index_topk_blocks` (default `null`, truncated to the model upper limit when set).

Quantization is selected via `quantization.quantization_plan.converters`, for example,
`quantize.linear.w4a16` and `quantize.moe.w4a16`. W4A16 always uses
`block_size: 32`, and the expert weight layout is specified by `extra_args.weight_layout`.
`FSDPTurboConfig.validate_quantization_config` performs the validation during initialization and computes the recomputation flags.
The model is quantized first, and then independent expert computation methods are wrapped via `expert_parallelize_modules`;
standard EP does not require a second quantization. For configuration examples and limitations, see [Quantization Training](../features/quantization.md).
Set `memory.swap_activation: true` and select `memory.swap_activation_plan.impl: stash` to choose the activation swapping scope via `apply_modules`. All swappable tensors enter a shared cache; setting `memory.swap_plan.eviction_policy: size_order` prioritizes evicting large payloads under capacity pressure, and small tensors are also subject to capacity management. This policy, along with `fifo` (default) and `belady`, requires a `keep_rate` greater than 0 to retain candidate tensors and reflect the selection difference. This mode supports only `memory.swap_backend: local`, shares the cache configured by `memory.swap_plan` with input swapping and operator replay, and ends iterations uniformly via `FSDPTurbo.on_step_end()`. For details, see [Activation Swapping](../features/swap_activation.md).

After setting `distributed.vocab_parallel_size > 1` and specifying the embedding layer in `distributed.vp_plan.apply_modules`, VP shards the vocabulary along DTensor's `Shard(0)`. If only one of the two is satisfied, a warning is issued and VP is skipped. The last shard may be shorter or empty; weights and checkpoints both use the original vocabulary row count, and the input ID range is `[0, num_embeddings)`.

Setting `distributed.vp_plan.host_by_cpu: true` keeps the trainable vocabulary that does not use `padding_idx` and the Adam states on the host. V-FSDP size is 1, VP shards rows, VDP replicates the same window, and the product of the VP and VDP sizes equals the total number of processes. Replicas aggregate gradients by row before clipping or updating. The `meta` host vocabulary must be initialized by the model or loaded from a checkpoint before lookup. Lookup still uses all-to-all; the Trainer automatically applies SparseAdam to hit rows and includes sparse gradients in global clipping. The weights and states of miss rows remain unchanged, and this update does not apply AdamW weight decay to the vocabulary.

The CPU vocabulary enables request-side deduplication (`dedup`), device-side cross-microbatch gradient merging (`device_merge`), and side-stream asynchronous gradient return (`async_offload`) by default; each can be disabled separately. When `device_merge: true`, the device gradients of each micro-batch are retained, sorted and merged uniformly before clipping or updating, and then only the unique rows are returned; when disabled, you can set `device_sort: true` to sort the rows of each return, and cross-microbatch merging is still performed on the CPU. `device_sort` is disabled by default, consistent with MM. After enabling `prefetch: true`, each rank can call `finish = embedding.vp_prefetch(ids)` in advance and call `finish()` once when consuming. In this case, enabling `prefetch_split` defers the second all-to-all until consumption. When prefetch is disabled for the host vocabulary, `prefetch_split` has no effect. The device vocabulary requires both `prefetch` and `prefetch_split` to be disabled. All ranks must initiate and complete collective communication in the same order.

SparseAdam reuses the PyTorch sparse update formula; momentum is created via `zeros_like(param)` with a dtype consistent with the vocabulary parameters, consistent with MM.
