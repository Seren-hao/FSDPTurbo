# Fully Sharded Data Parallel (FSDP2)

The core of FSDPTurbo is fully sharded data parallelism based on PyTorch FSDP2: model parameters, gradients, and optimizer states are all stored sharded across the DeviceMesh, parameters are AllGathered on demand during the forward pass, and gradients are ReduceScattered during the backward pass, greatly reducing the per-card device memory usage.

## Basic Usage

Configure the parallel plan through the Python API and apply FSDPTurbo to the model:

```python
from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import (
    DistributedConfig,
    FSDPPlanConfig,
    FSDPTurboConfig,
)

config = FSDPTurboConfig(
    distributed=DistributedConfig(
        fully_shard_parallel_size=8,
        fsdp_plan=FSDPPlanConfig(
            param_dtype="bf16",
            reduce_dtype="fp32",
            num_to_forward_prefetch=1,
            num_to_backward_prefetch=1,
        ),
    ),
)
model = FSDPTurbo(config, model)
```

The corresponding YAML configuration:

```yaml
distributed:
  fully_shard_parallel_size: 8
  fsdp_plan:
    apply_modules:
      model.layers.{*}: {}
      model.embed_tokens: {}
      lm_head: {}
    param_dtype: "bf16"
    reduce_dtype: "fp32"
    num_to_forward_prefetch: 1
    num_to_backward_prefetch: 1
```

## Key Capabilities

### Mixed Precision

`param_dtype` / `reduce_dtype` / `output_dtype` control the precision of the forward computation, gradient reduction, and output, respectively. A typical configuration is `param_dtype: bf16` + `reduce_dtype: fp32`, which balances training speed and numerical stability.

### Communication Prefetch

- `num_to_forward_prefetch`: prefetches the full parameters of the next N layers ahead of time during the forward pass, hiding the AllGather communication.
- `num_to_backward_prefetch`: prefetches the parameters of the next N layers ahead of time during the backward pass, hiding the communication. Setting it to `0` disables backward prefetching, including the default one-layer prefetch built into FSDP2.
- Expert parameter forward prefetch: when `num_to_forward_prefetch > 0` and `ep_plan.apply_efsdp_modules` is configured, at the forward entry of each layer, in addition to prefetching the subsequent layers, the expert parameters of the current and subsequent layers are also prefetched, overlapping the expert AllGather with the attention computation without an extra switch; the experts units do not hold a forward prefetch list themselves, avoiding prefetching in the wrong direction from the experts' pre-forward during activation recomputation. The `custom` implementation also emits the current layer's experts at the layer entry through `hook_modules`.
- `prefetch_modules`: optional, a list of `apply_modules` patterns arranged in the actual forward execution order, with each pattern listed exactly once. During config initialization, the list type and whether the patterns are complete and free of duplicates are checked; the validation does not change the user-specified order. Within a pattern, modules are expanded in module registration order, and overlapping matches keep only their first occurrence; the backward pass uses the reverse of the expanded list. When not configured, the module registration order is used.
- `hook_modules`: specifies the communication hook modules (such as `model.language_model.layers.{*}`), enabling fine-grained communication scheduling.
- `prefetch_wait_a2a` (default `false`): schedules the AllGather prefetched in each layer's forward pass (including the expert parameter AllGather emitted at the layer entry described above) after the completion event of the previous layer's expert a2a (dispatch/combine), preventing the prefetch AG from competing with the expert a2a for bandwidth. This requires `ep_plan.apply_efsdp_modules` to be configured; when `backward_prefetch_on_moe_input` is not enabled, it additionally requires `num_to_forward_prefetch > 0`.
- `backward_prefetch_on_moe_input` (default `false`): moves the backward parameter prefetch launch point of MoE layers from the FSDP pre-backward hook to the grad hook of the MoE forward input tensor—once that gradient is ready, the backward pass of the current layer's dispatch a2a has just completed, so the prefetch AllGather overlaps with the pure-computation backward within the layer and no longer conflicts with a2a; dense layers and expert units block FSDP2's default backward prefetch through the `[self]` placeholder. Only `fsdp_implementation: native` is supported, and it requires `num_to_backward_prefetch > 0` and `ep_plan.apply_efsdp_modules` to be configured. When used together with `prefetch_wait_a2a`, the prefetch AllGather stream waits first for the completion event of the current layer's a2a backward pass. Currently only coarse-grained sharding is supported: the entire layer as one FSDP unit (such as `model.layers.{*}`), with experts wrapped independently via `apply_efsdp_modules`; fine-grained configurations that wrap sub-units such as `self_attn` and `mlp` independently within a layer are not supported.

The execution order of multimodal models may differ from the module registration order. For example, DeepSeek-V4.1 runs the vision tower and aligner first and then enters the language layers, so the following should be configured in its `fsdp_plan`:

```yaml
prefetch_modules:
  - model.embed
  - model.vision
  - model.aligner
  - model.layers.{*}
  - model.head
```

`examples/deepseek_v41/config_A5.yaml` uses the whole-tower prefetch order above, with a forward and backward prefetch depth of 1. `examples/deepseek_v41/config_A3.yaml` and `examples/deepseek_v41/config_tnd.yaml` wrap the vision tower in chunks, with a prefetch order of `model.embed`, `model.vision.patch_embed`, `model.vision.blocks.{*}`, `model.aligner`, `model.layers.{*}`, `model.head`, and also a forward and backward prefetch depth of 1.

This order only affects parameter prefetching and does not change the FSDP wrapping order or the model computation. Each rank must follow a consistent communication order; if the model's backward order is not the reverse of the forward order, explicit backward prefetching should be disabled.

### CPU Offload

When device memory is insufficient, parameter and gradient CPU offloading can be enabled:

```yaml
fsdp_plan:
  cpu_offload: true    # Offload parameters/gradients to the CPU to further reduce device memory usage
  pin_memory: true
```

Modules excluded by `ignored_modules` only migrate the parameters and buffers that are not yet managed by FSDP or `pre_fsdp_hook`. Expert submodules that have been sharded independently, Host storage submodules, and their shared tensors retain their original device affinity, avoiding device information inconsistency caused by directly modifying the DTensor storage under CPU Offload; meta tensors are still handled by the subsequent materialization flow.

### Selective Sharding

- `apply_modules`: applies FSDP2 sharding only to the specified modules, supporting `model.layers.{*}` level wildcards.
- `ignored_modules`: excludes the specified modules (such as a frozen vision encoder).

### Custom Implementation Path

`fsdp_implementation: native` uses PyTorch's native FSDP2; `fsdp_implementation: custom` uses FSDPTurbo's custom implementation, which provides finer-grained communication scheduling capabilities.

The custom implementation shares the completion-event queues of AllGather copy-out and gradient reduction across communication contexts, with each queue limiting host submission to at most 2 in-flight operations; when the upper limit is reached, the host waits for the earlier operation to complete before submitting the next one. The AllGather queue tracks the already-launched copy-out consumers, and parameter prefetches not yet consumed are still controlled by the prefetch depth; the reduction queue covers ReduceScatter, the optional AllReduce, and the subsequent division and type conversion. This limit reduces the backlog of communication buffers and does not constitute a hard upper bound on the model's total device memory.

The queues reuse `fsdp_turbo.utils.inflight.InflightQueue` and also serve the activation restore budget. The throttling queries the events first and synchronizes the host only when there are still incomplete operations and the upper limit is reached; a plain `event.wait()` only establishes a device execution dependency and cannot stop the CPU from continuing to submit, so it cannot replace the submission throttling here.

## Checkpoint-based Resumable Training

The `checkpoint` configuration section controls the saving/restoring of weights and optimizer states. See [Checkpoint-based Resumable Training](./checkpoint_resume.md) for details.
