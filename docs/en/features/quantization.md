# Quantization Training

FSDPTurbo's `fsdp_turbo/quantization/__init__.py::apply_quantization_plan`
reads the configuration and calls torchao's `quantize_`. Quantization configuration, module conversion, and computation are implemented in
[torchao-ascend](https://gitcode.com/Ascend/torchao-ascend); FSDPTurbo handles parallel communication and weight caching.
torchao-ascend is the repository name, and the Python package is named `torchao_ascend`.

## Initialization and Import Order

`fsdp_turbo/quantization/__init__.py` imports torch first and then attempts to activate torchao-ascend via `import torchao_ascend`.
The latter calls `torchao_ascend/__init__.py::activate()`, registers the quantization converters, and
mounts features such as `mxfp8` and `distributed` into the torchao namespace through `_mount_into_torchao()`.
Upper-layer callers uniformly import the public API from `fsdp_turbo.quantization`. The weight types and recomputation APIs are exported
as raw objects directly via `from torchao.distributed import ...`; when the import fails, these backend APIs are not exposed,
and the caching interface and empty quantization configurations remain usable.

A standalone `import fsdp_turbo` does not explicitly activate the quantization extension. When the quantization dependencies are not installed,
non-quantized training can still be imported; actually using quantization or the compatible APIs requires installing torchao, torchao-ascend, and their runtime dependencies.
`fsdp_turbo/quantization/mx_group_gemm.py::mx_quant_group_gemm()` lazily imports `torchao_ascend` when called,
ensuring that calling this entry point standalone also activates the extension; when it is already activated, it is not registered again.

External scripts that want to use the same initialization entry point can import in the following order:

```python
import fsdp_turbo.quantization
from torchao.mxfp8 import MXFP8GMMConfig
```

## Upper-Layer Framework Compatibility Interface

`fsdp_turbo/quantization/__init__.py::build_model_converter`
preserves the calling convention of upper-layer frameworks. The `convert()` method of the returned object reuses
`apply_quantization_plan()` and calls `torchao.quantization.quantize_()` in the order of `converters`,
with the conversion performed by the handlers registered by torchao-ascend; the old converter registry is no longer used.

```python
from fsdp_turbo.quantization import build_model_converter

build_model_converter(quantization_plan).convert(model)
```

`fsdp_turbo.quantization` uniformly exports the following APIs, and the former `converter` and `core` directories have been removed:

- Model conversion: `build_model_converter` and `ModelConvertersContainer`.
- Weight types: `PreQuantWeight` and `PostQuantWeight`.
- Recomputation: `MXFP8WeightPhase`, `ensure_mxfp8_backward_phase`, `mark_module_for_recompute`,
  `mxfp8_recompute_context`, `register_recompute_aware_group`,
  `resolve_live_post_quant_weight`, and `select_recompute_aware_phase`.
- Framework cache: `cached_weight_quant`, `clear_weight_cache`, and `hook_optimizer_step`.

The weight type and recomputation APIs are provided by torchao-ascend, and the public entry points return the original classes, enums, and functions,
keeping `isinstance()` checks and phase markers consistent. The cache APIs directly export the implementations in `cache.py`,
sharing the same cache state with FSDPTurbo internals. Upper-layer projects must migrate their import paths accordingly.

The grouped matrix multiplication entry point has moved to `fsdp_turbo/quantization/mx_group_gemm.py::mx_quant_group_gemm`:

```python
from fsdp_turbo.quantization.mx_group_gemm import mx_quant_group_gemm

output = mx_quant_group_gemm(inputs, weight, group_list, quant_config)
```

This entry point retains the input quantization, two-axis weight quantization, W4A8 conversion, and LP-AG weight reuse flows;
the underlying operators are dispatched through `fsdp_turbo.ops.quantize`. In addition, when recomputation is enabled, callers can pass
`weight_owner` and `weight_attr`; these two arguments must be provided when using the LP-AG `PostQuantWeight`.
`fsdp_turbo/ops/npu/mx_grouped_matmul.py::MxGroupedMatmul.backward()` imports
`resolve_live_post_quant_weight()` from `torchao.distributed` to locate the current weight after switching the weight phase.
This grouped quantization computation requires the NPU backend.
Accordingly, the optimizer still cleans up the cache held by the framework via `fsdp_turbo.quantization.hook_optimizer_step()`.

In the W4A8 branch, `mx_to_block_mx_quant()` returns the quantized weight, the -1-axis scale, and the -2-axis scale in order.
Linear weights use the `[N, K]` layout, and the forward pass uses the -1-axis scale; GMM weights use the `[E, K, N]` layout,
and the forward pass reduces along the K dimension (-2 axis), so the third return value is used. The input gradient computation of GMM uses the transposed weight,
corresponding to the second return value (-1-axis scale), and performs `transpose(1, 2)` on the scale.
The `fwd` and `bwd` variable names in the underlying wrapper follow the Linear context and do not represent the forward/backward order in GMM.
`mx_to_block_mx_quant()` registers backends through `fsdp_turbo.ops.mx_to_block_mx_quant`,
and the original `fsdp_turbo.ops.quantize` import path remains usable.
NPU weights use the `ascendc` backend by default, while other devices use the pure-PyTorch `eager` implementation.
It also falls back to `eager` when CANN operators are missing, and the backend can be explicitly selected via `ops.mx_to_block_mx_quant`.
The `eager` implementation first converts the E8M0 shared exponent to FP32 and then subtracts, avoiding wrap-around of small exponents in `uint8` subtraction.

## Integrating the Weight Cache with External Training Frameworks

`fsdp_turbo.quantization.hook_optimizer_step(model, optimizer)` now supports external calls,
without requiring FSDPTurbo's built-in Trainer. After the upper-layer framework creates the model and optimizer, call it once before the first quantization:

```python
from fsdp_turbo.quantization import hook_optimizer_step

hook_optimizer_step(model, optimizer)
```

This function wraps `optimizer.step()` and calls `clear_weight_cache()` before updating the weights.
Within the same step, `cached_weight_quant()` can reuse the quantization results; after the parameters are updated, the next call re-quantizes.
The backward pass and recomputation of the step must be completed before calling `optimizer.step()` to avoid using released cache.
The built-in Trainer's `build_optimizer()` already installs this hook, so no additional call is needed when using the built-in training flow.
The current interface uses process-level cache and installation markers and targets a single training optimizer.

## Configuration Method

The following is a W4A16 QAT configuration example. Module names need to be adjusted according to the actual model:

```yaml
quantization:
  quantization_plan:
    block_size: 32
    converters:
      - quantize.linear.w4a16
      - quantize.moe.w4a16
    quant_apply_modules:
      - "model.layers.*"
    quant_ignored_modules: []
    extra_args:
      weight_layout: out_first
```

`W4A16GMMConfig.weight_layout` describes the original storage orientation of each expert weight:
`out_first` means `[out, in]`, and `in_first` means `[in, out]`.
The default `auto` decides based on the input dimensions; square matrices are treated as `out_first` by default.
Square matrices originally stored in `in_first` must explicitly configure `in_first` to avoid mistaking a transpose for a reshape.

In the MXFP8/W4A16/W8A16 filters, `quant_apply_modules` matches
the layer prefix `layers.<number>` or `blocks.<number>`,
while `quant_ignored_modules` matches full module names.
The W4A8 `w4a8_moe_filter` matches full expert module names,
for example, `model.layers.*.mlp.experts`. Quantization is also executed when only converters are filled in.

## Converters and Computation Entry Points

| converters Configuration | torchao-ascend Configuration Class | File |
|---|---|---|
| `quantize.linear.mx` / `quantize.moe.mx` | `MXFP8LinearConfig` / `MXFP8GMMConfig` | `features/training/mxfp8/config.py` |
| `quantize.linear.w8a16` / `quantize.moe.w8a16` | `MXFP8LinearQATConfig` / `MXFP8GMMQATConfig` (`weight_only=True`) | `features/qat/mxfp8_qat/config.py` |
| `quantize.linear.w4a16` / `quantize.moe.w4a16` | `W4A16LinearConfig` / `W4A16GMMConfig` | `features/qat/w4a16/config.py` |
| `quantize.moe.w4a8` | `W4A8QATConfig` | `features/qat/w4a8/config.py` |

W4A16 currently only supports `block_size=32`, and the "no-gradient forward is not supported" limitation is retained.
W8A16 supports `block_size` values of 32/64/128. The W8A16 MoE conversion requires the out_first fused weight
layout (`gate_up_proj [E, 2N, K]`, `down_proj [E, N, K]`) and only executes prepare.
The dense prepare replaces `nn.Linear` classes with `MXFP8LinearQAT`, and convert solidifies the weights
onto the MXFP8 grid.
W4A8 executes prepare by default; `extra_args.w4a8_step: convert` restores the original forward,
and `extra_args.quantize_weights` controls whether to solidify and freeze the weights. Here, convert refers to
the W4A8 export step and is not the same as converting modules via `quantize_` in other configurations.

`fsdp_turbo_config.py::validate_quantization_config` computes
`_recompute_aware` at configuration initialization and validates the W4A16 block size, layout, and EP combinations.
Low-precision all-gather is used only for the MX computation path, not for pure W4A16/W8A16/W4A8 QAT.
When the number of expert FSDP shards is no greater than 1, the LP-AG weight pairs of MoE cannot be filled via the hook, and the MoE conversion
falls back to JIT quantization at runtime; the LP-AG of ordinary Linear is not affected.

## Call Order with Expert Parallelism

1. After `apply_quantization_plan` calls `quantize_` for the first time, the quantized experts have both
   the full `forward` and the standalone `experts_forward`.
2. After `expert_parallel.py::expert_parallelize_modules` shards the weights, it hands the modules to
   `get_experts_forward_fn(ep_group, ep_plan, dispatcher, module)` in the same file.
3. The `all2all`, `allgather`, `chunkmoe`, and `domino` paths
   wrap the existing `module.experts_forward` without calling `quantize_` again.

The matching torchao-ascend must install
`experts_forward` for the MXFP8, W4A8, W4A16, or W8A16 modules used and accept `activation_fn`, `gate_up_weight`, `down_weight`, and
`prepare_down_fn`. Older library versions with only the full `forward` cannot be used directly with this EP interface.
`get_experts_forward_fn` raises an error at the wiring stage to prevent quantized experts from accidentally executing high-precision computation.

The standalone method is called as follows, and the input tokens must already be grouped by local expert:

```python
local_output = module.experts_forward(local_tokens, tokens_per_local_expert)
```

`tokens_per_local_expert` is the number of tokens per local expert, not the cumulative end position.
The Dispatcher is responsible for sending, invoking the standalone computation method, and merging.
Ordinary BF16 experts still use `experts_computation` in the dispatcher.

EP explicitly passes an `activation_fn` that receives the full fc1 output, preserving the activation rules of the selected dispatcher:
`dispatcher.py::experts_computation` prefers the clipped SwiGLU required by the model,
otherwise W4A16 follows the backbone's SwiGLU; other types take the custom activation branches of `apply_activation`,
the alpha/limit branches, or the plain SwiGLU branch. Domino keeps its own activation rules.
The legacy MXFP8 `custom_ep_forward_eager/fused` retains the original activation, empty-expert fallback, and empty-rank paths,
and the communication callbacks are provided by `expert_parallel.py`. Other custom/callable entries remain the responsibility of the caller.
The fused GMM of MC2 cannot be replaced by these quantized computations, and combining quantized MoE with MC2 still raises an error at the configuration stage.

When EP balance is enabled, `dispatcher.py::experts_computation` passes the post-communication concatenated
`gate_up_weight`, the original `down_weight`, and `prepare_down_fn` to the standalone method in the library.
After activation, the library calls `prepare_down_fn(down_weight)` and then executes the second GMM,
maintaining the backbone's communication order. The empty-token branch also completes the down weight communication and returns zero gradients for both weights.
The LP-AG weight wrapping of MXFP8 cannot currently participate in the ordinary weight concatenation of EP balance.
JIT quantization should be used when validating load balancing; this combination must not be treated as supported.

The W4A8 `enable_lp_all_gather`, `fsdp_world_size`,
`fsdp_low_precision_all_gather_mode`, and `weight_quant_fn` are kept only as compatibility fields.
`FSDPTurbo.apply_ep_modules` hands these values to
`expert_parallel.py::expert_parallelize_modules`, which assigns them together with the communication callbacks to
`W4A8QATConfig`. `quantization/__init__.py` no longer imports `distributed`.
These fields do not mean that W4A8 LP-AG is implemented in this version.

The W4A8 prepare must be completed before EP wrapping. A repeated prepare does not overwrite the installed communication forward.
convert should be executed before EP wrapping or on a standalone exported model; in this version, directly converting on an already-wrapped training model
and then continuing EP training is not supported.

## W4A16 Cache

`apply_quantization_plan` passes
`fsdp_turbo/quantization/cache.py::cached_weight_quant`
to the `weight_fakequant_fn` of the W4A16 config. The call in the library is:

```python
weight_fwd = config.weight_fakequant_fn(
    weight,
    quantizer=weight_rebuild,
    cache_source=source_weight,
    bias=bias,
    block_size=32,
)
```

`weight_rebuild` is saved by `matmul_with_hp_or_lp_weight` and
`gmm_with_hp_or_lp_weight` as the static
`partial(rebuild_weight_fakequant, quantizer=quantizer)`, which directly returns the fake-quantized weight.
Each autograd class shares one callable, so modules and projections do not need to save it separately. Static access ensures
that `id(quantizer)` is stable; the device, storage address, offset, and shape in the cache key distinguish different weights.
Linear and GMM use different callables to prevent the two rebuild rules from sharing results.
Shared weights backed by the same storage must use the same layout and rebuild parameters within the cache validity period.
`source_weight` is the local master weight before layout and dtype conversion, not a newly created temporary Tensor.

`fakequant_rebuild.py::rebuild_weight_fakequant` only performs numerical computation and does not keep an identity cache.
The temporary identity is rebuilt on a cache miss.
After `cache.py::hook_optimizer_step` is installed, the same step reuses the rebuild results,
and the cache is cleared before optimizer.step updates the master weights; the backward pass and recomputation of the step must be completed before the cleanup.
When the hook is not installed, the cache functions recompute directly. Cache results must have independent storage and cannot share storage with the master weights.

The ChunkMoE MXFP8 on-the-fly quantization reuses the forward/backward layouts of the weights and scales within one dual-chunk call, while the backward weights still use contiguous storage. Recomputation re-establishes the cache and cleans it up when exiting the call, without retaining it across microbatches or optimizer.step; activation quantization, routing, and the weight gradients of each chunk remain independent. This reuse does not apply to W4A8 or LP-AG weights.

When the ChunkMoE cache scope is not established, weight preparation uses a temporary dictionary within the call and is not reused across calls.

Within the ChunkMoE cache scope, non-LP-AG MX-series experts uniformly enter the framework GMM wrapper, including empty-token inputs, no-gradient mode, and W4A8. The entry point explicitly passes the gradient mode, and the operator reuses the preparation results only in the ordinary MXFP8 weight branch that requires gradients; a cache hit skips both the dtype conversion and the layout conversion. Empty-token inputs no longer fall back to `_EmptyProjection`; the forward and backward passes go directly through the quantization, activation, and GMM operators, which requires an NPU operator version that supports such inputs. LP-AG and other quantization types retain their original expert computation entry points.

## Verification Scope

NPU operators and multi-card EP/FSDP still need to be verified on the corresponding hardware. CPU/mock tests cannot prove that the training Loss
is strictly consistent. This version integrates W8A16 into the mxfp8_qat implementation of torchao-ascend (the
`weight_only=True` mode of MXFP8 QAT: MXFP8 fake-quantization grid + STE) and does not restore the numerical behavior of the historical FSDPTurbo
standalone W8A16 operator; the historical Loss equivalence still needs to be handled separately.
