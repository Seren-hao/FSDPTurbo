# Activation Recomputation

Activation recomputation (gradient checkpointing) does not save the activations of some modules during the forward pass but recomputes them during the backward pass, trading time for memory.

## Configuration

Enable recomputation in the `memory` section and specify the target modules:

```yaml
memory:
  recompute: true
  recompute_plan:
    - model.language_model.layers.{*}
    - model.visual.blocks.{*}
```

## Parameter Descriptions

| Parameter | Description |
|---|---|
| `recompute` | Master switch for activation recomputation |
| `recompute_plan` | List of modules or structured configuration to which recomputation applies, supporting `model.layers.{*}` hierarchical wildcards; it can be enabled only on some layers to balance memory usage and time cost |
| `distributed.ep_plan.reuse_dispatch_splits` | Master switch for MoE a2a synchronization-point caching, default `false`; see [MoE a2a synchronization point caching](#moe-a2a-synchronization-point-caching) for details |
| `distributed.ep_plan.dispatch_split_cache_cap` | Upper limit of the cache stack depth per module, default `8`; when the number of gradient accumulation steps exceeds this value, it is recommended to increase it to keep the cache fully hit |

The `recompute_plan` in YAML can either continue to use the module matching list or be configured with the following fields.
The Python caller can pass `RecomputePlanConfig` directly and configure operator replay through `MemoryConfig.op_replay_scopes`.

| Field | Default | Description |
|---|---|---|
| `apply_modules` | `[]` | List of module patterns; an entry can also be written as `module.pattern.method_name`, in which case only the specified method on the matched modules is recomputed |
| `flatten_inputs` | `False` | Whether to flatten the whole `(args, kwargs)` into positional arguments before handing it to checkpoint |
| `early_stop` | `True` | Keep PyTorch's current early-stop policy by default; set it to `False` for a complete Block containing CP/EP communication to ensure that replay runs to the end of the function |
| `swap_inputs` | `False` | Swap the checkpoint boundary inputs specified by `apply_modules` to host memory through the shared cache |
| `use_reentrant` | `False` | YAML can explicitly specify a non-reentrant checkpoint; currently only `false` is supported |
| `op_replay_scopes` | `[]` | Operator replay scopes. It can be configured in either `memory` or the YAML `recompute_plan` |

## Swapping Recomputation Boundary Inputs

```yaml
memory:
  recompute: true
  recompute_plan:
    apply_modules: ["model.layers.{*}"]
    swap_inputs: true
    flatten_inputs: true
```

FSDPTurbo installs `ActStash` outside the checkpoint, covering the modules and methods specified by `apply_modules`. By default, only eligible tensors among the top-level positional arguments enter the swap cache. After `flatten_inputs` is enabled, tensors in keyword arguments and containers can also enter the cache. Each ActStash handle is retrieved only once, which is suitable for training flows that perform one backward pass per computation graph.

When `swap_inputs` is enabled, initialization rejects recomputation configurations that match both a parent module and its child modules. Method-level entries must avoid runtime nesting.

## Operator Replay and Swapping

After recomputation is enabled, the forward outputs of specified operators can be cached by module scope. The swap cache moves outputs to host memory according to capacity, and retrieves and reuses them during backward recomputation. Each `op_replay_scopes` entry uses `apply_modules` to specify the module scope and `cache_ops` to specify the operators, for example `aten.mm.default`. `name` identifies the scope, and `save_rng` controls whether to save and restore the random number state of the cached operators; it is enabled by default.

Operator replay and recomputation boundary inputs share the cache configured by `memory.swap_plan`. `capacity_mb` is the device-side capacity (MiB, default 1024); a negative value retains the tensors, zero swaps them out on every write, and a positive value swaps them out asynchronously within the budget. `keep_rate` controls the retention ratio for proactive swapping, default 0. `enable_prefetch` is enabled by default; training whose execution order changes can disable prefetch. When `BaseTrainer` is used, the training loop clears the swap cache of the current step after each optimizer update.

`FSDPTurboConfig` validates `memory.swap_plan` at initialization. `cpu_arena_slab_size_mb` must be a positive number or `null`, and `cpu_arena_pool_policy` can be `all`, `standard`, or `none`.

Each replay scope can use `quantizer` to compress the cached operator outputs; when omitted, they are cached at the original precision. `int8_pertoken` performs per-token quantization on contiguous Ascend FP16/BF16 outputs. `fp8_blockwise` supports Ascend 950PR&950DT products, and `fp8_block_size` can be 64, 128, 192, or 256, default 128. The last dimension of an FP8 input must be divisible by the block size. When the quantizer encounters outputs that do not meet the requirements, it caches them at the original precision.

## Implementation Mechanism

Recomputation is implemented based on `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`:

- **KV Cache handling**: if the formal parameters of the wrapped forward include `past_key_values`, they are set to
  `None` through signature binding at call time (covering both positional and keyword passing); a same-named actual argument passed through `**kwargs` is also set to `None`, avoiding dtype mismatch
  or CheckpointError caused by the KV cache in the recomputation path.
- **context_fn injected by the caller**: the memory package does not build in any low-precision or random-number context. `recompute_modules`
  accepts `context_fn_factory`, which is called once for each wrapped module with that module as the argument during wiring; the returned
  context_fn is called by checkpoint on each execution, and if it returns `None`, no context_fn is passed to checkpoint.
  Multiple contexts can be composed in order with `compose_checkpoint_contexts`.
- **mxfp8 combination**: when MXFP8 enables LP-AG, `on-demand`, and recomputation at the same time,
  `FSDPTurbo.apply_recompute_modules` obtains `recompute_mark_fn` / `recompute_context_fn` from `MXFP8LinearConfig`
  and injects them through the backbone's `context_fn_factory` interface.
  Modules are marked before wrapping and enter the quantization context during backward recomputation; method-level entries still pass `None` to the factory according to the backbone convention,
  without module marking. The replay context registered by the model, the method-level checkpoint, and the input flattening logic remain unchanged.
  The memory package does not depend on quantization.
- **Model-side replay context registration**: if a model keeps cross-layer shared state at process level, it can call `register_replay_context(fn)`
  to register a context that "takes effect only within the backward replay window". The registration factory is called once when the **original forward** is wired;
  the object it returns must be re-enterable (re-entered on every recomputation) and must be nested in order with checkpoint's own context_fn
  (without replacing it, so the MXFP8 phase machine and method-level entries still take effect); `unregister_replay_context(fn)` can unregister it.
  DeepSeek-V4.1's `adapter.py` registers the recomputation isolation of shared_attn in this way: the factory captures
  `SharedAttentionRuntime.snapshot()` during the forward pass, reads and writes on a private copy during replay (`publish` is the only write entry),
  and restores the live state on exit; see the `replay_window` in `runtime.py`.
- **Method-level entries**: `module.pattern.method_name` wraps only the same-named method on the matched modules and passes `None` to the factory.
- **Deduplication and nesting**: when multiple patterns hit the same module or method, it is wrapped only once; when `reject_nested=True`, ancestor/descendant nesting
  between modules is rejected during wiring. Dynamic nesting related to methods only raises a warning and must be excluded by the caller.

## MoE a2a Synchronization Point Caching

Recomputation reruns the MoE forward as a whole, so the expert counting, EP
all-gather, and D2H copy (`tolist` / `.to("cpu")`) in `dispatch_preprocess` are all re-executed,
among which D2H is a host-blocking synchronization point. Recomputation reruns the router and forward with the same inputs and operators,
so the split counts are necessarily the same; therefore, they are cached on the forward side and reused directly on the recomputation side:

- **Recomputation reuse**: the normal forward caches the a2a split sizes on the expert modules
  (a per-module paired stack, with a depth limit of 8 by default controlled by `dispatch_split_cache_cap`,
  as a fallback for forward residues that have not been backpropagated); after the recomputation path hits the cache, it directly skips counting,
  EP all-gather, and D2H synchronization, and the device-side indices are rebuilt from the cached EP-level expert counts.
  All EP ranks symmetrically skip the collective communication, so there is no deadlock risk.
- **Backward wgrad reuse** (`mc2` dispatcher): the `group_list` of the backward weight-gradient GMM directly reuses the per-expert token totals
  computed in the forward pass on the device side (`[E_local]` int64, KB level), eliminating the host sum
  and pageable H2D synchronization; this optimization does not depend on recomputation and takes effect in every backward pass.
- **Recomputation detection**: from the same source as FSDP2 `_fsdp_common.is_bw`,
  it uses `torch._C._current_graph_task_id() != -1` to determine whether the current forward is running inside a backward
  graph task (the forward of a checkpoint recomputation is executed in the unpacking of saved tensors).
- **Switch**: `distributed.ep_plan.reuse_dispatch_splits` is disabled by default; when set to `true`, both recomputation and backward use the cache optimization,
  and when disabled they fall back to the original path with unchanged semantics.
  `expert_parallelize_modules()` initializes the caching policy according to the passed `ep_plan`; an external training framework only needs to pass the configuration through,
  and the default limit of 8 is used when `dispatch_split_cache_cap` is not provided. An explicitly passed `dispatch_split_policy` takes precedence over the configuration.

## Notes

`chunkmoe` also supports `reuse_dispatch_splits`: when the whole FFN layer is recomputed, it caches the host splits of all chunks and the device-side expert counts; replay only redoes routing permutation, A2A, and expert computation. The cache is separate from other dispatchers and is checked against the expert count and the shape of each chunk. The normal forward always recounts and does not reuse real routing results across training steps.

The cache follows the bounded LIFO policy of each expert module: all EP ranks must have a consistent checkpoint call order, and unfinished forwards are replayed in reverse order; the current gradient-accumulation flow that performs backward immediately after the micro-batch forward satisfies this condition. Do not backpropagate multiple unfinished computation graphs of the same expert module in arbitrary order. When the cache is missing or the shape does not match, it returns to the original counting path, and all ranks must keep the same cache lifecycle. When only `chunk_moe_recompute` is enabled, the metadata is already outside the internal checkpoint; there is no need to wrap another checkpoint around the complete FFN.

- **Combination with context parallelism (CP)**: activation recomputation and Ulysses CP can be enabled at the same time; recomputation applies to the local rank's sequence segment after CP sharding, and the two do not conflict.
- **Combination with CPU Offload**: recomputation reduces activation memory, while CPU Offload reduces parameter/gradient memory; combining the two can further compress the memory peak, but increases computation and data transfer overhead.
- **Granularity selection**: it is recommended to use Transformer layers (`model.layers.{*}`) as the recomputation unit; enabling it layer by layer strikes a balance between memory and time cost. Enabling all of them saves the most memory but adds the most time.
- **Cross-layer shared state**: if a model shares cross-layer state at process level (such as the shared_attn slot of DeepSeek-V4.1), the replay context must be registered before recomputation is enabled, and the required state must be **captured during forward wiring**: merely pausing writes during replay is not enough—after the forward ends, the slot has been overwritten by the last batch of sources, and the recomputation of earlier groups still reads the wrong version; writes during replay should also be isolated and the live state restored on exit.
