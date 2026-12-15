# Optimizer State Swapping

Optimizer state swapping offloads the optimizer states to CPU memory and transfers them back in batches according to the available memory at update time, reducing NPU memory usage.

## How It Works

The states of optimizers such as AdamW (first-order momentum `exp_avg`, second-order momentum `exp_avg_sq`) usually occupy as much memory as the parameters, or even more. Optimizer state swapping is implemented through the `AdamWSwap` optimizer:

1. At initialization, the optimizer states are copied from the device to the offload backend: pinned CPU memory by default, or a remote DRAM memory pool (except for semi-resident parameters; see [semi-resident states](#semi-resident-states)).
2. When `step()` is executed, the states are transferred back to the device in ascending chunks according to the currently available memory, and within a chunk they are bucketed by parameter group and dtype to call the fused adamw update, after which they are swapped back to the offload backend **asynchronously** on a dedicated swap stream.
3. By transferring back in batches, the peak memory is reduced from "all states" to "a single batch of states"; and by batching copies, the host dispatch overhead is flattened for the fragmented parameters after FSDP sharding.

## Configuration

Set the optimizer type to `AdamWSwap` in the `optimizer` section of `config.yaml`:

```yaml
optimizer:
  optimizer_type: "AdamWSwap"
  backend: "bigmemory"                         # Optional: local (default) / bigmemory (remote DRAM pool)
  lr: 3.0e-4
  weight_decay: 0.1
  adam_beta1: 0.9
  adam_beta2: 0.95
  adam_epsilon: 1.0e-8
  mem_fraction_static: 0.9                   
  state_keys: ["exp_avg", "exp_avg_sq"]      
  param_prefetch: false                       
  prefetch_states_at_backward: null           
  clip_grad_keep_on_device: false              
  resident_states_ratio: null                  
  swap_prefetch_budget_ratio: null             
  swap_prefetch_batches: null                  
```

| Parameter | Description |
|---|---|
| `optimizer_type` | Setting it to `AdamWSwap` enables optimizer state swapping |
| `backend` | Optional; the optimizer state offload backend: `local` (default, pinned CPU memory) or `bigmemory` (remote DRAM pool, which also requires configuring the top-level `dram_pool` and `region.optimizer`) |
| `mem_fraction_static` | Fraction of free memory allowed for batched transfer-back; a float in the range 0~1 (above 1 leaves no headroom, too small causes frequent transfer-back); default `0.9` |
| `state_keys` | Optional; list of optimizer state keys involved in swapping; when omitted, the internal AdamWSwap defaults are used (for AdamW, `exp_avg` and `exp_avg_sq`) |
| `param_prefetch` | Optional; configuration for preloading the parameters involved in swapping; when omitted, the internal AdamWSwap default is used (no preloading) |
| `prefetch_states_at_backward` | Optional; module name pattern (backward pre-hook) that triggers early transfer-back of the states; defaults to `null` (transfer-back only inside `step()`) |
| `swap_chunk_numel` | Chunk budget upper bound (numel); the actual value is `min(swap_chunk_numel, swap_numel // 2)` (ping-pong double buffering); fragmented parameters are grouped into multi-parameter chunks and their state copies are merged for dispatch, while large parameters occupy a chunk alone; defaults to `null` (4M numel) |
| `resident_states_ratio` | Optional; semi-resident ratio: takes in the smallest parameters in ascending numel order, whose states stay on the device, have no host copy, and take no part in swapping or prefetching, reducing host calls in the fragmented-parameter scenario; defaults to `null` (disabled) |
| `swap_prefetch_budget_ratio` | Optional; ratio of the backward prefetch budget to the free memory at the trigger point, leaving the rest for the gradient/intermediate-tensor allocation of subsequent backward; the trigger point is usually near the vision tower, where free memory is already significantly below the peak; defaults to `null` (0.7) |
| `swap_prefetch_batches` | Optional; number of sub-batches the backward prefetch is split into, each recording an event, and `step()` only waits for the sub-batch event consumed by the current chunk; defaults to `null` (8) |
| `clip_grad_keep_on_device` | Optional; when both cpu_offload and AdamWSwap are enabled, keeps the gradients on the device side after clip_grad updates them; when omitted, the internal AdamWSwap default is used (gradients on the host side) |

The default transfer-back inside `step()` used to be **serial** with computation: H2D completion → fused adamw → D2H, pipelined per param. Since the optimizer state bytes are about 2~3 times those of the parameters, this movement is considerable on large models. Now the H2D can be advanced through backward prefetching (see [states prefetch during backward](#states-prefetch-during-backward)), and the D2H is executed **asynchronously** on a dedicated `swap_to_host_stream` (see [asynchronous D2H](#asynchronous-d2h-record_stream-mode)), so neither blocks step serially any more.

## States Prefetch During Backward

`prefetch_states_at_backward` advances the whole states H2D to **the backward moment of a certain layer during the backward pass**, executed asynchronously on a dedicated swap stream, fully hiding the transfer behind the remaining backward computation:

```yaml
optimizer:
  optimizer_type: "AdamWSwap"
  prefetch_states_at_backward: "vision_tower.encoder.blocks.{26-26}"   # First vision tower backward block (the last forward layer)
```

The rationale is the memory curve of multimodal models: **the peak is in the language tower backward** (gradients, activations, and the fp32 loss chunk superimposed), while the backward runs in the order language tower → vision tower—when the language tower backward ends, the memory **drops off a cliff** (language-layer activations/intermediate tensors are released, and grads are retained until optimizer.step()). The trigger layer must be **a backward module after the language tower** (the first vision tower backward block is recommended, i.e. its last forward block): at this point the peak segment is over, the budget is ample because it is computed from the free memory after the drop, and the prefetched states reside only within the vision tower backward window that is unrelated to the peak.

Layer selection principle (pattern syntax: `*`/`?` are wildcards, `{N-M}` validates a layer number range, `{*}` matches any layer number; `{26-26}` is the first vision tower backward block, and the layer count should be adjusted to the actual model):

- **Recommended**: the first vision tower backward block (its last forward block), or other modules located after the language tower in backward order—the trigger point has passed the peak segment and the grads allocation segment of the language tower backward, the budget is computed from the free memory after the drop, and the remaining vision tower backward covers the H2D.
- **Too early** (any layer of the language tower, including its first backward layer, i.e. the last layer): prefetch triggers in the peak segment, the budget is computed from the free memory near the peak and is thus too small, and the states must reside within the peak window of the remaining language tower backward and compete with subsequent grads allocation; most of what does not fit still goes through the in-step serial path.
- **Too late** (the end of the vision tower backward, or the tail of a single-tower model with no vision tower): the overlap window is not enough to cover the whole H2D, and the transfer tail still blocks step.
- Empirical starting point: the first vision tower backward block.

> [!NOTE]
>
> - Prefetching filters by `requires_grad` (frozen parameters do not take part in the D2H of step anyway); the budget takes the `swap_prefetch_budget_ratio` fraction of the free memory at the trigger point (default 0.7, since subsequent backward still needs to allocate memory for gradients/intermediate tensors, and full prefetching would push it to OOM); whatever does not fit falls back to the existing in-`step()` pipeline, with no correctness risk.
> - **Drain gate**: on trigger, an event is first recorded on the compute stream, and the swap stream sends the first H2D only after waiting for that event—when the host runs ahead of the device, without the gate the first H2D would compete for bandwidth with backward kernels not yet finished before the trigger point.
> - **Sub-batch events**: prefetching is admitted in ascending numel order (the same ordering as the in-step chunking); the fitting prefix is split evenly into at most `swap_prefetch_batches` sub-batches, and each sub-batch records an event once its copy completes; before updating a chunk, `step()` waits only for the deepest sub-batch event covering that chunk's parameters (an event is a fence and implicitly covers earlier sub-batches)—so the first, smallest chunk to update does not need to wait for the prefetch tail.
> - If the in-`step()` transfer-back budget cannot even hold the first chunk's states, or some param's states are never loaded, an explicit OOM assertion is raised (prompting an increase of `mem_fraction_static`) rather than silently skipping—silent skipping would make fused adamw read and write an empty storage, causing numerical pollution or illegal memory access.
> - **Gradient accumulation (G>1)**: the trainer automatically defers prefetching to the backward trigger of the **last micro-batch** of the accumulation group, so the states' residency window no longer spans the forward/backward of the remaining micro-batches; the trigger layer pattern selects the layer from the backward of the last micro-batch (the layer selection principle is unchanged).
> - It fires only once per step (fire-once) and is reset at the start of `step()`; if the pattern matches nothing in the model, a warning is logged and it falls back to in-step transfer-back.

## Asynchronous D2H (record_stream Mode)

The D2H of the updated states adopts the mature pattern of MindSpeed `swap_optimizer`, executing on a dedicated `swap_to_host_stream` with zero CPU-side blocking, overlapping with the fused adamw of subsequent params on the default stream (the step's serial tail shrinks from Σadamw + ΣD2H to ≈max(Σadamw, ΣD2H)):

1. After the fused adamw completes on the default stream, an update event is recorded.
2. The host stream `wait_event`s that event (read-after-write, ensuring the copied-back value is the updated one), then copies back to the pinned host buffer with `non_blocking`.
3. `record_stream(swap_to_host_stream)` + `storage().resize_(0)`: the memory placeholder is released immediately, but the allocator guarantees that the released block will not be reused by any stream (including the H2D reallocation of a refill) before the host-stream copy completes—this is the key to cross-stream safety without CPU synchronization.
4. Cross-step safety is guaranteed by **events**: at the end of `step()`, the completion event of all D2H of this step is recorded (`swap_to_host_stream.record_event()`); the H2D of the next step (`step()` start and the backward prefetch entry) `wait_event`s for it on the swap stream, ensuring that the H2D reading the same pinned host buffer is later than the D2H write of the previous step, with no CPU hard synchronization needed.

The D2H of the parameter bodies (in the `cpu_offload` scenario) stays blocking on the default stream: the `_local_tensor` managed by FSDP2 is pageable host memory, so `non_blocking` actually still synchronizes; only the pinned buffer of the states (the bulk of the bytes, about 2~3 times the param) can truly be asynchronous.

## Remote Offload Backend (bigmemory)

With `optimizer.backend: "bigmemory"`, the states no longer land in pinned host memory but are D2G'd directly to persistent blocks of the remote DRAM pool and transferred back via G2D, **with zero host relay**:

- At construction time, one remote block is allocated per `param × state key`; the initial zero states are aggregated per param into a single batched D2G write, and in the asynchronous case the source tensor is released after draining.
- The H2D inside `step()` is aggregated into a single batched G2D per chunk/backward-prefetch sub-batch; the D2H is aggregated into a single batched D2G per chunk. Ascending chunking, ping-pong double buffering, and sub-batch events are shared entirely with the local path; only the transfer target changes from pinned host memory to remote blocks.
- The source states of an asynchronous D2H retain at most one chunk (the previous chunk is drained before the next chunk submits its D2H); at the end of `step()`, the last chunk is released with `record_stream + resize_(0)`, and the endpoint (HBM MR) is released uniformly at the boundary afterwards.
- The H2D endpoint is released after the load stream drains; activations and the optimizer use separate stores and direction tables, so endpoints are not mistakenly released across services.
- Semi-resident parameters and 0-numel shards do not allocate remote blocks; the mutual-exclusion constraint between `cpu_offload` and semi-residency is unchanged.
- Remote blocks are reused persistently across iterations. `dram_pool.region.optimizer.size` should be planned as "the total bytes of the states involved in swapping" (the world total; the per-rank actual value is that divided by `LOCAL_WORLD_SIZE` and then aligned down to 2 MB); exhausting the window raises an explicit error and never silently overwrites.
- For connection parameters, the asynchronous transfer mode, and configuration validation, see [remote memory pool (Memfabric) offload](./memfabric_remote_pool.md).

> [!NOTE]
> `backend` only takes effect for swapping optimizers (`AdamWSwap`); a plain `AdamW` produces no state offload. If `dram_pool` is also enabled, at least one real bigmemory consumer (`AdamWSwap` or activation bigmemory) is required, otherwise the configuration validation rejects it outright.

## In-step Scheduling (Ascending Chunking and Batched Copies)

The membership set of the schedule is fixed at construction time, and the chunk budget is rebuilt inside `step()` according to the free memory of each step:

1. All swapping parameters are sorted by **ascending** `param numel` and then chunked by budget: the first chunk is the smallest, so the only inevitably exposed first-chunk H2D size is the smallest; the computation and transfer of later chunks ramp up together, and large parameters no longer move forward to crowd out the compute window.
2. The accumulation within a chunk does not exceed the budget; the actual chunk budget is `min(swap_chunk_numel, swap_numel // 2)`—under ping-pong, two adjacent chunks' states reside on the device at the same time, so the budget must hold twice that. Fragmented parameters are grouped into multi-parameter chunks, while a large parameter whose numel exceeds the budget occupies a chunk alone.
3. Each chunk performs "wait for this chunk's H2D → launch the next chunk's H2D → this chunk's adamw → asynchronous D2H": the transfer of the next chunk's H2D is hidden by this chunk's adamw computation (ping-pong double buffering), and the D2H has no consumer waiting, so it naturally runs concurrently with the computation of this/next chunk; the H2D completion event is recorded only when a copy is actually enqueued—if an empty chunk (fully covered by backward prefetch or skipped) still recorded an event, the fence would block the whole prefetch tail and invalidate the sub-batch waiting; parameters covered by backward prefetch are instead ordered by sub-batch events (see [states prefetch during backward](#states-prefetch-during-backward)), and `step()` waits only for the deepest sub-batch consumed by the current chunk.
4. For fragmented-parameter chunks, the state copies are merged by dtype group into a single `torch._foreach_copy_` (one each for H2D and D2H); large-parameter chunks naturally have only a few copies and use the ordinary `copy_`.

Step 4 targets the host-bound situation after FSDP sharding: sharding keeps the number of params unchanged while the numel shrinks, so the per-param `resize_`/`copy_`/`record_stream` calls become the main CPU overhead, and merging copies directly reduces the number of dispatches. Correspondingly, fragmented parameters no longer need the compute window of large parameters to hide them, so the schedule returns to a single ascending order and no longer does the midpoint two-stage split.

### Chunk Granularity

`swap_chunk_numel` (default 4194304 = 4M numel) is the chunk budget upper bound; the actual value is `min(swap_chunk_numel, swap_numel // 2)`: turning it down gives more chunks and an earlier launch of the next chunk's H2D but a rebound in host dispatches; turning it up gives longer in-chunk computation and fewer dispatches but a synchronous rise in the memory occupied by the ping-pong double buffering.

### Semi-resident States

`resident_states_ratio` (disabled by default) takes in the smallest parameters in ascending `numel` order at construction time; their optimizer states always stay on the device: no host copy is created, the device storage is not released, and they take no part in any H2D/D2H movement or backward prefetch. Inside step they go through the **same chunked pipeline** as the swapping parameters but are placed after them (swapping parameters in ascending numel first, resident parameters in ascending numel after, then chunked together)—because the states are always resident they are naturally skipped by H2D admission and take no swap budget, and their update is merged into the bucketed kernel of the last chunk without a separate scheduling path. The rationale for putting them at the end is: resident parameters have no H2D that can be hidden by computation, so mixing them into the ascending front segment would only crowd out the chunk budget and compute window of the swapping chunks; placed at the tail, the last chunk is usually finished off by pure resident parameters, with no H2D and no D2H. This suits scenarios where, after FSDP sharding, there are many fragmented parameters and per-param host calls (`copy_`/`resize_`/`record_stream`) become the bottleneck—the host overhead of fragmented parameters drops directly with the residency ratio, while large parameters still go through the ascending chunking pipeline.

> [!NOTE]
>
> **Mutually exclusive with `fsdp_plan.cpu_offload`** (rejected outright by configuration validation)—under cpu_offload the parameter bodies are on the host, and the prerequisite of residency (states always on the device, params fetched on demand) does not hold.

The cost is that this part of the states permanently occupies memory (counted into the used memory measured for the step budget, automatically lowering the swap budget), so the prerequisite is that the memory peak is not on the optimizer state side. It is recommended to start from 0.1~0.3 and adjust based on profiling of the host proportion of the fragmented-parameter chunks.

`AdamWSwap` is registered with the optimizer factory (OptimizerFactory), and the other optimizer arguments (lr, betas, weight_decay, etc.) are the same as those of standard AdamW. Reference example: `examples/deepseekv4/config.yaml`.

## Differences from FSDP2 CPU Offload

| Feature | Optimizer State Swapping | FSDP2 `cpu_offload` |
|---|---|---|
| Offload target | Optimizer states only | Parameters + gradients + optimizer states |
| Offload granularity | Transfer back in batches per batch | Offload/transfer back as a whole |
| Communication overhead | Lower (states only) | Higher (parameters + gradients) |
| Applicable scenarios | Optimizer states dominate memory usage | Overall memory is tight |

The two can be combined, but note the data movement overhead after combining.

## Applicable Scenarios

- Optimizer states account for a high proportion of memory usage (large models + AdamW)
- Parameters are already sharded via FSDP2, but optimizer states still occupy a large amount of memory
- A single node's local DRAM is insufficient and the optimizer states need to be offloaded to a separate remote DRAM pool (`optimizer.backend: "bigmemory"`)
