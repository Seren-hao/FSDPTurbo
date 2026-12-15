# Distributed Muon Optimizer

Muon applies Newton–Schulz (NS) orthogonalization to the momentum of two-dimensional matrices, then uses the resulting direction to update parameters. FSDP, however, distributes the matrix and momentum across ranks: the momentum can be updated in place, while the full logical matrix needed by NS must be temporarily reassembled. Following the path of one update, this document explains who computes the matrix, how data travels back and forth, and what MuonSwap and HSDP each save.

## From Parameters to Compute Units

A dense matrix usually takes the entire two-dimensional weight as its compute unit; a single Attention weight may also be split into multiple heads that each run NS separately; fused Expert weights are handled as the two-dimensional matrix of each individual Expert. One-dimensional parameters and weights designated to stay in AdamW do not go through NS.

**Example**: For a weight with 4 heads, if each head is 2×4, its NS input is four 2×4 matrices rather than a single 8×4 matrix stitched together. Whether communication is needed also depends on whether **each compute unit** is complete, not merely on whether the whole parameter is sharded.

With expert parallelism (EP), expert and non-expert parameters are handled by the expert and non-expert optimizers respectively; they use different shard groups and communication groups, and in one step the expert work completes first, followed by the non-expert work. The examples below assume EP=2; without EP, the same flow applies along the shard group of the corresponding parameters.

## Reassembling by Compute Unit Instead of Copying the Whole Matrix

### Row-Sharded Dense Matrices

Each rank first uses its local gradients to update its own slice of the momentum, producing an effective gradient. After a compute rank (owner) is chosen for the whole matrix, each rank sends only its corresponding rows to it; the owner assembles the full matrix and runs NS, then sends the update direction back along the original row ranges. Parameters are still updated locally by each rank, and the full momentum never needs to be gathered on the owner. Row bands of multiple matrices destined for the same peer are packed and sent together; compute tasks are distributed within the group by estimated NS workload.

**Example**: A 6×4 matrix `W` is stored by 3 FSDP ranks, 2 rows each; assume rank 1 is chosen to compute. Ranks 0 and 2 send their 2×4 effective gradients, and rank 1 adds its local 2 rows to obtain the 6×4 NS input; the output is then split into three 2×4 row bands, and each rank updates only its own 2 rows.

```mermaid
flowchart LR
  subgraph S[Original FSDP layout]
    R0[rank 0 · rows 0–1]
    R1[rank 1 · rows 2–3]
    R2[rank 2 · rows 4–5]
  end
  R0 -->|effective gradient row band| O[rank 1 · assemble into 6×4]
  R1 --> O
  R2 -->|effective gradient row band| O
  O --> N[NS · full matrix]
  N -->|update row band 0–1| U0[rank 0 · update local params]
  N -->|update row band 2–3| U1[rank 1 · update local params]
  N -->|update row band 4–5| U2[rank 2 · update local params]
```

The two sets of arrows in the figure are the data directions of gather and scatter; the actual communication may use P2P or AllToAll. They only exchange layouts and do not make all ranks execute the same NS.

### Heads: Local When Boundaries Align

When an Attention parameter is sharded by head, the key is whether a shard boundary cuts through a head. Complete heads stay on the current rank, and same-shape heads can be batched together for NS; a head that is cut sends its fragments to the chosen owner, is recomputed after reassembly, and is returned as the original fragments. "Local" here means one complete head, not that the entire Attention parameter is local.

**Example**: Four 2×4 heads are distributed across two ranks. If rank 0 has heads 0 and 1 and rank 1 has heads 2 and 3, each side can compute in a batch directly; if the two rows of every head fall on ranks 0 and 1 respectively, each head must be assembled individually, and half a head cannot be treated as a matrix for NS.

```mermaid
flowchart LR
  A[boundaries aligned · each rank has complete heads] --> B[local same-shape heads form a batch] --> C[run NS head by head]
  D[boundary cuts through heads · each rank holds fragments] --> E[send by head to the compute rank] --> F[assemble → NS → return fragments]
```

### Experts: EP Determines Ownership, Row Sharding Determines Communication

EP assigns Experts first, and the expert optimizer works only within the Experts it owns locally, never pulling the other half across EP. If eFSDP further shards the rows of each Expert, the compute unit is still incomplete: same-shape matrices form a queue and are dispatched to ranks in turn within the eFSDP group, performing row-band gather, NS, and scatter. As with the non-expert Row wave, the bytes a rank assembles in one round do not exceed `muon_p2p_wave_bytes` (a single matrix exceeding the budget forms a round of its own); each peer is packed and exchanged only once per round, and the owner stitches all matrices of the round into one batch for NS. Different shapes (such as `gate_up` and `down`) queue separately. If a single Expert already lies complete locally, it is computed locally.

**Example**: With EP=2, an EP group is locally responsible for 5 same-shape Expert matrices, and the eFSDP group has 2 ranks. Rounds 1 and 2 each assign one matrix to each of the two ranks; in round 3 only one rank computes while the other is idle; each matrix is assembled only from the eFSDP row fragments of that EP group.

```mermaid
flowchart LR
  E[this EP group · 5 same-shape matrices] --> Q[queue by shape]
  Q --> A[round 1 · rank 0: E0 / rank 1: E1]
  Q --> B[round 2 · rank 0: E2 / rank 1: E3]
  Q --> C[round 3 · rank 0: E4 / rank 1: idle]
  A --> P[each matrix: row-band gather → NS → scatter]
  B --> P
  C --> P
```

## MuonSwap: Only In-Use State Occupies Device Memory

When Swap is not enabled, momentum shards stay resident on the device; MuonSwap instead keeps the long-term copies in pinned CPU memory and moves them to the device by wave (a group of compute units processed together). Swap handles state residency and asynchronous transfer, while Muon's momentum formula, compute units, and NS routing remain unchanged. AdamW parameter groups have their own states and execution path and are not mixed into the same buffer as Muon momentum.

**Example**: Assume row-sharded matrices P and Q are first used in the same wave, and their two local momentum segments are planned into the same flat state group. Only one contiguous buffer is allocated on the CPU: P's momentum occupies the first segment and Q's momentum the second; the two segments are different state values and are never mixed in computation.

1. **Advance load-in**: Before the wave arrives, a single H2D transfers the entire group of momentum (including P and Q) to the device. At this point it is only a copy; the momentum has not been updated and no effective gradient has been produced.
2. **Prepare the wave**: Use the local gradients of P and Q in this step to update their two momentum segments separately, and write their effective gradients to independent working buffers. If it is not yet Q's turn for NS, its effective gradient stays on the device for later use in this step; no second momentum H2D is needed for Q.
3. **Compute and write back in parallel**: Once the momentum is updated, the whole group of state can be asynchronously D2H'd; the effective gradients of P and Q are then sent by row band to their compute ranks for NS, and the parameters are updated after the update directions return to the original ranks. NS no longer reads the momentum, so D2H does not need to wait for NS to finish. The device-side momentum buffer can be released only after the copy completes; the effective gradients of this step are kept until their last use.

By the **next training step**, the gradients have changed, so a new H2D from the long-term momentum copies on the CPU is still required and new effective gradients must be generated; the results of the previous step cannot be reused. The same wave may also contain multiple flat state groups, in which case each group is transferred separately; it is not guaranteed that all momentum in a wave shares one buffer.

```mermaid
flowchart LR
  C[pinned CPU · P and Q each occupy a segment] -->|prefetch the whole group via H2D| D[device · flat momentum state]
  D --> M[update the momentum of P and Q separately]
  M -->|produce the respective effective gradients| G[independent working buffers]
  G --> N[row-band reassembly / NS / parameter update]
  M -->|asynchronous D2H of the whole group| C
```

In the figure, D2H branches off at the momentum update: it does not need to wait for NS and the parameter update to finish. Transfers and computation use different streams, and they wait on the corresponding events only when the state is actually read or the buffer needs to be reused.

## Wave Pipeline: Overlap Adjacent Communication with Current Compute

A communication wave goes through "prepare effective gradient → gather → NS → scatter → local update". The pipeline does not let the same matrix skip dependencies; instead, it staggers the phases of **different waves**: once this wave's gather is ready, it launches the next wave's gather first and then computes this wave's NS; while this wave computes NS, the previous wave's scatter can return. At most one gather is in flight at any time.

**Example**: Communication waves C0, C1, and C2 execute back to back. Once C0's gather completes, launch C1's gather and compute C0's NS; while processing C1, the return of C0's scatter can be awaited at the same time; finally, C2's original shard can be written back only after C2's scatter completes. MuonSwap can also H2D one wave ahead and D2H as early as possible once the momentum produces effective gradients.

Whether the pipeline can overlap communication also depends on whether host dispatch keeps up with the device. As the number of cards grows, the NS volume per card drops by 1/W, yet each rank still holds a segment of rows for every head and every Expert in the wave. If copies are sliced segment by segment, host overhead scales roughly with the total number of heads/Experts and does not drop with the card count. Head and Expert waves therefore hold only matrices of the same column width, and planning generates device-side row indices for each wave: assemble locally once, pack and send with `index_select`, assemble the batch and unpack with `index_copy_`, and write back one item per contiguous region of each parameter touched in this wave. Host overhead per step depends only on the number of parameters in the wave and the number of peers. A Row wave has only one matrix per parameter and still sends and receives by segment (the momentum workspace can be aliased directly for sending).

When the same head bucket mixes local computation with cross-rank exchange, parameters whose heads are all individually complete are scheduled into separate waves under the local budget. As long as a single head spans ranks, the whole parameter stays in the exchange queue to keep the in-wave index regions contiguous. Taking the FSDP8 layout of Qwen3-30B-A3B as an example, Q can form an independent local wave while K/V still need exchange; if Q forms only one local block and HSDP deduplication is not enabled, the existing scheduler executes it after the first gather is issued, without splitting Q further to cover the tail scatter.

**Figure 1: Pipeline scheduling of MuonSwap non-expert parameters**

![State transfer, communication, and compute pipeline of MuonSwap non-expert parameters](../figures/muon/muon_pipeline.png)

In Figure 1, each column is a logical execution window, and the horizontal axis is not drawn to the actual time scale. During warm-up, C0's gather can overlap with the NS of local L0; while computing C0, it launches C1's gather first and then covers communication with NS C0; while computing C1, the communication stream handles C0's scatter first and then C2's gather, and the compute stream updates C0's original shard after confirming that C0's scatter is complete. Finally, local L1 covers the wait for C2's scatter. The blue H2D only moves momentum ahead of time; the momentum is updated and effective gradients are generated only when the corresponding wave is prepared. D2H can be submitted after the momentum update and does not need to wait for NS to finish.

The sequence diagram below further marks the events that must be awaited; it shows only the communication waves and omits the local L0 and L1 from the figure above.

```mermaid
sequenceDiagram
  participant S as State transfer
  participant K as Compute
  participant P as Communication
  S->>K: H2D(C0)
  K->>P: effective gradients C0, launch gather(C0)
  S->>K: prefetch H2D(C1)
  K->>K: prepare C1 effective gradients
  P-->>K: gather(C0) done
  K->>P: launch gather(C1)
  K->>K: NS(C0)
  S->>S: D2H(C0) can run in parallel
  K->>P: launch scatter(C0)
  P-->>K: gather(C1) done
  K->>K: prepare C2 effective gradients
  K->>P: launch gather(C2)
  K->>K: NS(C1)
  P-->>K: scatter(C0) done, update original shard
```

The non-expert optimizer can also place local waves that need no reassembly into the wait window of the first gather and the wait window of the last scatter; the expert optimizer's shape rounds have no such leading or trailing local waves, so the first-round gather and the final-round scatter still have to wait. The two sub-optimizers each run their own pipeline, with no overlap across optimizers.

## NS: Choosing the Compute Path on the Full Logical Matrix

NS runs on the reassembled matrix (or a complete local matrix) and computes in bf16; a tall matrix is first transposed so that "rows do not exceed columns" and is transposed back afterwards. If the aspect ratio does not exceed 1.5, it iterates directly on the rectangle; when wider, it iterates on the short-side Gram matrix instead.

One round of the rectangular path can be written as:

$$
G=XX^{\mathsf T},\qquad B=bG+cG^2,\qquad X_{t+1}=aX+BX.
$$

**Example**: When `X` is 8×8, `G` is also 8×8, and `X` is updated round by round directly; when `X` is 4×16, a 4×4 Gram matrix `R = XXᵀ` is constructed first, the polynomial is tracked on the short side and the transformation `Q` accumulated, and `QX` finally yields the 4×16 output. The Gram path recomputes `R` from the current `X` every two steps to prevent low-precision error from accumulating. The aspect-ratio threshold is chosen by the implementation, and Gram never mixes different matrices in one computation.

```mermaid
flowchart LR
  X[full logical matrix X] --> T[transpose if needed · short side on rows]
  T -->|8×8 · aspect ratio no more than 1.5| R[rectangular NS · update X each round]
  T -->|4×16 · aspect ratio greater than 1.5| G[Gram NS · iterate on 4×4]
  G --> Q[accumulate Q · compute QX at the end]
  R --> O[restore the original shape]
  Q --> O
```

Multiplications linearly combined with an existing matrix prefer the fused multiply-add operator. The operator lives in `fsdp_turbo/ops/fused_matmul/`, and its external interface is `fused_matmul`: the `ascendc` implementation calls `cann_ops_nn` on <term>Ascend 950PR&950DT products</term>, and when other devices or unavailable operators are encountered, the registry falls back to the `eager` implementation of ordinary matrix multiplication and addition; `ops.fused_matmul` can also pin the implementation backend. It optimizes the same NS data flow without changing which matrices each rank is responsible for.

## HSDP: Each Parameter Is Updated by Only One Replica

HSDP shards parameters along the shard dimension and replicates identical shards along the replica dimension. If every replica ran the optimizer, the momentum, reassembly, and NS of the same parameter would be duplicated. Here one owner replica is chosen per parameter: only it stores the momentum of that parameter and completes the update; after the last wave of computation and writeback for this parameter finishes, it broadcasts the **updated local parameter shard** to the corresponding shard of the other replicas. The broadcast is neither the full matrix nor the momentum.

**Example**: 4 ranks form 2 shards × 2 replicas. Parameter `W` has rows 0–1 identical on ranks 0 and 2 and rows 2–3 identical on ranks 1 and 3. If the owner of `W` is replica 0, ranks 0 and 1 jointly complete the NS of `W` and each updates its local rows; then rank 0 → 2 and rank 1 → 3 each broadcast their new rows. On the next step, `W` is identical across both sets of replicas. Another parameter can choose replica 1 as its owner to spread the work.

```mermaid
flowchart LR
  subgraph O[owner replica 0 · compute W]
    A[rank 0 · rows 0–1] --> N[reassemble → NS → split back]
    B[rank 1 · rows 2–3] --> N
    N --> A1[rank 0 · update rows 0–1]
    N --> B1[rank 1 · update rows 2–3]
  end
  subgraph R[replica 1 · no duplicate computation of W]
    C[rank 2 · receive rows 0–1]
    D[rank 3 · receive rows 2–3]
  end
  A1 -->|broadcast parameter shard| C
  B1 -->|broadcast parameter shard| D
```

Expert and non-expert each choose owners along their own replica dimension; the former assigns by Expert parameter, and the latter by the compute tasks of its row-sharded or head parameters. Whichever replica computes, the broadcast of the corresponding shard must complete before the parameter is used in the next round.

## Implementation Structure and Integrating New Parameter Types

The flow above is carried by three parts. Parameter description: each parameter is statically described by a `ParamSpec` (name, owning PyTorch parameter group, layout, HSDP replica owner), and `MuonParamGroup` and its subclasses split parameters into `ParamUnit`s (the input matrix of one NS) and provide the NS computation and writeback for their type. Planning and execution: `MuonPlanner` decides which rank computes each `ParamUnit` and which wave it goes into, producing a `MuonPlan`; `MuonExecution` handles momentum preparation, whole-wave send/receive, compute submission, writeback, and HSDP broadcast. Momentum residency: the resident or Swap state manager flattens momentum by planned lifetime. `Muon.step()` only fetches the plan and hands it to `MuonExecution`; the `CommManager` (P2P/AllToAll send/receive and HSDP broadcast) and the momentum state manager within one optimizer instance are shared by all parameter types.

```mermaid
flowchart LR
  S[Muon.step] --> P[MuonPlanner.get_plan]
  P -->|describe → ParamUnit| G[MuonParamGroup subclasses]
  P --> L[MuonPlan · ordered waves and broadcast slots]
  L --> E[MuonExecution.execute]
  E -->|compute · apply| G
  E -->|gather · scatter| X[ExchangeWave]
  X --> C[CommManager]
  E --> W[momentum state manager]
  E -->|advance broadcast by slot order| C
```

Each module under `fsdp_turbo/optimizer/muon/` is responsible for exactly one thing:

| Module | Responsibility |
| --- | --- |
| `muon.py` | Optimizer entry: selects by default which parameters use Muon, splits PyTorch parameter groups by parameter type, assembles the modules below, and handles state residency and checkpoint |
| `param_group/` | Parameter description and parameter types: `base.py` defines `ParamSpec`, `ParamUnit`, `NSOptions`, and the `MuonParamGroup` base class; `dense.py`, `head.py`, and `expert.py` are the built-in types; `registry.py` handles registration and matching |
| `plan/` | Planning and execution: `planner.py` performs in-group compute owner assignment (LPT), wave splitting, ordering, and byte budgeting, and defines `MuonPlan`; `hsdp.py` determines HSDP replica groups and replica owners; `exchange.py` defines `Wave` (the static layout of a wave) and whole-wave transfer; `execution.py` advances the pipeline and broadcast according to the plan |
| `state/` | Momentum residency: `base.py` provides the momentum layout flattened by lifetime and the common logic; `resident.py` is the resident one; `swap.py` is Swap |
| `comm.py` | Collective communication primitives and process group utilities |
| `algorithm.py` | Pure math: NS, RMS scaling, and momentum and parameter updates, unaware of parameter types; fused matrix multiplication is invoked through `fsdp_turbo.ops.fused_matmul` |

Three types are built in: `DenseParamGroup` treats the entire two-dimensional weight as one matrix, `HeadParamGroup` shards by attention head and performs RMS scaling head by head, and `ExpertParamGroup` shards by local Experts. The three kinds of "group" each have boundaries:

| Object | Ownership and Lifetime |
| --- | --- |
| PyTorch `optimizer.param_groups` | Stores the hyperparameters set by the user and the learning rate scheduler. At writeback, the latest `lr`, `weight_decay`, and `matched_adamw_rms` are read from the group the parameter belongs to, so parameters in the same wave can use different learning rates. |
| `MuonParamGroup` | Holds the `ParamSpec`s of parameters following the same Muon rule across training steps; members may come from multiple PyTorch parameter groups. It is rebuilt when members or planning-affecting options change. |
| `Wave` | A batch within one plan that binds to exactly one parameter type group and carries the static send/receive layout of this rank. One parameter type group can produce multiple waves, and the same parameter can span multiple waves; the momentum is updated only in the wave where it is first used, the effective gradient is kept until the last writeback, and the HSDP broadcast becomes ready only after the last writeback. |

Plans are cached by the active parameter set and execution group: replanning happens when gradients appear or disappear in a step, group members change, or the planning options `momentum`, `nesterov`, `ns_steps`, and those declared by the type change; adjusting only `lr`, `weight_decay`, or `matched_adamw_rms` reuses the plan. Existing momentum and HSDP parameter ownership are not affected by replanning.

### Integrating a New Parameter Type

Subclass `MuonParamGroup`, implement the methods below, and register the subclass with `register_muon_param_group`; it then joins the generic pipeline without modifying `MuonPlanner` or `MuonExecution`:

- `discover(model, params, **model_options)` (optional): In `Muon.prepare_param_groups`, before the optimizer is constructed, find the parameters of this type from the model and return `{id(param): layout}`, where the layout can be `None`. The built-in Expert needs no layout (returns `None`), and Head returns `(num_heads, head_dim)`; the default returns empty, meaning identification relies on `match` alone. The first type to discover a parameter claims it, and `prepare_param_groups` splits parameter groups by type (within one original group, ordered by match order, with each Expert parameter forming its own group); the claim result `{id(param): (type, layout)}` is passed to `Muon` through `discovered_by_parameter`.
- `match(spec, options)` (optional): Identifies parameters at construction time. `spec` is the parameter's `ParamSpec`; `spec.claimed_by` is the type that discovered it, and `spec.layout` is the corresponding layout; `options` is the PyTorch parameter group the parameter belongs to. The default implementation is `spec.claimed_by is cls`, meaning a type claims the parameters it discovered itself; Dense overrides it to match all two-dimensional matrices. Later registration is tried first, and the built-in types in order are Expert, Head, and Dense. When constructing `Muon` directly, Expert and Head parameters must be given in `discovered_by_parameter`, such as `{id(w): (HeadParamGroup, (num_heads, head_dim))}`; otherwise two-dimensional parameters are treated as Dense and three-dimensional parameters raise an error.
- `describe(specs)`: Returns, in member order, a list of `ParamUnit`s for each member with gradients. A `ParamUnit` gives the source parameter, the row range in the normalized matrix and the writeback region, the NS iteration count, and the process group the shard belongs to (`process_group`, obtainable from `shard_of(spec)`). When `owner` is left empty, the planner decides: units without a process group stay local, units lying entirely on one rank stay on that rank, and the rest are assigned by LPT.
- `compute(matrices, steps, options)`: Orthogonalizes and scales same-shape matrices of `[count, rows, cols]`; `steps` is the NS iteration count of the batch (taken from the parameter group's `ns_steps`), and `options` is the `NSOptions` determined at optimizer construction (the `hybrid_ns` and Gram NS settings). Returns a tensor of the same shape; when `indexed_exchange` is not enabled, it can also return a list per matrix.
- `effective_lr(param, options)`: Computes the effective learning rate with the parameter group's live coefficients; decoupled weight decay is applied once per writeback region by the base class's `apply()`.

Momentum preparation and whole-wave send/receive are handled uniformly by `MuonExecution`, so parameter types do not need to care about them. Class attributes declare planning policies: `PLAN_OPTIONS` lists the parameter group options that trigger rebuilding, `indexed_exchange` makes waves of the same column width transfer by device row indices, `split_local_params` schedules fully local parameters into separate local waves, and `hsdp_small_scatter_tail` indicates whether HSDP allows the ordering of "local waves first, smallest local wave last".

The following example orthogonalizes two-dimensional weights carrying a `row_block` option in fixed row blocks:

```python
from fsdp_turbo.optimizer.muon import MuonParamGroup, ParamUnit, register_muon_param_group
from fsdp_turbo.optimizer.muon.algorithm import zeropower_via_newtonschulz5_batched


@register_muon_param_group
class RowBlockParamGroup(MuonParamGroup):
    PLAN_OPTIONS = (*MuonParamGroup.PLAN_OPTIONS, "row_block")
    indexed_exchange = True

    @classmethod
    def match(cls, spec, options):
        return bool(options.get("row_block")) and spec.param.ndim == 2

    def describe(self, specs):
        units = []
        for spec in specs:
            group, _ = self.shard_of(spec)
            rows, cols = spec.param.shape
            block, steps = self.options(spec.param_id)["row_block"], self.options(spec.param_id)["ns_steps"]
            units.extend(
                ParamUnit(spec.param_id, block, cols, rows, steps, row0=row0, process_group=group)
                for row0 in range(0, rows, block)
            )
        return units

    def compute(self, matrices, steps, options):
        return zeropower_via_newtonschulz5_batched(
            matrices, steps, options.hybrid_ns, options.gram_ns, options.gram_reset_steps
        )

    def effective_lr(self, param, options):
        return options["lr"]
```

The example assumes the number of rows is divisible by `row_block` and that gradients are row-sharded or lie entirely locally. Registration affects only optimizers constructed afterwards; an existing optimizer keeps the type list from its construction for its whole lifetime. Register before creating `Muon`, and set the corresponding option (such as `row_block`) in the parameter group. Combination with AdamW and the EP/non-EP domain split are still handled by `create_optimizer`.

## Configuration

List optimizers by name under `optimizer.optimizers` in the training configuration. Each entry's `type` selects the implementation, and the remaining keys are passed as-is to that optimizer's constructor; the top-level `lr` and `weight_decay` are the defaults when an entry does not set them. Parameter ownership is determined once, before any optimizer is constructed:

1. Parameters explicitly specified by `routes` go to the corresponding entry;
2. Among the remaining parameters, the matrices and Expert weights that Muon can handle go to the first Muon entry (except embeddings, the output vocabulary, one-dimensional parameters, and parameters matched by `ignore_params`);
3. The remaining parameters go to the first non-Muon entry.

Sub-optimizers are then constructed by EP/non-EP domain and then in entry order, and combined into a `MultiOptimizer`. Head/Expert layouts are detected automatically, with no separate switch needed.

```yaml
optimizer:
  lr: 0.02
  weight_decay: 0.1
  optimizers:
    muon:
      type: Muon
      momentum: 0.95
      nesterov: true
      matched_adamw_rms: 0.2
      ns_steps: 5
      comm: p2p
      swap: true
      ignore_params: ["embed_tokens", "lm_head"]
    adamw:
      type: AdamW
      betas: [0.9, 0.95]
      eps: 1.0e-8
      swap: true
```

The configuration is validated against the constructor signature at load time: an unknown parameter name directly raises an error that names the entry; numbers that YAML reads as strings (such as `1e-8`) are converted by the type of the parameter's default value. Without `optimizers`, the original `optimizer_type` construction method (such as `AdamW`, `AdamWSwap`) is used, and the two cannot be set at the same time.

### User-Defined Optimizers

Add an entry under `optimizers`; `type` can be a name in `torch.optim` (such as `SGD`), an `OptimizerFactory` registration name, or an importable constructor path; then use `routes` to hand parameters to it. For example, to hand LayerNorm to a custom algorithm:

```yaml
optimizer:
  optimizers:
    muon: {type: Muon}
    adamw: {type: AdamW}
    norms:
      type: my_project.optimizers.create_norm_optimizer
      lr: 1.0e-3
      custom_config:
        gain: 0.25
        momentum: 0.9
  routes:
    - optimizer: norms
      patterns: ["*.input_layernorm.weight", "*.post_attention_layernorm.weight"]
```

The constructor that `type` points to can be written as follows (`my_project/optimizers.py`):

```python
import torch


class ScaledMomentum(torch.optim.Optimizer):
    """velocity = momentum * velocity + gain * grad; param -= lr * velocity."""

    def __init__(self, params, *, lr: float, gain: float, momentum: float) -> None:
        super().__init__(params, {"lr": lr, "gain": gain, "momentum": momentum})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                velocity = self.state[param].setdefault("velocity", torch.zeros_like(param))
                velocity.mul_(group["momentum"]).add_(param.grad, alpha=group["gain"])
                param.add_(velocity, alpha=-group["lr"])
        return loss


def create_norm_optimizer(param_groups, *, lr: float = 1e-3, custom_config: dict | None = None) -> ScaledMomentum:
    # Only options named in this signature are accepted from the YAML entry.
    options = {"gain": 1.0, "momentum": 0.9, **(custom_config or {})}
    return ScaledMomentum(param_groups, lr=lr, **options)
```

The constructor receives the parameter groups and the entry's options; top-level defaults are injected only when the signature has `lr` / `weight_decay`, and only optimizers that accept `weight_decay` receive the decay / no-decay grouping. Each sub-optimizer gets an independent copy of the options. Option validation can simply live in the constructor.

`names` matches the full names of the final model parameters exactly, and `patterns` glob-matches full names case-sensitively; the two are unioned. An error is raised when different targets contend for the same parameter or an entire rule matches nothing; aliases of a shared parameter are treated as the same parameter object. A user constructor must return a leaf `torch.optim.Optimizer` whose parameter set matches the assignment result, and must support `step` without a closure and `zero_grad(set_to_none=True)`.

## Parameter Descriptions

Entries with `type: Muon` and `type: AdamW` are converted at configuration load time into `MuonOptimizerConfig` and `AdamWOptimizerConfig` in `fsdp_turbo/fsdp_turbo_config.py`; the fields are all the configurable parameters, defaults, and comments. A misspelled field name raises an error at load time and lists the valid fields, and string numbers in YAML are converted by field type. When `lr` and `weight_decay` are not written in an entry, `optimizer.lr` and `optimizer.weight_decay` apply. In Python you can also write `optimizers={"muon": MuonOptimizerConfig(momentum=0.9)}` directly. Other `type`s (registration names, `torch.optim` names, or dotted paths) stay as dicts and are passed as-is to the constructor, with parameter names checked against the constructor signature only.

### Muon (`type: Muon`)

- `p2p_wave_bytes`: Defaults to `1073741824` (1 GiB), the upper bound on bytes that a single owner assembles in a communication wave; when the dynamic device memory headroom is smaller, the headroom is used.
- `local_wave_peak_bytes`: Defaults to `null`, the upper bound on bytes for a single owner in a wave without communication; when `null`, the dynamic device memory headroom is used.
- `hsdp_bc_bytes`, `hsdp_bc_inflight_bytes`, `enable_hsdp`, `hsdp_replica_count`: The HSDP replica broadcast batch size, the in-flight upper bound, whether to split NS by replica, and the number of replica groups.
- `matched_adamw_rms`: The scale coefficient of the Muon update, default `0.2`.
- `momentum`, `nesterov`: The momentum coefficient and the Nesterov switch, defaults `0.95` and `true`.
- `ns_steps`: The number of NS iterations inside each update, default `5`.
- `hybrid_ns`: Defaults to `false`; when enabled, the coefficients switch from the ninth NS iteration, so no switch occurs when `ns_steps <= 8`.
- `gram_ns`: Defaults to `true`; matrices with an aspect ratio greater than 1.5 run equivalent NS iterations on the short-side Gram matrix, with the same result and less computation. When set to `false`, all matrices use the ordinary five iterations.
- `gram_ns_reset_steps`: Defaults to `2`; every this many iterations, Gram NS rebuilds the Gram matrix from the current matrix to suppress bf16 error accumulation. It must be a positive integer, and no rebuild happens when it is not smaller than `ns_steps`; it takes effect only when `gram_ns` is enabled.
- `comm`: The transport for owner exchange, default `p2p`, with `alltoall` optional; it does not change the logical matrix of NS.
- `swap`: Defaults to `false`; when enabled, the momentum is kept long-term in pinned CPU memory. Resident and Swap share the same planning, wave pipeline, and HSDP broadcast; only the storage location of the momentum differs.
- `mem_fraction_static`: Defaults to `0.8`, the safety fraction used by the dynamic wave budget.
- `ignore_params`: Defaults to an empty list; when automatically selecting Muon parameters, matching items are excluded and handed to non-Muon entries. Case-insensitive substrings or globs are supported; parameters explicitly routed to Muon are not affected.
- `num_attention_heads`, `num_key_value_heads`, `head_dim`, `hidden_size`: By default read from the model configuration, used to identify the per-head QKV layout.

### AdamW (`type: AdamW`)

`fsdp_turbo.optimizer.AdamW` inherits from `torch.optim.AdamW`, with constructor arguments identical to the native one (`betas`, `eps`, `amsgrad`, `foreach`, `fused`, etc.) and native state keys `exp_avg`, `exp_avg_sq`, and `step`. When resident, `step()` calls the native implementation directly; the following are added:

- `swap`: Defaults to `false`; when enabled, the two moment states are kept long-term in pinned CPU memory, and `step()` switches to `step_with_swap()`, which prefetches the next batch while computing the current batch and calls the native functional `adamw` for each batch.
- `swap_batch_bytes`: Defaults to `67108864` (64 MiB), the upper bound on bytes of the two moment states per batch; the smaller of it and `available device memory × mem_fraction_static / 2` is used.
- `mem_fraction_static`: Defaults to `0.8`.

DTensors and regular Tensors are split into different parameter groups to avoid mixing foreach / fused kernels. The legacy `optimizer_type: AdamWSwap` still maps to the implementation in `fsdp_turbo.memory.swap_optimizer` and is not a substitute for `AdamW(swap=True)` here.

### Wave and HSDP (`type: Muon`)

- `p2p_wave_bytes`: Defaults to `1073741824` (1 GiB), limiting P2P/AllToAll communication waves; the smaller of it and the dynamic budget is used, and this value is used when the dynamic budget is unavailable.
- `local_wave_peak_bytes`: Defaults to `null`, the estimated peak upper bound for local waves without communication. The explicit value, the dynamic budget, and the P2P limit are chosen in that order.
- `enable_hsdp`: Defaults to `true`, deduplicating Muon updates along the available replica dimension and broadcasting the updated parameter shards.
- `hsdp_bc_bytes`: Defaults to `536870912` (512 MiB), the upper bound of a single-batch broadcast for HSDP, used for checkpoint momentum broadcast and, when the next item is not set, for the training broadcast.
- `hsdp_bc_inflight_bytes`: Defaults to `null`, overriding only the single-batch size of the training broadcast.
- `hsdp_replica_count`: Defaults to `null`, using the full replica group; a smaller value must divide the group size evenly and splits it into sub-groups that update and broadcast independently.

The dynamic budget first computes, for each rank, the difference between the historical reserved device memory peak and the current reserved device memory, then divides by 5; it takes the minimum of the per-rank estimates and multiplies by `mem_fraction_static`. The base estimate is cached.

## Optimizer Construction Entry Point

```python
from fsdp_turbo.training.factories.optimizer_factory import create_optimizer

optimizer = create_optimizer(
    model,
    {"muon": {"type": "Muon", "swap": True}, "adamw": {"type": "AdamW", "swap": True}},
    routes=[],
    lr=0.02,
    weight_decay=0.1,
    ep_size=1,
)
```

A standalone call does not require importing the Trainer, the central training configuration, or initializing ParallelState. An explicit `ep_size` takes precedence over the model configuration; passing `1` disables the EP domain split. With only one sub-optimizer and no routes, that optimizer is returned directly; otherwise, a `MultiOptimizer` with a routing manifest is returned. Importing the new package registers no factory entries.

Construction responsibilities are carried by two layers: `create_optimizer` handles configuration and optimizer type resolution, the EP enablement decision, and orchestration of the legacy/vocab/bigmemory paths; `MultiOptimizer.from_model` receives the resolved `OptimizerSpec`, normalized routes, and `ep_enabled`, and internally performs parameter collection and deduplication, ownership assignment, decay grouping, EP/non-EP splitting, sub-optimizer construction, and routing manifest generation. The concrete algorithm's `select_parameters` and `prepare_param_groups` are still implemented by each optimizer. When combining already-created sub-optimizers directly, keep using `MultiOptimizer(model, children, key_names=...)`.

When the EP domain split is enabled, expert parameters recognize both the `efsdp` dimension of HSDP and the `edp_efsdp` dimension flattened by pure FSDP. `edp=1` means mesh flattening does not put expert parameters into non-EP; for example, with EP=2, EFSDP=4, and EDP=1, expert Muon parameters belong to `ep_muon`, ordinary matrices belong to `non_ep_muon`, and ordinary AdamW parameters belong to `non_ep_adamw`. Custom optimizers are still constructed by the actual domain of their parameters; only when ordinary LayerNorm parameters are routed to `norms` is `non_ep_norms` produced. An explicit `ep_size=1` still disables the split. If a checkpoint recorded expert parameters under this topology in non-EP sub-entries before the fix, the routing manifest changes after the fix; such checkpoints cannot restore optimizer state directly, and you can re-initialize with `checkpoint.load_optim: false`.

Checkpoints prepare state through `prepare_checkpoint_state()` and `materialized_optimizer_state()`; there is no need to manipulate the state manager directly.

## Notes

- The wave budget is not a hard cap on the optimizer's total device memory; NS scratch, overlapped communication buffers, and state transfers still occupy memory, and a single very large matrix may not avoid OOM through wave splitting.
- When constructing `Muon` directly without passing `param_name_by_id`, parameters are named by their position in the parameter groups, ensuring consistent compute owner assignment across ranks; when constructed through `create_optimizer`, model parameter names are used.
- HSDP configuration depends on the actual replica groups, and EP/non-EP each follow their own topology; Muon's deduplication and full-matrix communication are not automatically applied to AdamW or user algorithms. Under HSDP, the momentum is stored only on the replica owner; at checkpoint time the owner broadcasts it, and the non-owner copies are discarded after saving.
- User optimizers must support the Tensor/DTensor layouts and dtypes assigned to them. Explicit routing to Muon still requires a two-dimensional or recognized Expert layout; one-dimensional parameters are not supported.
- Each parameter belongs to only one sub-optimizer, and sub-entries are ordered by EP/non-EP domain and then by entry configuration order; they share one outer clipping and scheduler, and all actual parameter groups need an lr. A missing gradient does not change sub-entry membership, and algorithms that require repeated closures are not supported.
- AdamW's bias correction counts steps per parameter (native semantics); a parameter's step does not increase on a step where it has no gradient.
- A checkpoint saves the routing manifest and validates it before restoring; the manifest is independent of the order in which entries are written in the configuration. Restoration is rejected when ownership or implementation classes change; `checkpoint.load_optim: false` can rebuild the optimizer state, but it does not reset the scheduler automatically.
- A custom `type` executes Python code; use only trusted plugins and configurations. Likewise, restore checkpoints only from trusted training artifacts.
- Whether a model uses Muon is decided by the model owner; optimizer integration does not require modifying `fsdp_turbo/models/`. The short training runs in the examples are for smoke testing and profiling, and do not represent validation of convergence, all device layouts, or checkpoint-based resumable training.
