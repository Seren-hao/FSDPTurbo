# Vocabulary Parallelism

FSDPTurbo provides vocabulary parallelism (VP) for very large vocabulary embedding tables (such as the PLE n-gram table of Qwen4-Exp, with about 51B parameters). It shards the `[vocab, dim]` weight of `nn.Embedding` along the vocabulary dimension (dim 0) across multiple devices, and token IDs are dispatched through All-to-All communication to the devices holding the corresponding vocabulary shards for embedding lookup, so that a very large embedding table can **reside on the device and remain trainable**. VP is the counterpart of expert parallelism (EP) on embedding tables: experts are sharded along the expert dimension, while embedding tables are sharded along the vocabulary dimension.

## Configuration

Configure the vocabulary parallelism degree and the VP plan in the `distributed` section (using the Qwen4-Exp PLE n-gram table as an example):

```yaml
distributed:
  vocab_parallel_size: 8
  vocab_fully_shard_parallel_size: 1
  vocab_data_parallel_size: 1
  vp_plan:
    apply_modules:
      - model.language_model.layers.{*}.ple.ple_embedding.ngram_embedding
```

For a complete training example, see `examples/qwen3_8`.

## Parameter Descriptions

| Parameter | Description |
|---|---|
| `vocab_parallel_size` | Vocabulary parallel degree; the embedding table is sharded along the vocabulary dimension across the VP group |
| `vocab_fully_shard_parallel_size` | Vocabulary FSDP2 (V-FSDP) parallel degree; further fully shards the VP shards. When not set, it is automatically computed as `world_size // (vocab_parallel_size × vocab_data_parallel_size)` |
| `vocab_data_parallel_size` | Vocabulary data parallel degree |
| `vp_plan.apply_modules` | List of modules to which VP is applied, supporting the `model.language_model.layers.{*}` wildcard; the matched target must be `nn.Embedding` |
| `vp_plan.apply_vfsdp_modules` | List of modules to which V-FSDP is applied; defaults to the same as `apply_modules` |
| `vp_plan.gradient_divide_factor` | Gradient divide factor of the backward All-to-All; defaults to `WORLD_SIZE` (consistent with the gradient averaging semantics of FSDP for dense parameters) |

## How It Works

1. **Weight sharding**: `vocab_parallelize_modules` shards the matched embedding weight along the vocabulary dimension into a DTensor with `Shard(0)`, and records the vocabulary range `[start, end)` of each rank. For tables that reside on the host (such as the PLE table shared through `/dev/shm`), only this rank's shard is moved onto the accelerator, avoiding OOM caused by moving the whole table onto the device.
2. **All-to-All embedding lookup**: the module's forward is replaced with an all-to-all dispatcher: sort and group by the rank that owns each token ID → All-to-All dispatch of the IDs → each rank performs the lookup with `F.embedding` on its local shard → a differentiable All-to-All returns the embedding vectors → an inverse permutation restores the input order. The VP group also acts as a data parallel group (each rank embeds different tokens).
3. **V-FSDP second-level sharding**: `vocab_fully_shard_modules` applies FSDP2 fully sharding on top of the VP shards, further reducing the per-card storage to `[vocab/(vp×vfsdp), dim]`; the forward unshards and only reassembles this rank's contiguous vocabulary window, and no rank ever materializes the whole table.
4. **Pure VP mode**: when `vocab_data_parallel_size × vocab_fully_shard_parallel_size == 1`, fully_shard is skipped, the VP parameters stay outside the FSDP unit, and the mixed precision conversion and gradient division are instead performed in the backward All-to-All.

VP uses an independent `vdp/vfsdp/vp` mesh and can coexist with expert parallelism. `FSDPTurbo` applies VP before applying FSDP: V-FSDP modules are taken over by `vp_plan` (the related patterns are automatically removed from `fsdp_plan.apply_modules`), and pure VP modules are automatically added to `fsdp_plan.ignored_modules`; in neither case is manual adjustment of the FSDP plan required.

## Module Requirements

- The matched target must be `nn.Embedding`.
- The `max_norm`, `scale_grad_by_freq`, and `sparse` options of `nn.Embedding` are not supported.

## Notes

- **Enabling conditions**: VP is enabled when `vocab_parallel_size > 1` and `vp_plan.apply_modules` is not empty. If only the parallel degree is set or only the modules are specified, a warning is raised and the vocabulary handling of the model and regular FSDP is retained.
- **Parallelism combination constraint**: the product of VDP, V-FSDP, and VP in the mesh equals the total number of processes. When V-FSDP is omitted, the product of VDP and VP must be positive and evenly divisible by the total number of processes. For example, with 12 processes, VP=4 and VDP=2 cannot be partitioned, while VDP=3 allows V-FSDP to be derived as 1. When V-FSDP is explicitly set, the mesh derives VDP from the product of V-FSDP and VP.
- **Relationship with FSDP**: VP modules cannot be taken over by an ancestor FSDP unit; the configuration validation handles pattern ownership automatically, with no manual adjustment required.
- **Memory estimation**: taking the PLE table with ~51B parameters (bf16) as an example, with `vp=8, vfsdp=1` each card holds about 12.8 GB of parameters and the corresponding optimizer states.

VP shards the vocabulary table with `Shard(0)` of DTensor; the trailing shard may be shorter or empty. Both weights and checkpoints use the original vocabulary row counts, and the input ID range is `[0, num_embeddings)`.

Setting `distributed.vp_plan.host_by_cpu: true` keeps trainable vocabulary tables that do not use `padding_idx`, along with their Adam states, on the host. V-FSDP size is 1, VP shards rows, VDP replicates the same window, and the product of the VP and VDP sizes equals the total number of processes. Replicas accumulate gradients by row before clipping or updating. Embedding lookup still uses all-to-all; the optimizer factory selects SparseAdam for host vocabulary tables, and the unified clipping entry counts sparse gradients into the global norm. Weights and states of unmatched rows keep their original values, and the update does not apply AdamW weight decay to the vocabulary table.

CPU vocabulary tables enable, by default, request-side deduplication (`dedup`), device-side gradient merging across micro-batches (`device_merge`), and side-stream asynchronous gradient return (`async_offload`); each can be disabled separately. With `device_merge: true`, the device gradients of each micro-batch are kept, uniformly sorted and merged before clipping or updating, and then only the unique rows are returned; when disabled, `device_sort: true` can be set to sort the rows of each return, while cross-micro-batch merging still runs on the CPU. `device_sort` is disabled by default, consistent with MM. With `prefetch: true`, each rank can call `finish = embedding.vp_prefetch(ids)` in advance and call `finish()` once when consuming. Enabling `prefetch_split` at this point postpones the second all-to-all until consumption. When prefetch is disabled for host vocabulary tables, `prefetch_split` has no effect. Device vocabulary tables require both `prefetch` and `prefetch_split` to be disabled. All ranks must initiate and complete collective communication in the same order.

Training resumption uses DCP.

SparseAdam reuses PyTorch's sparse update formula; momentum is created with `zeros_like(param)` with the same dtype as the vocabulary parameters, remaining consistent with MM.

### Optimizer Responsibilities

`create_optimizer(model, config=...)` uses `host_vocab_row_grads(model)` to obtain the pairing of weights and row gradient accumulators from the host `embedding`. `VocabSparseAdam` updates the host vocabulary table by valid rows. If the model also has regular parameters, `VocabOptimizer` combines the regular optimizer and the sparse optimizer, providing a unified entry point for the scheduler, gradient clearing, and DCP. When the model has only a host vocabulary table, `VocabSparseAdam` is used directly; without a host vocabulary table, the configured regular optimizer is used directly.

The Trainer provides the factory with hooks for callback installation. The factory attaches the quantization cache cleanup and state prefetch hooks to the regular optimizer created through the `optimizer_type` path. If the regular optimizer is `AdamWSwap`, `optimizer.clip_grad_keep_on_device: true` also applies to the regular gradients in the combined optimizer. The valid-row gradients of the host vocabulary table are handled by the sparse optimizer.

`VocabOptimizer` is responsible for the combined state of host VP and DCP recovery. Named optimizers use `MultiOptimizer` and its parameter routing list; the current configuration entry requires `optimizer_type` for host VP.

When VP is installed, each matched `embedding` registers the weight placement on the module. Both device tables and host tables are managed by VP; generic weight materialization and HF broadcast adopt CPU placement only for tables that reside on the host.

For `meta` host vocabulary tables, VP allocates only the current rank's CPU shard. The training entry point must complete model initialization or weight loading before the first embedding lookup. When randomly initializing from scratch, the model initialization flow must ensure that different VP shards use different random sequences and that VDP replicas of the same shard are consistent.
