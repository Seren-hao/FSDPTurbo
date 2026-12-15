# Online Packing

Online packing merges multiple multimodal samples into one packed record at training startup, for
direct consumption by packed-TND context parallelism. The plan is built only in memory, is never written to disk, and is recomputed after a process restart.

Related code:

- `fsdp_turbo/training/dataset/packing.py`: `PackConfig`, `PackingError`, and `build_pack_plan`;
- `fsdp_turbo/training/dataset/online_pack.py`: `OnlinePackDataset`;
- `fsdp_turbo/training/dataloader.py`: `build_dataloader` and
  `_pack_fingerprint_context`;
- `fsdp_turbo/models/deepseek/deepseek_v41/processor.py`: `measure_document`.

## Correspondence with Megatron / MindSpeed

| Megatron / MindSpeed | FSDPTurbo | Meaning |
|---|---|---|
| `--pack` | `data.pack_online: true` | Merge multiple samples into one; library-level implementation switch |
| `--neat-pack` | `data.sfa_layout: "TND"` | Documents do not attend to each other; the TND collate computes `actual_seq_len` from `documents` |

Turbo does not add `neat_packing` / `reset_attention_mask`: document boundaries are already expressed by
`data.sfa_layout`, and the packed-TND path reads the length of each document directly.

## Configuration Items

| Configuration Item | Default Value | Description |
|---|---|---|
| `data.pack_online` | `false` | Build the pack plan at startup without writing it to disk; corresponds to Megatron `--pack` |
| `data.max_documents_per_pack` | `0` | Maximum number of documents in a single pack; `0` means unlimited |
| `data.pack_oversized_policy` | `"error"` | Policy when a single document exceeds `data.max_seq_length`: `error` raises an error, `skip` skips the document, and `truncate` truncates it to `max_seq_length` (rounded down to a multiple of `lcm`) |

Constraints (validated in `validate_data_config` of `FSDPTurboConfig.__post_init__`):

- `data.pack_online: true` requires `data.is_multimodal: true` and
  `data.sfa_layout: "TND"`;
- `data.max_documents_per_pack` must be a non-negative integer;
- `data.pack_oversized_policy` can only be `error`, `skip`, or `truncate`.

## Startup Behavior

After building the dataset and collate and before creating the sampler, `build_dataloader` wraps the dataset
with `OnlinePackDataset`:

1. Call `processor.measure_document(text, images)` once for each rendered record to
   obtain the unaligned token count;
2. Align lengths upward to `lcm`, the least common multiple of the positive values in
   `processor.model_args.compress_ratios`, and greedily pack by `data.max_seq_length` (no sorting, no reordering, no dropping,
   no padding);
3. Raise `PackingError` directly when any pack satisfies `tokens // lcm < cp_size`;
   the error message includes the pack index, units, `min_units`, the document range, and the token count;
4. `budget // lcm < cp_size` also raises an error at construction time;
5. When a single document exceeds `data.max_seq_length`, raise an error, skip, or truncate it
   according to `data.pack_oversized_policy`; under `truncate`, the plan clamps the document length to `max_seq_length` (rounded
   down to a multiple of `lcm`), and the collate uses the same upper bound to cut tokens through the processor's SFT budget
   (`infer_seqlen`, which prefers keeping the beginning of the answer); image spans are never split.

Each pack is handed to the existing TND as `{"documents": [...], "sfa_layout": "TND"}`
collator; with `data.pack_online: true`, individual records are rendered as usual, and the input itself is no longer required
to be packed already.

`OnlinePackDataset` also accepts an optional `transform`: when the dataset of an upper-level training framework (such as FSDPTraining)
still contains raw `messages` records, it is used to render each record into the
`{"text", "images"}` format expected by the collator. `transform` runs per record only when a pack is produced, and does not participate in the plan or the fingerprint,
so it must remain deterministic; `fsdp_turbo`'s own `build_dataloader` feeds already-rendered rows
and does not pass this parameter.

### Fingerprint

At construction time, `OnlinePackDataset` hashes the following five fields into the plan fingerprint:

| Field | Value |
|---|---|
| `data_hash` | Local files: `sha256("{path}\|{st_size}\|{st_mtime_ns}\|{len(dataset)}")`; remote datasets: `sha256("{path}\|{config}\|{split}\|{len(dataset)}")`. Detects file replacement and truncation, but not content rewrites with the same size and mtime |
| `tokenizer_id` | `"{tokenizer class name}:{tokenizer.name_or_path}"` |
| `transformers_version` | `transformers.__version__` |
| `model_fields` | Fields in `processor.model_args` that affect length: `image_token_id`, `vision_n_layers`, `vision_patch_size`, `vision_downsample_ratio`, `vision_min_pixels`, `vision_max_wh_ratio`, `vision_max_n_token`, `compress_ratios`, and `max_seq_len`; missing fields are skipped |
| `cp_size` | Context parallelism when building the plan (`distributed.kv_allgather_parallel_size`) |

## Limitations

- At startup, the dataset is scanned in full and each record is measured; with large datasets, startup time grows linearly with the number of records;
  after a restart it is recomputed, with no sidecar cache.
- `data.pack_online` supports only multimodal data (`data.is_multimodal: true`) and
  `data.sfa_layout: "TND"`; packed-TND itself also requires `data.batch_size: 1`.
- `truncate` only guarantees consistent length: truncated text changes the training distribution, and whether the tail of the answer is kept
  is decided by the processor's SFT budget; an image span that itself exceeds the budget still raises an error.
- The input must be per-record: when `data.pack_online` is enabled, packed records that already contain a `documents` column
  are rejected.
- After the plan, no filter/select may be applied to the dataset; otherwise construction fails because the source length changed.
- `DistributedSampler` defaults to `drop_last=False`; when the number of packs is not divisible by the data-parallel degree, tail packs are repeated.
- On resumption, `BaseTrainer` compares the plan fingerprint: the checkpoint saves the `OnlinePackDataset.fingerprint` from construction time,
  and if it does not match the current plan at resumption (data, tokenizer, model length fields, or CP degree changed), resumption is rejected with an error;
  callers with self-built training loops must save and validate this fingerprint themselves.
- `cp_size` defaults to 1 in `build_dataloader`: when called directly without `BaseTrainer` (CP degree > 1), the plan is built with 1,
  so the short-pack check is ineffective; use `BaseTrainer` (which passes `distributed.kv_allgather_parallel_size` automatically) or pass the parameter explicitly.
- The `data_hash` of hub datasets contains only path/config/split/record count, not revision: a force push to the remote repository (revision moved forward)
  is not detected by the fingerprint; local files, on the other hand, contain no content hash, so content rewrites with the same size and mtime are also not detected.
- URL images (http/https) are fully downloaded once during the length-measuring stage (pixels are not decoded), and read again by the collate:
  with URL images in the dataset, startup time and bandwidth scale linearly with the number of images.

## Usage Example

An example is as follows:

```yaml
data:
  dataset_path: /path/to/train.jsonl
  is_multimodal: true
  sfa_layout: "TND"
  batch_size: 1
  max_seq_length: 4096
  pack_online: true
  max_documents_per_pack: 0
  pack_oversized_policy: "error"

distributed:
  kv_allgather_parallel_size: 4
```
