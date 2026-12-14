# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""DeepSeek-V4.1 Host Engram VP sharding and routing tests.

Run pytest on this file for the CPU/Gloo shard, initialization, checkpoint
key, frozen-weight and replica checks. Run the same file with torchrun for
eight-rank routing, gradient clipping and CANN ElasticBuffer parity:

    torchrun --nproc_per_node=8 tests/unit_tests/models/test_deepseek_v41_engram_vp_routing.py
"""

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import (
    HostOffloadEngram,
    TorchHostOffloadEngram,
)

# logical 3000 rows -> physical 2048-aligned 4096 rows; ceil over vp=3 gives
# 1366-row shards, so the last shard holds 268 lookable rows + 1094 padding
# rows (random, never looked up) + 2 zero tail rows.
LOGICAL_ROWS = 3000
PHYSICAL_ROWS = 4096
EMBED_DIM = 64
SHARD_SEED = 1234


def _init_gloo(store_directory, tag, rank, world_size):
    store = Path(store_directory) / f"pg-{tag}"
    dist.init_process_group("gloo", init_method=store.as_uri(), rank=rank, world_size=world_size)
    torch.manual_seed(SHARD_SEED)


class _StubParallelState:
    """The two accessors Engram's pre_fsdp_hook actually uses."""

    def __init__(self, vp_mesh, replica_mesh):
        self._vp_mesh = vp_mesh
        self._replica_mesh = replica_mesh

    def get_vp_device_mesh(self):
        return self._vp_mesh

    def get_device_mesh(self, name):
        assert name == "vdp_vfsdp", name
        return self._replica_mesh


def _ceil_shard_worker(rank, store_directory):
    """vp=3 over a 4096-row physical table: 1366-row shards, rank 2 has 2 zero rows."""
    try:
        _init_gloo(store_directory, "ceil", rank, 3)
        mesh = init_device_mesh("cpu", (1, 1, 3), mesh_dim_names=("vdp", "vfsdp", "vp"))
        vp_mesh = mesh["vp"]
        table = TorchHostOffloadEngram(
            LOGICAL_ROWS,
            EMBED_DIM,
            layer_id=3,
            pin_memory=False,
        )
        table.shard_(vp_mesh)

        local_rows = -(-PHYSICAL_ROWS // 3)  # ceil(4096/3) = 1366
        assert table.local_rows == local_rows, (table.local_rows, local_rows)
        assert table.row_start == rank * local_rows
        # Owner resolution stays a single integer division over the padded
        # layout: every logical row lands inside a real shard.
        probe = torch.arange(0, table.logical_num_embeddings)
        owners = probe // table.local_rows
        assert int(owners.max()) == 2 and int(owners.min()) == 0

        if rank == 2:
            valid_rows = PHYSICAL_ROWS - table.row_start
            assert valid_rows == 1364
            assert table.weight[valid_rows:].abs().sum().item() == 0.0, "ceil-padded tail rows must stay zero"
            assert table.weight[0].abs().sum().item() > 0.0
        assert table.logical_num_embeddings == LOGICAL_ROWS
        assert table.num_embeddings == PHYSICAL_ROWS

        # Deterministic init: same layer -> identical shard; other layer -> differs.
        twin = TorchHostOffloadEngram(
            LOGICAL_ROWS,
            EMBED_DIM,
            layer_id=3,
            pin_memory=False,
        )
        twin.shard_(vp_mesh)
        assert torch.equal(twin.weight.data, table.weight.data)
        other = TorchHostOffloadEngram(
            LOGICAL_ROWS,
            EMBED_DIM,
            layer_id=4,
            pin_memory=False,
        )
        other.shard_(vp_mesh)
        assert not torch.equal(other.weight.data, table.weight.data)

        # Checkpoint suffix + state_dict key rename.
        suffix = f".vp_shard_{rank:05d}_of_00003"
        assert table._checkpoint_suffix() == suffix
        state = table.state_dict()
        assert f"weight{suffix}" in state and "weight" not in state

        # Re-sharding with the same mesh object is a no-op (the production
        # path always re-passes the same parallel_state-owned mesh).
        assert table.shard_(vp_mesh) is table

        # pre_fsdp_hook wires the VP mesh and the flattened replica domain.
        fresh = TorchHostOffloadEngram(
            LOGICAL_ROWS,
            EMBED_DIM,
            layer_id=6,
            pin_memory=False,
        )
        replica_mesh = mesh["vdp", "vfsdp"]._flatten(mesh_dim_name="vdp_vfsdp")
        fresh.pre_fsdp_hook(_StubParallelState(vp_mesh, replica_mesh))
        assert fresh.mesh is vp_mesh
        assert fresh._replica_group is None  # vdp==1: no replica group

        # A non-1D mesh (the full 3-D mesh) is rejected outright.
        rejected = TorchHostOffloadEngram(
            LOGICAL_ROWS,
            EMBED_DIM,
            layer_id=7,
            pin_memory=False,
        )
        try:
            rejected.shard_(mesh)
            raise AssertionError("3-D mesh must be rejected")
        except ValueError:
            pass
    finally:
        dist.destroy_process_group()


def _replica_and_degenerate_worker(rank, store_directory):
    """Replica determinism (vdp=2) and the degenerate vp=1 layout, world=4."""
    try:
        _init_gloo(store_directory, "repl", rank, 4)
        mesh = init_device_mesh("cpu", (2, 1, 2), mesh_dim_names=("vdp", "vfsdp", "vp"))
        vp_mesh = mesh["vp"]
        table = TorchHostOffloadEngram(
            LOGICAL_ROWS,
            EMBED_DIM,
            layer_id=5,
            pin_memory=False,
        )
        table.requires_grad_(False)
        table.shard_(vp_mesh)
        table.wire_replica_mesh(mesh["vdp"])
        assert not table.weight.requires_grad
        original = table.weight.detach().clone()
        projected = torch.nn.Linear(EMBED_DIM, 1)
        optimizer = torch.optim.AdamW([table.weight, *projected.parameters()])
        rows = table(torch.tensor([0, LOGICAL_ROWS - 1]))
        assert not rows.requires_grad
        projected(rows.float()).sum().backward()
        table.reduce_sparse_gradient_across_replicas()
        assert table.pending_sparse_grad() is None
        assert projected.weight.grad is not None
        optimizer.step()
        assert torch.equal(table.weight, original)
        assert table.local_rows == PHYSICAL_ROWS // 2
        assert table.row_start == (rank % 2) * table.local_rows

        # Ranks (r, r+2) form one replica pair; their shards must be identical.
        checksum = torch.tensor([table.weight.data.double().sum().item()])
        gathered = [torch.empty_like(checksum) for _ in range(2)]
        dist.all_gather(gathered, checksum, group=mesh["vdp"].get_group())
        assert gathered[0].item() == gathered[1].item(), "replicas of one VP shard must initialize identically"

        # Degenerate vp=1 in a multi-rank world: every rank keeps the whole
        # table and the suffix names a single shard.
        full_mesh = init_device_mesh("cpu", (4, 1, 1), mesh_dim_names=("vdp", "vfsdp", "vp"))
        unsharded = TorchHostOffloadEngram(
            LOGICAL_ROWS,
            EMBED_DIM,
            layer_id=9,
            pin_memory=False,
        )
        unsharded.shard_(full_mesh["vp"])
        assert unsharded.local_rows == PHYSICAL_ROWS
        assert unsharded.row_start == 0
        assert unsharded._checkpoint_suffix() == ".vp_shard_00000_of_00001"
        state = unsharded.state_dict()
        assert "weight.vp_shard_00000_of_00001" in state
    finally:
        dist.destroy_process_group()


def test_ceil_shard_with_zero_padded_tail(tmp_path):
    mp.spawn(_ceil_shard_worker, args=(tmp_path,), nprocs=3, join=True)


def test_replica_determinism_and_degenerate_vp1(tmp_path):
    mp.spawn(_replica_and_degenerate_worker, args=(tmp_path,), nprocs=4, join=True)


LOGICAL = 4097  # odd on purpose: the physical table is zero-padded to 6144
DIM = 128
BATCH = 1
SEQ = 512
SEED = 2024

_FAILURES = []


def _check(cond, msg, rank):
    if not cond:
        print(f"[rank {rank}] FAIL: {msg}", flush=True)
        _FAILURES.append(msg)


def _reference_shard(table):
    """Recompute the deterministic local shard from the documented seed rule."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed((SEED + table.layer_id + table.row_start) % (2**64))
    shard = torch.empty(table.local_rows, DIM, dtype=torch.bfloat16)
    valid_rows = max(0, min(table.local_rows, table.num_embeddings - table.row_start))
    nn.init.normal_(shard[:valid_rows], std=table.init_std, generator=generator)
    shard[valid_rows:].zero_()
    return shard


def _full_reference(table, vp_mesh, device):
    """Gather every VP shard into the full PHYSICAL table.

    The VP group of an accelerator mesh speaks the accelerator backend, so
    the gather runs on-device and only the final reference stays there. The
    zero-padded tail rows stay in the reference so every rank can compare
    its full local_rows slice; lookups never request padded rows.
    """
    local = table.weight.detach().to(device)
    gathered = [torch.empty_like(local) for _ in range(vp_mesh.size())]
    dist.all_gather(gathered, local, group=vp_mesh.get_group())
    full = torch.cat([part.cpu() for part in gathered])
    _check(
        tuple(full.shape) == (table.num_embeddings, DIM),
        f"gathered table shape {tuple(full.shape)}",
        dist.get_rank(),
    )
    return full.to(device)


def _fp32_grad_reference(ids, grad_out, physical_rows, device):
    """Build the GLOBAL lookup gradient in fp32 for a VP-sharded table.

    Every rank in the world may request any row, so the gradient of a
    sharded table row is the sum over ALL ranks' contributions. The fetch
    output is BF16, so the backward casts the per-position gradient to
    BF16 before the routed fp32 accumulation; the reference quantizes the
    same way and the world all_reduce completes the global sum.

    Returns ``(reference, magnitude)`` where ``magnitude`` accumulates the
    absolute addends: near-cancelling sums keep small values but large
    bf16 rounding noise, so the comparison bound scales with the addend
    magnitudes, not the (tiny) result.
    """
    reference = torch.zeros(physical_rows, DIM, dtype=torch.float32, device=device)
    magnitude = torch.zeros(physical_rows, DIM, dtype=torch.float32, device=device)
    values = grad_out.reshape(-1, DIM).to(torch.bfloat16).float()
    flat_ids = ids.reshape(-1).long()
    reference.index_add_(0, flat_ids, values)
    magnitude.index_add_(0, flat_ids, values.abs())
    dist.all_reduce(reference, group=dist.group.WORLD)
    dist.all_reduce(magnitude, group=dist.group.WORLD)
    return reference, magnitude


def _boundary_ids(world, local_rows, logical, device):
    generator = torch.Generator().manual_seed(1234)
    ids = torch.randint(0, logical, (BATCH, SEQ), generator=generator)
    edges = torch.arange(1, world + 1) * local_rows
    # Probe both sides of every shard boundary plus the global first row.
    probes = torch.stack((edges - 1, edges), dim=1).reshape(-1)
    ids[0, 0] = 0
    ids[0, 1 : 1 + probes.numel()] = probes
    return ids.clamp_(0, logical - 1).to(device)


def _run_parity_phase(table, vp_mesh, vp_rank, rank, device, ids=None):
    """Forward/backward parity of one sharded table against its reference."""
    local_rows = table.local_rows
    full = _full_reference(table, vp_mesh, device)
    # The deterministic init rule must reproduce the local shard bit for bit.
    _check(
        torch.equal(table.weight.detach().cpu(), _reference_shard(table)),
        "local shard != seeded reference",
        rank,
    )

    if ids is None:
        ids = _boundary_ids(vp_mesh.size(), local_rows, table.logical_num_embeddings, device)
    grad_out = torch.randn(BATCH, SEQ, DIM, dtype=torch.float32, device=device)

    fetched = table(ids)
    reference = torch.nn.functional.embedding(ids, full)
    _check(fetched.shape == reference.shape, "forward shape mismatch", rank)
    _check(torch.equal(fetched, reference), "forward output mismatch", rank)

    (fetched * grad_out).sum().backward()
    reference_grad, magnitude = _fp32_grad_reference(ids, grad_out, table.num_embeddings, device)

    pending = table.pending_sparse_grad()
    _check(pending is not None, "no pending sparse gradient after backward", rank)
    dense = pending.to_dense().float()
    row_start = table.row_start
    ref_slice = reference_grad[row_start : row_start + local_rows].cpu()
    mag_slice = magnitude[row_start : row_start + local_rows].cpu()
    _check(
        tuple(dense.shape) == tuple(ref_slice.shape),
        f"backward grad shape {tuple(dense.shape)} != reference {tuple(ref_slice.shape)}",
        rank,
    )
    # The fetch output is BF16 and its backward accumulates BF16 grads, so
    # the routed result can sit a few BF16 ulps per add away from the fp32
    # reference depending on accumulation order. Near-cancelling sums keep
    # small results with large addends, so the bound scales with the addend
    # magnitudes, not the result. Routing errors, by contrast, land whole
    # row values away, orders of magnitude outside this bound.
    _check(
        _within_bf16_noise(dense, ref_slice, mag_slice),
        _mismatch_report("backward: local sparse grad", dense, ref_slice, mag_slice),
        rank,
    )
    return dense


def _within_bf16_noise(actual, expected, magnitude):
    """True when |actual - expected| stays within bf16 accumulation noise.

    Two ulps per addend magnitude plus a small floor covers duplicate-add
    rounding, near-cancellation, and the final bf16 cast.
    """
    bound = 2**-7 * (magnitude + expected.abs()) + 1e-3
    return bool(((actual - expected).abs() <= bound).all().item())


def _mismatch_report(what, actual, expected, magnitude=None):
    diff = (actual - expected).abs()
    if diff.numel() == 0:
        return f"{what} != reference slice (empty tensors)"
    if magnitude is not None:
        bound = 2**-7 * (magnitude + expected.abs()) + 1e-3
    else:
        bound = 1e-2 + 2**-5 * expected.abs()
    violation = (diff - bound).reshape(-1)
    worst = int(violation.argmax().item())
    row, col = divmod(worst, actual.shape[-1])
    bad_rows = int((diff > bound).any(dim=-1).sum().item())
    detail = (
        f"row {row} col {col}: got {actual[row, col].item():.6g} "
        f"vs ref {expected[row, col].item():.6g}; "
        f"{bad_rows}/{actual.shape[0]} rows beyond tolerance"
    )
    return f"{what} != reference slice (max diff {diff.max().item():.4g}; {detail})"


def phase_pure_vp(rank, device):
    """A. vp=8: routing parity + clip norm reduction over the VP group."""
    mesh = init_device_mesh(device, (1, 1, 8), mesh_dim_names=("vdp", "vfsdp", "vp"))
    vp_mesh = mesh["vp"]
    vp_rank = dist.get_rank(vp_mesh.get_group())

    torch.manual_seed(SEED)
    table = TorchHostOffloadEngram(LOGICAL, DIM, layer_id=1, pin_memory=False)
    table.shard_(vp_mesh)
    _check(table.local_rows == 768, f"local_rows {table.local_rows} != 768", rank)

    _run_parity_phase(table, vp_mesh, vp_rank, rank, device)

    # The global clip norm must reduce the sparse squared norm over the VP
    # group: the shards partition the table, so the sum is the global norm.
    local_sq = table.pending_sparse_grad().values().float().square().sum().to(device)
    expected_sq = local_sq.clone()
    dist.all_reduce(expected_sq, group=vp_mesh.get_group())
    spare_model = nn.Linear(4, 4).to(device)
    # A deterministic dense part keeps the norm computation on its intended
    # path instead of depending on empty-gradient behavior.
    for parameter in spare_model.parameters():
        parameter.grad = torch.ones_like(parameter)
    dense_sq = sum(parameter.grad.float().square().sum() for parameter in spare_model.parameters())
    total_norm = HostOffloadEngram.custom_clip_grad_norm(spare_model, [table], max_norm=1e9, norm_type=2.0, group=None)
    expected_total = float((expected_sq + dense_sq).sqrt())
    _check(
        abs(total_norm - expected_total) <= 1e-3 * max(1.0, expected_total),
        f"clip global norm {total_norm} != reference {expected_total}",
        rank,
    )


def phase_replica_merge(rank, device):
    """B. vp=4 + vdp=2: replicas merge sparse grads into the identical sum."""
    mesh = init_device_mesh(device, (2, 1, 4), mesh_dim_names=("vdp", "vfsdp", "vp"))
    vp_mesh = mesh["vp"]
    vp_rank = dist.get_rank(vp_mesh.get_group())
    local_rows = 1536  # ceil(6144 / 4)

    torch.manual_seed(SEED)
    table = TorchHostOffloadEngram(LOGICAL, DIM, layer_id=2, pin_memory=False)
    table.shard_(vp_mesh)
    table.wire_replica_mesh(mesh["vdp", "vfsdp"]._flatten(mesh_dim_name="vdp_vfsdp"))
    _check(table._replica_size == 2, "replica group must pair the vdp ranks", rank)

    # Distinct ids per replica: gradients must SUM across the pair.
    base = _boundary_ids(4, local_rows, LOGICAL, device)
    ids = (base + 61 * (vp_rank + 1)) % LOGICAL
    ids = torch.cat((base, ids)).reshape(2, BATCH * SEQ).to(device)

    grad_out = torch.randn(ids.shape + (DIM,), dtype=torch.float32, device=device)
    fetched = table(ids)
    (fetched * grad_out).sum().backward()

    # Reference: the merged replica gradient is the world-summed global
    # gradient (vp-routed accumulation + the replica merge), sliced to the
    # local shard range.
    replica_ref, magnitude = _fp32_grad_reference(ids, grad_out, table.num_embeddings, device)

    table.reduce_sparse_gradient_across_replicas()
    merged = table.pending_sparse_grad()
    _check(merged is not None, "merged sparse grad missing", rank)
    dense = merged.to_dense().float()
    ref_slice = replica_ref[table.row_start : table.row_start + local_rows].cpu()
    mag_slice = magnitude[table.row_start : table.row_start + local_rows].cpu()
    _check(
        tuple(dense.shape) == tuple(ref_slice.shape),
        f"replica merge: grad shape {tuple(dense.shape)} != reference {tuple(ref_slice.shape)}",
        rank,
    )
    _check(
        _within_bf16_noise(dense, ref_slice, mag_slice),
        _mismatch_report("replica merge: grad", dense, ref_slice, mag_slice),
        rank,
    )


def phase_elastic_buffer(rank, device):
    """C. the CANN ElasticBuffer backend: same parity through engram_fetch."""
    try:
        import cann_ops_transformer  # noqa: F401
    except ImportError:
        print(f"[rank {rank}] SKIP: cann_ops_transformer unavailable", flush=True)
        return

    mesh = init_device_mesh(device, (1, 1, 8), mesh_dim_names=("vdp", "vfsdp", "vp"))
    vp_mesh = mesh["vp"]
    vp_rank = dist.get_rank(vp_mesh.get_group())

    torch.manual_seed(SEED)
    table = HostOffloadEngram(LOGICAL, DIM, layer_id=3)
    table.shard_(vp_mesh)
    _run_parity_phase(table, vp_mesh, vp_rank, rank, device)
    table.clear_sparse_gradient()
    table.requires_grad_(False)
    ids = _boundary_ids(vp_mesh.size(), table.local_rows, LOGICAL, device)
    rows = table(ids)
    _check(not rows.requires_grad, "frozen ElasticBuffer lookup tracks gradients", rank)
    _check(torch.equal(rows, _full_reference(table, vp_mesh, device)[ids]), "frozen lookup mismatch", rank)


def phase_elastic_buffer_vp1(rank, device):
    """D. degenerate vp=1: host_offload keeps working; ElasticBuffer fails fast.

    Every rank holds the full table. The pure-torch backend must stay
    usable, while the CANN ElasticBuffer runtime needs >=2 ranks per
    domain (HCCL_MIN_RANK_SIZE), so it must surface a clear error instead
    of a vendor RuntimeError deep inside the storage write path.
    """
    mesh = init_device_mesh(device, (8, 1, 1), mesh_dim_names=("vdp", "vfsdp", "vp"))
    vp_mesh = mesh["vp"]

    torch.manual_seed(SEED)
    table = TorchHostOffloadEngram(LOGICAL, DIM, layer_id=4, pin_memory=False)
    table.shard_(vp_mesh)
    _check(
        table.local_rows == table.num_embeddings,
        f"vp=1 local_rows {table.local_rows} != full table {table.num_embeddings}",
        rank,
    )
    ids = torch.randint(0, LOGICAL, (BATCH, SEQ), device=device)
    grad_out = torch.randn(BATCH, SEQ, DIM, dtype=torch.float32, device=device)
    fetched = table(ids)
    (fetched * grad_out).sum().backward()
    _check(
        table.pending_sparse_grad() is not None,
        "vp=1 pending sparse gradient missing after backward",
        rank,
    )

    elastic = HostOffloadEngram(LOGICAL, DIM, layer_id=5)
    try:
        elastic.shard_(vp_mesh)
        _check(False, "vp=1 ElasticBuffer init must fail fast", rank)
    except ValueError as error:
        _check(
            "HCCL_MIN_RANK_SIZE" in str(error),
            f"vp=1 ElasticBuffer error is not the guarded message: {error}",
            rank,
        )


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 8:
        print(f"launch with exactly 8 ranks (got {world})", flush=True)
        sys.exit(2)

    from fsdp_turbo.utils.device import get_accelerator_name, set_accelerator_compatible

    backend = set_accelerator_compatible()
    device = get_accelerator_name()
    dist.init_process_group(backend=f"cpu:gloo,{device}:{backend}")
    if device == "npu":
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    phase_pure_vp(rank, device)
    phase_replica_merge(rank, device)
    phase_elastic_buffer(rank, device)
    phase_elastic_buffer_vp1(rank, device)

    failure_count = torch.tensor([len(_FAILURES)], dtype=torch.int64, device=device)
    dist.all_reduce(failure_count, op=dist.ReduceOp.SUM)
    if failure_count.item() > 0:
        if rank == 0:
            print(f"FAILED: {failure_count.item()} check failure(s) across ranks", flush=True)
        dist.destroy_process_group()
        sys.exit(1)

    if rank == 0:
        print(
            f"PASS: Engram VP routing correct (torch + elastic buffer, world={world}, "
            f"logical={LOGICAL}, dim={DIM}, device={device})",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
