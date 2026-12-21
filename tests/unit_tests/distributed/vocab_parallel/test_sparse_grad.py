"""CPU checks for host vocabulary gradients and optimizer updates."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from fsdp_turbo.distributed.vocab_parallel import vocab_parallelize_modules
from fsdp_turbo.distributed.vocab_parallel.vocab_sparse_grad import VocabRowGrad
from fsdp_turbo.fsdp_turbo_config import OptimizerConfig, VPPlanConfig
from fsdp_turbo.training import clip_grads
from fsdp_turbo.training.factories.optimizer_factory import create_optimizer


@pytest.mark.parametrize("device_merge,device_sort", [(True, False), (False, False), (False, True)])
def test_microbatch_merge_and_clip(device_merge: bool, device_sort: bool) -> None:
    """Preserve repeated rows, cached clipping and subsequent accumulation."""
    ledger = VocabRowGrad(torch.Size((7, 2)), None, device_merge, False, device_sort=device_sort)
    ledger.add(torch.tensor([4, 1, 4]), torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    ledger.add(torch.tensor([1, 6]), torch.tensor([[7.0, 8.0], [9.0, 10.0]]))
    if device_merge:
        assert not ledger._parts
    expected = torch.zeros(7, 2)
    expected[1], expected[4], expected[6] = (
        torch.tensor([10.0, 12.0]),
        torch.tensor([6.0, 8.0]),
        torch.tensor([9.0, 10.0]),
    )
    gradient = ledger.pending()
    torch.testing.assert_close(gradient.to_dense(), expected)
    gradient.values().mul_(0.5)
    torch.testing.assert_close(ledger.pending().to_dense(), expected * 0.5)
    ledger.add(torch.tensor([4]), torch.ones(1, 2))
    expected *= 0.5
    expected[4] += 1
    torch.testing.assert_close(ledger.pending().to_dense(), expected)
    ledger.clear()
    assert ledger.pending() is None
    ledger.add(torch.empty(0, dtype=torch.long), torch.empty(0, 2))
    assert ledger.pending()._nnz() == 0


@pytest.mark.parametrize("freeze_before_vp", [True, False])
def test_frozen_host_table(tmp_path: Path, freeze_before_vp: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A frozen table stays read-only while its downstream projection trains."""
    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("vp",))
        model = torch.nn.Module()
        initial = torch.tensor([[1.0, 0.0], [1.0, 4.0]])
        model.table = torch.nn.Embedding.from_pretrained(initial, freeze=freeze_before_vp)
        model.proj = torch.nn.Linear(2, 1, bias=False)
        plan = VPPlanConfig(apply_modules=["table"], host_by_cpu=True, prefetch=True)
        vocab_parallelize_modules(model, mesh, plan)
        weight = model.table.weight
        assert weight.requires_grad == (not freeze_before_vp)
        optimizer = create_optimizer(model, config=OptimizerConfig())
        if freeze_before_vp:
            assert all(p is not weight for group in optimizer.param_groups for p in group["params"])
        else:
            weight.requires_grad_(False)

        ids = torch.tensor([0, 0, 1])
        rows = model.table.vp_prefetch(ids)()
        assert not rows.requires_grad
        torch.testing.assert_close(rows, initial[ids])
        model.proj(rows).sum().backward()
        torch.testing.assert_close(model.proj.weight.grad, torch.tensor([[3.0, 4.0]]))
        assert weight.grad is None
        assert model.table._vp_row_grad.pending() is None
        if not freeze_before_vp:
            # Simulate rows accumulated just before the table was frozen.
            model.table._vp_row_grad.add(torch.tensor([1]), torch.ones(1, 2))
        monkeypatch.setattr(clip_grads, "_reduction_device", lambda: torch.device("cpu"))
        assert clip_grads.clip_grad_norm(model, max_norm=1.0) == pytest.approx(5.0)
        torch.testing.assert_close(model.proj.weight.grad, torch.tensor([[0.6, 0.8]]))
        optimizer.step()
        assert torch.equal(weight.to_local(), initial)
    finally:
        dist.destroy_process_group()
