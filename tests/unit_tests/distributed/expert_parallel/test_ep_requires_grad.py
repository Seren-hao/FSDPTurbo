"""CPU regression: expert sharding must preserve ``requires_grad`` per parameter.

The previous implementation rebuilt every sharded ``Parameter`` without
forwarding ``requires_grad``, so frozen expert weights silently became
trainable after ``distribute_expert_weight``.  A test built only from default
(trainable) parameters cannot catch that, hence the mixed frozen/trainable
expert below.
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from fsdp_turbo.distributed.expert_parallel.expert_parallel import distribute_expert_weight


class _TinyExpert(torch.nn.Module):
    """Two experts of two rows each: one frozen parameter and one trainable one.

    ``child`` exercises the recursive branch of ``distribute_expert_weight``.
    """

    def __init__(self):
        super().__init__()
        self.gate_up = torch.nn.Parameter(torch.arange(24, dtype=torch.float32).reshape(4, 2, 3), requires_grad=False)
        self.child = torch.nn.Module()
        self.child.down = torch.nn.Parameter(
            torch.arange(24, 48, dtype=torch.float32).reshape(4, 2, 3), requires_grad=True
        )


def _sharded_worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=40))
    try:
        ep_mesh = init_device_mesh('cpu', (2,), mesh_dim_names=('ep',))
        module = _TinyExpert()
        requires_grad = {name: param.requires_grad for name, param in module.named_parameters()}
        global_params = {name: param.detach().clone() for name, param in module.named_parameters()}
        assert requires_grad == {'gate_up': False, 'child.down': True}

        distribute_expert_weight('experts', module, ep_mesh)

        for name, param in module.named_parameters():
            assert isinstance(param, torch.nn.Parameter)
            assert isinstance(param.data, DTensor)
            assert param.requires_grad is requires_grad[name], f'{name} lost requires_grad after sharding'
            torch.testing.assert_close(param.to_local(), global_params[name][rank * 2 : (rank + 1) * 2])

        loss = sum((param.to_local() ** 2).sum() for param in module.parameters())
        loss.backward()

        for name, param in module.named_parameters():
            if requires_grad[name]:
                assert param.grad is not None, f'{name} did not receive a gradient'
                torch.testing.assert_close(param.grad.to_local(), 2 * param.to_local())
            else:
                assert param.grad is None, f'frozen {name} received a gradient'
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(120)
def test_distribute_expert_weight_preserves_requires_grad(tmp_path):
    """Sharding keeps mixed requires_grad and backprop only fills trainable grads."""
    mp.start_processes(
        _sharded_worker,
        args=((tmp_path / 'gloo_init').resolve().as_uri(),),
        nprocs=2,
        start_method='spawn',
    )
