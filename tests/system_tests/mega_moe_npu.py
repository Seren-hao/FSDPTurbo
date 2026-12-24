# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare MegaMoE to an independent FP32 reference using torchrun.

Run the EP matrix with --matrix --routing both --output ep.json on 2+ NPUs.
For real FSDP snapshots, use --fsdp custom or --fsdp native on an even number
of NPUs (4+). Run each FSDP configuration in its own torchrun process.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from fsdp_turbo.utils.device import set_accelerator_compatible
from fsdp_turbo.utils.env import get_local_rank
from fsdp_turbo.utils.log import print_rank

if TYPE_CHECKING:
    from fsdp_turbo.distributed.expert_parallel.mega_moe import MegaMoeRuntime

logger = logging.getLogger(__name__)


def _reference(
    world_size: int,
    fixed_router: bool = False,
    shared_overlap: bool = False,
    *,
    microbatch: int = 0,
    activation: str = 'swiglu',
    act_betas: tuple[float, float] | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor], torch.Tensor]:
    generator = torch.Generator().manual_seed(371)
    tokens, hidden_size, intermediate_size, local_experts, topk = 16, 256, 256, 2, 2
    experts = world_size * local_experts
    hidden = torch.randn(world_size * tokens, hidden_size, generator=generator).bfloat16().float().requires_grad_()
    ids = torch.rand(world_size * tokens, experts, generator=generator).topk(topk, dim=-1).indices
    if fixed_router:
        local_ids = (torch.arange(tokens)[:, None] + torch.arange(topk)[None, :]) % experts
        ids = local_ids.repeat(world_size, 1)
    probabilities = torch.rand(world_size * tokens, topk, generator=generator).bfloat16().float().requires_grad_()
    gate_up = torch.randn(experts, 2 * intermediate_size, hidden_size, generator=generator) / 16
    gate_up = gate_up.bfloat16().float().requires_grad_()
    down = torch.randn(experts, hidden_size, intermediate_size, generator=generator) / 16
    down = down.bfloat16().float().requires_grad_()
    gradient = torch.randn(world_size * tokens, hidden_size, generator=generator).bfloat16().float()
    if microbatch:
        input_generator = torch.Generator().manual_seed(371 + microbatch)
        hidden = torch.randn(hidden.shape, generator=input_generator).bfloat16().float().requires_grad_()
        probabilities = torch.rand(probabilities.shape, generator=input_generator).bfloat16().float().requires_grad_()
        gradient = torch.randn(gradient.shape, generator=input_generator).bfloat16().float()
        if not fixed_router:
            ids = torch.rand(world_size * tokens, experts, generator=input_generator).topk(topk, dim=-1).indices
    output = hidden * 0
    for expert in range(experts):
        rows, slots = torch.where(ids == expert)
        gate, up = functional.linear(hidden[rows], gate_up[expert]).chunk(2, dim=-1)
        if activation == 'situglu':
            beta_gate, beta_up = act_betas
            gate = beta_gate * torch.tanh(gate / beta_gate) * torch.sigmoid(gate)
            if beta_up:
                up = beta_up * torch.tanh(up / beta_up)
            intermediate = gate * up * probabilities[rows, slots, None]
        else:
            intermediate = functional.silu(gate) * up * probabilities[rows, slots, None]
        output = output.index_add(0, rows, functional.linear(intermediate, down[expert]))
    data = [hidden, ids, probabilities, gate_up, down]
    variables = [hidden, probabilities, gate_up, down]
    if shared_overlap:
        shared_up = (
            (torch.randn(world_size, 2 * intermediate_size, hidden_size, generator=generator) / 16)
            .bfloat16()
            .float()
            .requires_grad_()
        )
        shared_down = (
            (torch.randn(world_size, hidden_size, intermediate_size, generator=generator) / 16)
            .bfloat16()
            .float()
            .requires_grad_()
        )
        shared_parts = []
        for rank in range(world_size):
            states = hidden[rank * tokens : (rank + 1) * tokens]
            gate, up = functional.linear(states, shared_up[rank]).chunk(2, dim=-1)
            shared_parts.append(functional.linear(functional.silu(gate) * up, shared_down[rank]))
        output = output + torch.cat(shared_parts)
        data.extend([shared_up, shared_down])
        variables.extend([shared_up, shared_down])
    gradients = torch.autograd.grad((output * gradient).sum(), variables)
    return data, output.detach(), list(gradients), gradient


def _error(actual: torch.Tensor, expected: torch.Tensor, tolerance: float, absolute: float) -> dict[str, float | bool]:
    difference = actual.detach().float().cpu() - expected.detach().float().cpu()
    maximum = difference.abs().max().item()
    relative = difference.norm().item() / max(expected.float().norm().item(), 1e-12)
    return {'relative_l2': relative, 'max_abs': maximum, 'passed': relative <= tolerance or maximum <= absolute}


def _forward(runtime, ids, hidden, probabilities, gate_up, down, *shared_weights):
    from fsdp_turbo.distributed.expert_parallel.mega_moe import run_mega_moe

    shared = None

    def shared_forward(states, shared_up, shared_down):
        gate, up = functional.linear(states, shared_up).float().chunk(2, dim=-1)
        return functional.linear((functional.silu(gate) * up).to(states.dtype), shared_down)

    def compute_shared(transform=None):
        nonlocal shared
        states = hidden if transform is None else transform(hidden)
        shared = checkpoint(shared_forward, states, *shared_weights, use_reentrant=False)
        return shared

    result, counts = run_mega_moe(
        runtime, 0, hidden, ids, probabilities, gate_up, down, shared_expert=compute_shared if shared_weights else None
    )
    if shared_weights:
        result = (result.float() + shared.float()).to(hidden.dtype)
    return result, counts


def _run_case(
    runtime: MegaMoeRuntime,
    data: list[torch.Tensor],
    expected: torch.Tensor,
    gradients: list[torch.Tensor],
    gradient: torch.Tensor,
    mode: str,
    tolerance: float,
    absolute: float,
) -> dict[str, object]:
    rank = dist.get_rank()
    device = torch.accelerator.current_accelerator()
    token_slice = slice(rank * 16, (rank + 1) * 16)
    expert_slice = slice(rank * 2, (rank + 1) * 2)
    slices = [token_slice, token_slice, expert_slice, expert_slice]
    if len(data) > 5:
        slices.extend([rank, rank])
    target_grads = [value[part] for value, part in zip(gradients, slices)]
    counts = torch.bincount(data[1].reshape(-1), minlength=dist.get_world_size() * 2)[expert_slice].int()
    inputs, outputs = [], []
    for _ in range(2 if mode == 'queued' else 1):
        values = [data[0][token_slice], data[2][token_slice], data[3][expert_slice], data[4][expert_slice]]
        if len(data) > 5:
            values.extend([data[5][rank], data[6][rank]])
        values = [value.detach().to(device, dtype=torch.bfloat16).clone().requires_grad_() for value in values]
        ids = data[1][token_slice].to(device, dtype=torch.int32)

        forward = partial(_forward, runtime, ids)
        result, received = (
            checkpoint(forward, *values, use_reentrant=False) if mode == 'recompute' else forward(*values)
        )
        if not torch.equal(received.cpu(), counts):
            raise AssertionError(f'rank {rank}: expert counts differ')
        inputs.extend(values)
        outputs.append(result)
    local_gradient = gradient[token_slice].to(device)
    loss = sum((output.float() * local_gradient).sum() for output in outputs)
    actual_grads = torch.autograd.grad(loss, inputs)
    errors = {}
    for index, output in enumerate(outputs):
        errors[f'output_{index}'] = _error(output, expected[token_slice], tolerance, absolute)
    names = ('dX', 'dP', 'dW1', 'dW2', 'dSharedW1', 'dSharedW2')[: len(target_grads)]
    for index, actual in enumerate(actual_grads):
        batch, variable = divmod(index, len(target_grads))
        errors[f'{names[variable]}_{batch}'] = _error(actual, target_grads[variable], tolerance, absolute)
    return {'mode': mode, 'errors': errors, 'passed': all(item['passed'] for item in errors.values())}


class _Experts(nn.Module):
    def __init__(self, runtime, reference_data, mesh):
        super().__init__()
        self.runtime = runtime
        self.storages = []
        device = torch.accelerator.current_accelerator()
        self.gate_up = nn.Parameter(
            distribute_tensor(reference_data[3].detach().to(device).bfloat16(), mesh, [Shard(0)])
        )
        self.down = nn.Parameter(distribute_tensor(reference_data[4].detach().to(device).bfloat16(), mesh, [Shard(0)]))

    def forward(self, values):
        hidden, probabilities, ids, *shared_weights = values
        gate_up, down = self.gate_up.to_local(), self.down.to_local()
        self.storages.extend([gate_up.untyped_storage(), down.untyped_storage()])
        return _forward(self.runtime, ids, hidden, probabilities, gate_up, down, *shared_weights)[0]


def _forward_model(model, ids, *arguments):
    return model((arguments[0], arguments[1], ids, *arguments[2:]))


def _run_fsdp_case(model, mesh, references, mode, tolerance, absolute):
    ep_rank = mesh['ep'].get_local_rank()
    fsdp_rank = mesh['efsdp'].get_local_rank()
    token_slice = slice(ep_rank * 16, (ep_rank + 1) * 16)
    expert_slice = slice(ep_rank * 2, (ep_rank + 1) * 2)
    device = torch.accelerator.current_accelerator()
    experts = model[0]
    model.zero_grad(set_to_none=True)
    experts.storages.clear()
    outputs, inputs = [], []
    for reference_data, expected, gradients, gradient in references:
        values = [reference_data[0][token_slice], reference_data[2][token_slice]]
        if len(reference_data) > 5:
            values.extend([reference_data[5][ep_rank], reference_data[6][ep_rank]])
        values = [value.detach().to(device).bfloat16().clone().requires_grad_() for value in values]
        ids = reference_data[1][token_slice].to(device, dtype=torch.int32)

        forward = partial(_forward_model, model, ids)
        output = checkpoint(forward, *values, use_reentrant=False) if mode == 'recompute' else forward(*values)
        for parameter in experts.parameters():
            if parameter.to_local().numel() != parameter.numel() // dist.get_world_size():
                raise AssertionError('Expert parameters were not resharded after forward')
        if any(storage.nbytes() for storage in experts.storages):
            raise AssertionError('FSDP gathered parameter storage was retained after forward')
        inputs.append(values)
        outputs.append(output)
    sum(
        (output.float() * reference[3][token_slice].to(device)).sum() for output, reference in zip(outputs, references)
    ).backward()
    errors = {}
    names = ['dX', 'dP', 'dSharedW1', 'dSharedW2']
    for batch, (output, values, reference) in enumerate(zip(outputs, inputs, references)):
        reference_data, expected, gradients, _ = reference
        targets = [gradients[0][token_slice], gradients[1][token_slice]]
        if len(reference_data) > 5:
            targets.extend([gradients[4][ep_rank], gradients[5][ep_rank]])
        errors[f'output_{batch}'] = _error(output, expected[token_slice], tolerance, absolute)
        for name, value, target in zip(names, values, targets):
            errors[f'{name}_{batch}'] = _error(value.grad, target, tolerance, absolute)
    for index, (name, parameter) in enumerate(zip(('dW1', 'dW2'), experts.parameters())):
        target = sum(reference[2][index + 2][expert_slice].chunk(2, dim=1)[fsdp_rank] for reference in references)
        errors[name] = _error(parameter.grad.to_local(), target, tolerance, absolute)
    return {
        'mode': mode,
        'gathered_storage_released': True,
        'errors': errors,
        'passed': all(item['passed'] for item in errors.values()),
    }


def _validate(args, mesh, redispatch, shared_overlap, fixed_router):
    from fsdp_turbo.distributed.expert_parallel.mega_moe import MegaMoeLayerSpec, create_mega_moe_runtime

    group = mesh['ep'].get_group() if mesh is not None else dist.group.WORLD
    size = dist.get_world_size(group)
    betas = (4.0, 25.0) if args.activation == 'situglu' else None
    reference = _reference(size, fixed_router, shared_overlap, activation=args.activation, act_betas=betas)
    modes = ('sequential', 'queued') if redispatch else ('sequential', 'queued', 'recompute')
    records = []
    for cycle in range(1 if mesh is not None else 2):
        runtime = create_mega_moe_runtime(
            (
                MegaMoeLayerSpec(
                    256, 256, 2, 16, 2, fixed_router=fixed_router, activation=args.activation, act_betas=betas
                ),
            ),
            group,
            device_type='npu',
            endpoint=args.endpoint,
            redispatch=redispatch,
        )
        if mesh is not None:
            from fsdp_turbo.distributed.fine_grained_fully_shard import get_fsdp_strategy

            fully_shard = get_fsdp_strategy(args.fsdp).get_fully_shard_fn()
            experts = _Experts(runtime, reference[0], mesh['ep'])
            fully_shard(experts, mesh=mesh['efsdp'], shard_placement_fn=lambda _: Shard(1))
            model = nn.Sequential(experts)
            fully_shard(model, mesh=mesh['efsdp'])
        for mode in modes:
            if mesh is None:
                result = _run_case(runtime, *reference, mode, args.relative_l2, args.absolute)
            else:
                references = [reference]
                if mode == 'queued':
                    references.append(
                        _reference(
                            size,
                            fixed_router,
                            shared_overlap,
                            microbatch=1,
                            activation=args.activation,
                            act_betas=betas,
                        )
                    )
                result = _run_fsdp_case(model, mesh, references, mode, args.relative_l2, args.absolute)
            records.append(
                {
                    'redispatch': redispatch,
                    'shared_overlap': shared_overlap,
                    'fixed_router': fixed_router,
                    'activation': args.activation,
                    'cycle': cycle,
                    **result,
                }
            )
        runtime.close()
        if mesh is None:
            runtime.close()  # Exercise idempotent close before recreating the buffer.
    return records


def main() -> None:
    """Validate FP32-reference numerics, queued graphs, recompute and close/rebuild."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='tcp://auto:29801')
    parser.add_argument('--fsdp', choices=('custom', 'native'), help='Validate one EP x FSDP configuration')
    parser.add_argument('--relative-l2', type=float, default=0.02)
    parser.add_argument('--absolute', type=float, default=1e-4)
    parser.add_argument(
        '--redispatch', action='store_true', help='Rebuild BF16 dispatch at backward without full replay'
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--routing', choices=['dynamic', 'fixed', 'both'], default='dynamic')
    parser.add_argument('--activation', choices=['swiglu', 'situglu'], default='swiglu')
    parser.add_argument('--shared-overlap', action='store_true')
    parser.add_argument('--matrix', action='store_true', help='Test all redispatch/shared-overlap combinations')
    args = parser.parse_args()
    if args.relative_l2 <= 0 or args.absolute < 0:
        parser.error('numerical tolerances must be positive (absolute may be zero)')
    if args.fsdp and (args.matrix or args.routing == 'both'):
        parser.error('use one FSDP configuration per torchrun process')
    logging.basicConfig(level=logging.INFO)
    backend = set_accelerator_compatible()
    if backend != 'hccl' or get_local_rank() < 0:
        parser.error('launch through torchrun on at least two Ascend NPUs')
    torch.accelerator.set_device_index(get_local_rank())
    dist.init_process_group('hccl')
    size = dist.get_world_size()
    if size < 2 or (args.fsdp and (size < 4 or size % 2)):
        raise ValueError('Use at least 2 EP ranks, with an even world size of at least 4 for FSDP.')
    mesh = None
    if args.fsdp:
        mesh = init_device_mesh(
            torch.accelerator.current_accelerator().type, (2, size // 2), mesh_dim_names=('efsdp', 'ep')
        )
    records = []
    routing_modes = [False, True] if args.routing == 'both' else [args.routing == 'fixed']
    combinations = (
        itertools.product((False, True), repeat=2) if args.matrix else [(args.redispatch, args.shared_overlap)]
    )
    for redispatch, shared_overlap in combinations:
        for fixed_router in routing_modes:
            records.extend(_validate(args, mesh, redispatch, shared_overlap, fixed_router))
    if mesh is not None:
        dist.barrier()
    summary = {
        'rank': dist.get_rank(),
        'records': records,
        'criteria': {'relative_l2': args.relative_l2, 'absolute': args.absolute},
        'peak_allocated_bytes': torch.accelerator.max_memory_allocated(),
        'peak_reserved_bytes': torch.accelerator.max_memory_reserved(),
    }
    if args.fsdp:
        summary['implementation'] = args.fsdp
    peers = [None] * size
    dist.all_gather_object(peers, summary)
    passed = all(record['passed'] for peer in peers for record in peer['records'])
    if dist.get_rank() == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'passed': passed, 'ranks': peers}, indent=2) + '\n', encoding='utf-8')
    print_rank(logger.info, f'MegaMoE device validation passed={passed}; report={args.output}')
    dist.destroy_process_group()
    if not passed:
        raise AssertionError('MegaMoE numerical comparison exceeded the configured tolerance')


if __name__ == '__main__':
    main()
