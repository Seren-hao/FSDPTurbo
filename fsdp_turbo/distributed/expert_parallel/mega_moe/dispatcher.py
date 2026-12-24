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

"""Validate MegaMoE layouts, build one runtime per EP group and bind model layers."""

from __future__ import annotations

import logging
import math
import socket
from functools import partial
from ipaddress import IPv4Address
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import torch

from fsdp_turbo.ops import registry
from fsdp_turbo.utils.env import get_master_addr
from fsdp_turbo.utils.log import print_rank

from .runtime import EagerMegaMoeRuntime, MegaMoeLayerSpec, NpuMegaMoeRuntime, _checked_layer

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.distributed import ProcessGroup

    from fsdp_turbo.fsdp_turbo_config import EPPlanConfig

    from .runtime import MegaMoeRuntime, SharedExpertCallback

logger = logging.getLogger(__name__)
MAX_TOKENS_PER_RANK = 16384


def prepare_mega_moe(
    modules: torch.nn.Module,
    ep_modules: list[torch.nn.Module],
    ep_group: ProcessGroup,
    plan: EPPlanConfig,
    *,
    device_type: str,
) -> None:
    """Validate unsharded experts and attach one shared runtime to the model.

    All EP ranks must supply the same layer order used by init_mega_moe_layer.
    """
    ep_size = torch.distributed.get_world_size(ep_group)
    parents = {child: parent for parent in modules.modules() for child in parent.children()}
    specs = tuple(
        _get_mega_moe_layer_spec(module, parents.get(module, module), ep_size, plan.fixed_router)
        for module in ep_modules
    )
    modules._mega_moe_runtime = create_mega_moe_runtime(
        specs,
        ep_group,
        device_type=device_type,
        endpoint=plan.mega_moe_endpoint,
        redispatch=plan.mega_moe_redispatch,
    )


def init_mega_moe_layer(model: torch.nn.Module, module: torch.nn.Module, layer: int) -> None:
    """Bind an unsharded expert module at its zero-based index in the prepared model."""
    # DeepEP consumes global IDs directly, without a per-rank remapping table.
    module.num_global_experts = module.gate_up_proj.shape[0]
    module.expert_ids_per_ep_rank = None
    module._mega_moe_forward = partial(run_mega_moe, model._mega_moe_runtime, layer)


def _get_mega_moe_activation(module):
    """Map the expert activation to the BF16 kernel's FFN selection and payload.

    SiLU maps to the kernel's SwiGLU family with the module's optional hard
    clamp limit; a SituAndMul-style module (duck typed, models stay a leaf
    dependency) maps to SiTU-GLU with its softcap betas, where a falsy
    linear_beta keeps the up branch linear.
    """
    act_fn = getattr(module, 'act_fn', None)
    if act_fn is torch.nn.functional.silu:
        return 'swiglu', float(getattr(module, 'limit', None) or 0.0) or None
    if type(act_fn).__name__ == 'SituAndMul':
        beta_gate = float(getattr(act_fn, 'beta', 0.0))
        beta_up = float(getattr(act_fn, 'linear_beta', None) or 0.0)
        if not math.isfinite(beta_gate) or beta_gate <= 0 or not math.isfinite(beta_up) or beta_up < 0:
            raise ValueError('MegaMoE SiTU-GLU requires a positive beta and a non-negative linear_beta.')
        return 'situglu', (beta_gate, beta_up)
    raise ValueError('MegaMOE requires SiLU/SwiGLU or SiTU-GLU (SituAndMul) expert activation.')


def _get_mega_moe_layer_spec(module, parent, ep_size, fixed_router):
    config = getattr(module, 'config', None)
    if getattr(module, '_quant_config', None) is not None or callable(getattr(config, 'get_key_dtype', None)):
        raise ValueError('MegaMOE cannot replace a quantized expert forward with BF16 computation.')  # noqa: TRY004
    weight_names = {'gate_up_proj', 'down_proj'}
    parameters = {name for name, _ in module.named_parameters()}
    if parameters != weight_names:
        raise ValueError('MegaMOE requires packed gate_up_proj/down_proj experts.')
    for name in weight_names:
        weight = getattr(module, name)
        if weight.ndim != 3:
            raise ValueError(f'MegaMoE requires 3D {name} weights; got shape {tuple(weight.shape)}.')
    experts, gate_up_rows, gate_up_cols = module.gate_up_proj.shape
    down_shape = tuple(module.down_proj.shape)
    if gate_up_rows % 2 == 0 and down_shape == (experts, gate_up_cols, gate_up_rows // 2):
        # Canonical pack gate_up=[E, 2I, H], down=[E, H, I].
        k_major = False
        hidden, intermediate = gate_up_cols, gate_up_rows // 2
    elif gate_up_cols % 2 == 0 and down_shape == (experts, gate_up_cols // 2, gate_up_rows):
        # Transposed expert packs (e.g. Kimi); the kernel consumes canonical weights.
        k_major = True
        hidden, intermediate = gate_up_rows, gate_up_cols // 2
    else:
        raise ValueError('MegaMOE expert layout or dimensions are outside the BF16 kernel contract.')
    if experts % ep_size:
        raise ValueError(f'MegaMOE expert count {experts} must be divisible by the EP size {ep_size}.')
    activation, betas = _get_mega_moe_activation(module)
    return MegaMoeLayerSpec(
        hidden,
        intermediate,
        experts // ep_size,
        MAX_TOKENS_PER_RANK,
        _get_mega_moe_topk(module, parent),
        activation=activation,
        act_betas=betas,
        fixed_router=fixed_router,
        k_major_weights=k_major,
    )


def _get_mega_moe_topk(module, parent):
    # Read each layer's existing router metadata before allocating the shared window.
    for owner in (
        getattr(parent, "gate", None),
        getattr(parent, "router", None),
        parent,
        module,
    ):
        for name in ("topk", "top_k", "n_activated_experts"):
            topk = getattr(owner, name, None)
            if topk is not None:
                if isinstance(topk, bool) or not isinstance(topk, int) or not 0 < topk <= module.gate_up_proj.shape[0]:
                    raise ValueError("MegaMOE model top-k must be a positive integer no larger than the expert count.")
                return topk
    raise ValueError("MegaMOE cannot determine top-k from the expert module, its MoE block or router.")


def mega_moe_experts_forward_fn(
    hidden: torch.Tensor,
    indices: torch.Tensor,
    probabilities: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor],
    *_routing: object,
    expert_module: torch.nn.Module,
    shared_expert: SharedExpertCallback | None = None,
    dispatch_overlap: SharedExpertCallback | None = None,
    combine_overlap: Callable[[], None] | None = None,
    forward_kwargs: dict[str, object] | None = None,
    **_options: object,
) -> torch.Tensor:
    """Run the fused layer and return its FP32 contribution.

    Supply either shared_expert or dispatch_overlap for the full shared branch.
    A combine hook, a non-null token mask or extra forward options are unsupported.
    """
    if shared_expert is not None and dispatch_overlap is not None:
        raise ValueError("Pass only one of shared_expert or dispatch_overlap to MegaMoE.")
    if combine_overlap is not None or (forward_kwargs and forward_kwargs != {"seq_mask": None}):
        raise ValueError("MegaMoE does not support combine_overlap, token masks or extra forward arguments.")
    shared = shared_expert if shared_expert is not None else dispatch_overlap
    output, _ = expert_module._mega_moe_forward(hidden, indices, probabilities, *weights, shared_expert=shared)
    return output.float()


def run_mega_moe(
    runtime: MegaMoeRuntime,
    layer: int,
    hidden: torch.Tensor,
    indices: torch.Tensor,
    probabilities: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    *,
    shared_expert: SharedExpertCallback | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one registered layer in BF16 with independent, differentiable FSDP weight snapshots.

    Pass token features [M,H], distinct global IDs and probabilities [M,K], and
    local Gate/Up [E,2I,H] and Down [E,H,I] weights. Returns routed output
    [M,H] and int32 counts [E]. The caller adds the optional shared expert's
    output. All ranks use the same EP call order. NPU supports first
    derivatives only.
    """
    spec = _checked_layer(runtime, layer, hidden.shape[0], indices)
    if spec.k_major_weights:
        # Transposed expert packs (e.g. Kimi) become canonical in the single
        # BF16 snapshot copy below, keeping gradients on the source weights.
        gate_up, down = gate_up.transpose(1, 2), down.transpose(1, 2)
    return runtime.forward(
        layer,
        hidden.to(torch.bfloat16).contiguous(),
        indices.to(torch.int32).contiguous(),
        probabilities.to(torch.bfloat16).contiguous(),
        # BF16 casts can alias FSDP storage; each graph needs its own weights.
        gate_up.to(dtype=torch.bfloat16, copy=True, memory_format=torch.contiguous_format),
        down.to(dtype=torch.bfloat16, copy=True, memory_format=torch.contiguous_format),
        shared_expert=shared_expert,
    )


def create_mega_moe_runtime(
    specs: tuple[MegaMoeLayerSpec, ...],
    group: ProcessGroup | None,
    *,
    device_type: str,
    endpoint: str,
    redispatch: bool = False,
) -> MegaMoeRuntime:
    """Select an EP layout before allocating communication resources.

    Pass a CPU or NPU device and a TCP bootstrap endpoint (IPv4 or auto).
    Apply explicit backend choices with set_ops_backend_config before EP setup.
    Keep them unchanged until close. Operator dispatch and fallback stay with dispatch_op.
    All NPU ranks must supply their group and call in the same order. AscendC
    creates the buffer on first use and requires fixed, equal token counts.
    With Redispatch, exclude routed experts from checkpointing. Replaying
    their forward during backward raises RuntimeError before communication.
    Eager uses ordinary autograd. Finish backward and close the runtime
    collectively before destroying the group.
    """
    if not isinstance(redispatch, bool):
        raise TypeError("MegaMoE redispatch must be boolean.")
    if device_type not in ('cpu', 'npu'):
        raise ValueError('MegaMOE supports a CPU reference and Ascend950 NPU execution only.')
    if not specs:
        raise ValueError('MegaMoE requires at least one layer spec.')
    for spec in specs:
        for name in ('hidden_size', 'intermediate_size', 'local_experts', 'max_tokens', 'topk'):
            value = getattr(spec, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'MegaMoE layer {name} must be a positive integer.')
        if spec.activation == 'situglu':
            betas = spec.act_betas
            if (
                not isinstance(betas, tuple)
                or len(betas) != 2
                or any(
                    isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    for value in betas
                )
                or betas[0] <= 0
                or betas[1] < 0
            ):
                raise ValueError(
                    'MegaMoE SiTU-GLU requires act_betas as a (beta_gate, beta_up) tuple '
                    'with beta_gate > 0 and beta_up >= 0.'
                )
        elif spec.activation == 'swiglu':
            if spec.act_betas is not None and (
                isinstance(spec.act_betas, bool)
                or not isinstance(spec.act_betas, (int, float))
                or not math.isfinite(spec.act_betas)
                or spec.act_betas < 0
            ):
                raise ValueError('MegaMoE SwiGLU act_betas must be None or a finite non-negative clamp limit.')
        else:
            raise ValueError("MegaMoE requires activation 'swiglu' or 'situglu'.")
        if not isinstance(spec.fixed_router, bool):
            raise ValueError('MegaMoE fixed_router must be boolean.')  # noqa: TRY004 - config errors use ValueError
    if max(spec.max_tokens for spec in specs) > MAX_TOKENS_PER_RANK:
        raise ValueError(f'MegaMoE requires max_tokens <= {MAX_TOKENS_PER_RANK}.')
    validate_mega_moe_endpoint(endpoint)
    if device_type == 'npu' and group is None:
        raise ValueError('MegaMoE NPU execution requires an explicit EP group.')
    # Read the live selection: set_ops_backend_config replaces the configuration object.
    backend = getattr(registry._OPS_BACKEND_CONFIG, "mega_moe", None)
    if device_type == "cpu" or backend == "eager":
        return EagerMegaMoeRuntime(specs, group)
    _validate_bf16_layout(specs, torch.distributed.get_world_size(group))
    return NpuMegaMoeRuntime(specs, group, _resolve_endpoint(group, endpoint), redispatch=redispatch)


def _validate_bf16_layout(specs: tuple[MegaMoeLayerSpec, ...], ep_size: int) -> None:
    layouts = {(s.hidden_size, s.intermediate_size, s.local_experts, s.topk, s.activation) for s in specs}
    if len(layouts) != 1:
        raise ValueError('MegaMoE BF16 requires the same expert layout in all layers.')
    validate_mega_moe_ep_size(ep_size)
    hidden, intermediate, local_experts, topk, _activation = layouts.pop()
    experts = local_experts * ep_size
    valid = (
        hidden % 256 == 0,
        intermediate % 256 == 0,
        local_experts <= 32,
        experts <= 2048,
        topk <= min(32, experts),
        256 <= hidden <= 131072,
        256 <= intermediate <= 131072,
    )
    if not all(valid):
        raise ValueError('MegaMoE layer dimensions are outside the BF16 kernel contract.')


def validate_mega_moe_ep_size(ep_size: int) -> None:
    """Check the BF16 expert-parallel group size before resource creation."""
    if not 2 <= ep_size <= 1024:
        raise ValueError('MegaMOE requires EP size 2..1024.')


def validate_mega_moe_endpoint(endpoint: str) -> None:
    """Validate a TCP IPv4/auto bootstrap address before resource initialization."""
    if not isinstance(endpoint, str):
        raise ValueError('MegaMoE bootstrap endpoint must be tcp://<IPv4 or auto>:<port>.')  # noqa: TRY004
    try:
        address = urlsplit(endpoint)
        port = address.port
    except ValueError as error:
        raise ValueError('MegaMoE bootstrap endpoint is invalid.') from error
    if (
        address.scheme != 'tcp'
        or not address.hostname
        or port is None
        or port < 1024
        or any((address.path, address.query, address.fragment, address.username, address.password))
    ):
        raise ValueError('MegaMoE bootstrap endpoint must be tcp://<IPv4 or auto>:<port> with port >= 1024.')
    if address.hostname != 'auto':
        try:
            IPv4Address(address.hostname)
        except ValueError as error:
            raise ValueError('MegaMoE bootstrap endpoint host must be an IPv4 address or auto.') from error


def _resolve_endpoint(group: ProcessGroup, endpoint: str) -> str:
    """Resolve the EP root's IPv4 and offset bootstrap port through its trusted group.
    Routing metadata is collective; it neither reserves the port nor sends UDP packets.
    """
    address = urlsplit(endpoint)
    multiple_groups = torch.distributed.get_world_size(group) < torch.distributed.get_world_size()
    root_rank = torch.distributed.get_process_group_ranks(group)[0]
    port = address.port
    if multiple_groups or address.hostname == "auto":
        port += root_rank
    if port > 65535:
        raise ValueError("MegaMOE bootstrap base port plus EP root rank exceeds 65535.")
    if address.hostname != "auto":
        return f"tcp://{address.hostname}:{port}"
    host_and_error = [None, None]
    if torch.distributed.get_rank(group) == 0:
        try:
            master_addr = get_master_addr()
            if master_addr is None:
                host_and_error[0] = socket.gethostbyname(socket.gethostname())
            else:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                    route.connect((master_addr, 1))
                    host_and_error[0] = route.getsockname()[0]
        except OSError as error:
            host_and_error[1] = str(error)
    torch.distributed.broadcast_object_list(host_and_error, src=root_rank, group=group)
    if host_and_error[1] is not None:
        raise RuntimeError(f"MegaMOE EP root host resolution failed: {host_and_error[1]}")
    resolved = f"tcp://{host_and_error[0]}:{port}"
    print_rank(
        logger.info,
        f"MegaMOE SHMEM endpoint: {resolved} (EP root rank {root_rank}).",
        ranks=root_rank,
    )
    return resolved
