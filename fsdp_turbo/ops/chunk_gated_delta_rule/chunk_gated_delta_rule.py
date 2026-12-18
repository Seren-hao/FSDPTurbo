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

"""Semantic interface for the chunked gated delta rule."""

from importlib import import_module

import torch

from fsdp_turbo.ops.registry import dispatch_op, get_ops_backend_config, import_optional_backend

import_module(".chunk_gated_delta_rule_eager", __package__)
import_optional_backend("chunk_gated_delta_rule", "ascendc")
import_optional_backend("chunk_gated_delta_rule", "triton")


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    head_first: bool = False,
    cp_context: object | None = None,
    *,
    qk_l2norm_mode: str = "fused",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute chunk GDN using OpsConfig.

    With Q/K normalization enabled, ``external`` keeps normalization outside
    the replayed core. It requires AscendC without fallback and is incompatible
    with KV-AllGather. The default ``fused`` keeps the existing backend behavior.
    """
    if qk_l2norm_mode not in ("fused", "external"):
        raise ValueError(f"Unknown GDN Q/K L2Norm mode: {qk_l2norm_mode!r}")
    if qk_l2norm_mode == "external":
        if cp_context is not None:
            raise ValueError("External Q/K L2Norm does not support KV-AllGather.")
        ops = get_ops_backend_config()
        if (
            ops is None
            or ops.chunk_gated_delta_rule != "ascendc"
            or "chunk_gated_delta_rule" in ops.config.enable_fallback
        ):
            raise ValueError("External Q/K L2Norm requires ops.chunk_gated_delta_rule='ascendc' without fallback.")
    return dispatch_op(
        "chunk_gated_delta_rule",
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        head_first=head_first,
        **({"cp_context": cp_context} if cp_context is not None else {}),
        **({"external_qk_l2norm": True} if qk_l2norm_mode == "external" else {}),
    )


__all__ = ["chunk_gated_delta_rule"]
