"""Semantic interface for the chunked gated delta rule operator."""

import torch
from fsdp_turbo.ops.registry import dispatch_op
from . import chunk_gated_delta_rule_eager  # noqa: F401

try:
    from . import chunk_gated_delta_rule_ascendc  # noqa: F401
except ImportError:
    pass
try:
    from . import chunk_gated_delta_rule_triton  # noqa: F401
except ImportError:
    pass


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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute the chunked gated delta rule with backend dispatch."""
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
    )


__all__ = ["chunk_gated_delta_rule"]
