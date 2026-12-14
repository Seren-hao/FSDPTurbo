"""Semantic interface for the fused recurrent gated delta rule operator."""

import torch
from fsdp_turbo.ops.registry import dispatch_op
from . import fused_recurrent_gated_delta_rule_eager  # noqa: F401

try:
    from . import fused_recurrent_gated_delta_rule_triton  # noqa: F401
except ImportError:
    pass


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute the fused recurrent gated delta rule with backend dispatch."""
    return dispatch_op(
        "fused_recurrent_gated_delta_rule",
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


__all__ = ["fused_recurrent_gated_delta_rule"]
