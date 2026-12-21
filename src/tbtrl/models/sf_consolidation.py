"""Analytical SF consolidation, adapted from Chua et al. (ICML 2026).

https://arxiv.org/html/2605.26357v1, §4, Eqs. 11–14 and Algorithm 1.
Use nine variables including the fast SF (Table 3), with the explicit geometric
schedule in Appendix B (C₁ = 1). Table 3 lists a different capacity setting.
"""

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector


class SFConsolidation(nn.Module):
    """Keep eight slower, checkpointed copies of the SF encoder, outside Adam."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        fast = parameters_to_vector(encoder.parameters()).detach()
        self.register_buffer("slow", fast.repeat(8, 1))
        # For k = 1,...,9, g_(k,k+1) = 2^(-k-2) and Δt/C_k = 2^(1-k).
        self.register_buffer(
            "flow",
            fast.new_tensor([2 ** (-k - 2) for k in range(1, 10)])[:, None],
            persistent=False,
        )
        self.register_buffer(
            "rate",
            fast.new_tensor([2 ** (1 - k) for k in range(1, 10)])[:, None],
            persistent=False,
        )

    @torch.no_grad()
    def step(self, encoder: nn.Module) -> None:
        """Apply one simultaneous Euler step immediately after the fast Adam update."""
        params = tuple(encoder.parameters())
        fast = parameters_to_vector(params)
        u = torch.cat((fast[None], self.slow))
        # Compute all neighbour exchanges before changing any weights. The final
        # edge connects to zero, so the last variable loses g_(9,10) * u_9.
        exchange = self.flow[:-1] * (u[1:] - u[:-1])
        net = torch.cat((exchange, -self.flow[-1:] * u[-1:]))
        net[1:].sub_(exchange)
        u.add_(self.rate * net)
        self.slow.copy_(u[1:])
        # Preserve parameter storage and its association with Adam's moments.
        for param, part in zip(params, u[0].split([p.numel() for p in params]), strict=True):
            param.copy_(part.view_as(param))
