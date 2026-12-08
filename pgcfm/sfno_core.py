"""The functional core (owner 2026-12-07): the tendency network of the core as an operator between functions on the
sphere, through neuraloperator's spherical Fourier neural operator (Bonev et al. 2023; github.com/neuraloperator).

The tendency core is dx/dt = f(x, G(x), m) with f a ClimODE ResNet of 3 x 3 convolutions (pgcfm.core.Net): an array
map whose reach is about 17 grid cells per evaluation (about 95 degrees at 5.625, 25 degrees at 1.5) and which
changes meaning with the grid. Here f is written in the form of an equation,

    f(u) = L u + N(u),      u = [x, static fields, time, G(x), memory m]   (the core's trunk inputs, as functions)

    L    a linear operator on functions on the sphere: one spherical convolution of the inputs (per degree l, a
         c_in x width matrix; isotropic, so it commutes with rotations, like the linear terms of the primitive
         equations) followed by the head. It is the continuous-time place of the record kernel's A_tau
         (flow_p_kenel_model 711) inside the core.
    N    neuralop.models.SFNO: lifting, n_layers spectral blocks (spherical convolution + pointwise channel MLP,
         GELU), projection.

Both act on the spherical harmonics of degree < lmax and on pointwise maps, so the same weights run on any
latitude-longitude grid (the transfer test: 5.625 -> 2.8125 deg without training). The head is a zero-initialized
1 x 1 map as in pgcfm.core.Net, so the new core starts as persistence and the drop-in keeps core.net.trunk /
core.net.head.

The data grids (WeatherBench2 5.625 / 2.8125 deg) are equal-angle grids without pole rows; the transforms here take
their rows for the Gauss latitudes of the same count (``grid``), which they are not: the rows next to the poles are
1.3 degrees (5.625) / 0.7 degrees (2.8125) off, a quarter of a cell, so this operator lives on a slightly warped
sphere, and it reads the wind components as scalars. pgcfm.manifold_core removes both (the exact rows, the winds as
tangent vectors) and learns the metric.
"""

import types

import torch
import torch.nn as nn


def _set_grid(module: nn.Module, grid: str):
    for m in module.modules():
        if hasattr(m, "sht_grids"):
            m.sht_grids = [grid, grid]


class SFNOTrunk(nn.Module):
    """(B, c_in, H, W) -> (B, width, H, W) = SFNO(u) + Lin(u)."""

    def __init__(self, c_in: int, width: int = 48, layers: int = 4, lmax: int = 32, grid: str = "legendre-gauss"):
        super().__init__()
        from neuralop.layers.spherical_convolution import SphericalConv
        from neuralop.models import SFNO
        self.c_in, self.width, self.lmax, self.grid = c_in, width, lmax, grid
        n_modes = (lmax, 2 * lmax)
        self.sfno = SFNO(n_modes=n_modes, in_channels=c_in, out_channels=width, hidden_channels=width,
                         n_layers=layers, positional_embedding=None, factorization=None)
        # neuralop's BaseModel.state_dict writes a top-level "_metadata" entry into the parent's state dict, which the
        # core's own load (strict) refuses: the plain torch state dict here
        self.sfno.state_dict = types.MethodType(nn.Module.state_dict, self.sfno)
        self.lin = SphericalConv(c_in, width, n_modes=n_modes, bias=False, factorization=None)
        _set_grid(self, grid)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.sfno(u) + self.lin(u)


class SFNONet(nn.Module):
    """The functional drop-in for pgcfm.core.Net: head(trunk(u)), the head zero-initialized."""

    def __init__(self, c_in: int, c_out: int, width: int = 48, layers: int = 4, lmax: int = 32,
                 grid: str = "legendre-gauss"):
        super().__init__()
        self.trunk = SFNOTrunk(c_in, width, layers, lmax, grid)
        self.head = nn.Conv2d(width, c_out, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(u))
