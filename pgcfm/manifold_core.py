"""The manifold core (owner 2026-12-07): the tendency network as an operator on a LEARNED manifold over the sphere.

The functional core (pgcfm.sfno_core) reads every channel as a scalar function on the round sphere and transforms
on Gauss latitudes. Three distortions of space are left in it: (1) the wind (u, v) is a tangent vector, its
components in the latitude-longitude frame are not smooth scalars at the poles; (2) the data's rows are not the Gauss
latitudes (up to 1.4 degrees off at the row next to the pole on the 5.625 degree grid); (3) the operator holds no
derivative: no gradient, no advection, and the only geometry is the round, isotropic one. Here:

    fixed (the reference manifold, known exactly, nothing to learn)
        SphereGeom   the spherical harmonics ON THE DATA'S ROWS: synthesis with the Legendre functions at the true
                     colatitudes, analysis = area-weighted least squares (the exact left inverse of the synthesis),
                     for scalars and for tangent vectors (Helmholtz: v = grad chi + k x grad psi); gradient and
                     divergence are exact for degrees < lmax
        WindFrame    the winds of every level enter and leave the network as the two scalars of the unitary
                     Helmholtz split (divergent part S, rotational part T; energy preserved, regular at the poles).
                     What the rows hold beyond the degrees < lmax (the circles next to the poles are oversampled
                     by a latitude-longitude grid: about 1 % of the wind's energy at 5.625 degrees, 4 to 8 % poleward
                     of 75 degrees) passes as a grid residual next to it, in and out, so nothing is cut off
    learned (the geometry the atmosphere feels)
        MetricBlock  a metric tensor field G = e^s (I + w w^T) per group of channels (s the local scale, w a tangent
                     vector field = the direction space is stretched along, |w| the anisotropy) and a drift b;
                     s, w, b = a part read off the state (flow-dependent geometry; for w and b also a learned
                     mixture over the levels of the wind itself, the drift starting as the wind of one level) + a
                     part that depends on the position only (low spherical-harmonic degrees: the geometry tied to
                     latitude and geography).
                     The block is one step of the generator on that manifold,

                         h <- h + N( h,  mu h,  div(G grad h),  b . grad h ),      mu = sin(latitude)

                     div(G grad .) = the Laplace-Beltrami operator of the learned metric (up to the volume factor),
                     b . grad = advection: the form of a Fokker-Planck generator with drift b and diffusion tensor G
                     (the inverse of the diffusion tensor is the metric). No loss of its own: trained by the core's
                     sequence loss. `MetricBlock.fields` returns s, w, b for a look at the learned geometry.

    f(u) = head( M_K ... M_1 ( L u + SFNO(u) ) ),     u = [x with the winds as (S, T), m, static, time, G(x)]

L and SFNO are neuraloperator's spherical convolution and SFNO as in the functional core, with their transforms
replaced by SphereGeom. Everything acts on degrees < lmax and pointwise, so the same weights run on another grid
(rows at other latitudes: SphereGeom is rebuilt for them). The head is zero-initialized (the core starts as
persistence) and every MetricBlock starts as the identity (the core starts as the functional core on the exact grid).
"""

import math
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def legendre(lmax: int, theta: np.ndarray):
    """Orthonormal associated Legendre functions P_l^m(cos theta) and dP/dtheta, (lmax, lmax, n) indexed [m, l]
    (zero for l < m), float64: int_0^pi P_l^m P_l'^m sin(theta) dtheta = delta_ll'."""
    x, s = np.cos(theta), np.sin(theta)
    P = np.zeros((lmax, lmax, len(theta)))
    P[0, 0] = math.sqrt(0.5)
    for m in range(1, lmax):
        P[m, m] = math.sqrt((2 * m + 1) / (2 * m)) * s * P[m - 1, m - 1]
    for m in range(lmax):
        if m + 1 < lmax:
            P[m, m + 1] = math.sqrt(2 * m + 3) * x * P[m, m]
        for l in range(m + 2, lmax):
            a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
            b = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
            P[m, l] = a * (x * P[m, l - 1] - b * P[m, l - 2])
    dP = np.zeros_like(P)
    for m in range(lmax):
        for l in range(max(m, 1), lmax):
            prev = P[m, l - 1] if l - 1 >= m else 0.0
            dP[m, l] = (l * x * P[m, l] - math.sqrt((2 * l + 1) / (2 * l - 1) * (l * l - m * m)) * prev) / s
    return P, dP


class SphereGeom(nn.Module):
    """Spherical-harmonic calculus on the rows ``lat_deg`` (any order, no pole rows) x ``nlon`` equal longitudes.

    Coefficients are (..., L, M) complex, [l, m] with m >= 0 (real fields), f = sum_lm c_lm P_l^m(theta) e^{i m phi}
    + c.c. Vectors are (..., 2, H, W) = (theta, phi) components (theta = colatitude, southward; phi eastward); their
    coefficients S (divergent part) and T (rotational part) are those of sqrt(l (l + 1)) x (velocity potential, stream
    function), which makes the transform unitary up to the weights of the least squares."""

    def __init__(self, lat_deg, nlon: int, lmax: int, ridge: float = 1e-9):
        super().__init__()
        theta = np.deg2rad(90.0 - np.asarray(lat_deg, np.float64))
        H, L = len(theta), int(lmax)
        if nlon // 2 + 1 < L:
            raise ValueError(f"{nlon} longitudes hold zonal wavenumbers < {nlon // 2 + 1}, lmax {L}")
        self.H, self.W, self.L = H, int(nlon), L
        P, dP = legendre(L, theta)
        w = np.sin(theta)
        w = 2.0 * w / w.sum()  # area weights of the rows
        ell = np.sqrt(np.arange(L) * (np.arange(L) + 1.0))
        A = np.zeros((L, L, H))
        VS, VA = np.zeros((L, 2 * H, 2 * L)), np.zeros((L, 2 * L, 2 * H))
        cond = []
        for m in range(L):
            ls = np.arange(m, L)
            Pm = P[m, ls]  # (nl, H)
            G = (Pm * w) @ Pm.T
            cond.append(np.linalg.cond(G))
            A[m, ls] = np.linalg.solve(G + ridge * np.trace(G) / len(ls) * np.eye(len(ls)), Pm * w)
            lv = np.arange(max(m, 1), L)
            if not len(lv):
                continue
            D = (dP[m, lv] / ell[lv, None]).T  # (H, nl)
            Q = (m * P[m, lv] / np.sin(theta) / ell[lv, None]).T
            Bm = np.block([[D, Q], [Q, D]])  # [S; -i T] -> [u_theta; -i u_phi]
            W2 = np.concatenate([w, w])
            Gv = (Bm.T * W2) @ Bm
            cond.append(np.linalg.cond(Gv))
            idx = np.concatenate([lv, L + lv])
            VS[m][:, idx] = Bm
            VA[m][idx] = np.linalg.solve(Gv + ridge * np.trace(Gv) / len(Gv) * np.eye(len(Gv)), Bm.T * W2)
        self.cond = float(max(cond))
        for k, v in (("P", P.transpose(0, 2, 1)), ("A", A), ("VS", VS), ("VA", VA)):  # matrices [m, out, in]
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.complex64), persistent=False)
        self.register_buffer("ell", torch.as_tensor(ell, dtype=torch.float32).view(L, 1), persistent=False)
        self.register_buffer("mu", torch.as_tensor(np.cos(theta), dtype=torch.float32).view(1, 1, H, 1),
                             persistent=False)  # sin(latitude)

    def _fft(self, f):
        return torch.fft.rfft(f, dim=-1, norm="forward")[..., :self.L]

    def _ifft(self, Fm):
        return torch.fft.irfft(Fm, n=self.W, dim=-1, norm="forward")

    @staticmethod
    def _mat(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The matrices A [m, out, in] on the columns x (..., in, m) -> (..., out, m)."""
        return torch.einsum("moi,...im->...om", A, x)

    def sht(self, f: torch.Tensor) -> torch.Tensor:
        return self._mat(self.A, self._fft(f))

    def isht(self, c: torch.Tensor) -> torch.Tensor:
        L, M = c.shape[-2:]
        return self._ifft(self._mat(self.P[:M, :, :L], c))

    def vsht(self, v: torch.Tensor):
        Fm = self._fft(v)  # (..., 2, H, M)
        c = self._mat(self.VA, torch.cat([Fm[..., 0, :, :], -1j * Fm[..., 1, :, :]], -2))
        return c[..., :self.L, :], 1j * c[..., self.L:, :]

    def ivsht(self, S: torch.Tensor, T=None) -> torch.Tensor:
        c = S if T is None else torch.cat([S, -1j * T], -2)
        r = self._mat(self.VS if T is not None else self.VS[:, :, :self.L], c)
        return self._ifft(torch.stack([r[..., :self.H, :], 1j * r[..., self.H:, :]], -3))

    def grad(self, c: torch.Tensor) -> torch.Tensor:
        """Gradient (..., 2, H, W) of the scalar with coefficients c."""
        return self.ivsht(c * self.ell)

    def div(self, v: torch.Tensor) -> torch.Tensor:
        """Coefficients of the divergence of the vector field v (its part of degrees < L)."""
        return -self.ell * self.vsht(v)[0]


class _Handle(nn.Module):
    """neuralop's SHT interface (layers.spherical_convolution.SHT) on the exact geometry of the data's rows."""

    def __init__(self, geom_of):
        super().__init__()
        self._geom_of = (geom_of,)  # a tuple: not a submodule (the owner holds the geometries)

    def sht(self, x, s=None, norm=None, grid=None):
        c = self._geom_of[0](x.shape[-2:]).sht(x)
        return c if s is None else c[..., :s[0], :s[1]]

    def isht(self, c, s=None, norm=None, grid=None):
        return self._geom_of[0](tuple(s)).isht(c)


class WindFrame(nn.Module):
    """The wind pairs (u_k, v_k) of the normalized state <-> the two scalar fields of the unitary Helmholtz split.

    ``iu``, ``iv``: the channels of u and v in the network's input / output (level by level), ``mean``, ``std`` their
    normalization, ``t6`` the scale of the output (the tendency is head x t6 in normalized units). In: the physical
    wind in units of the level's wind std -> (S, T). Out: (dS, dT) -> the tendency of (u, v) in the head's units."""

    def __init__(self, iu, iv, mean, std, t6):
        super().__init__()
        f = lambda v, i: torch.as_tensor(np.asarray(v, np.float64)[list(i)], dtype=torch.float32).view(1, -1, 1, 1)  # noqa: E731
        su, sv, mu_, mv = f(std, iu), f(std, iv), f(mean, iu), f(mean, iv)
        s = torch.sqrt((su ** 2 + sv ** 2) / 2)
        tu, tv = f(t6, iu) * su, f(t6, iv) * sv  # physical scale of the output channels
        tau = torch.sqrt((tu ** 2 + tv ** 2) / 2)
        self.iu, self.iv = list(iu), list(iv)
        for k, v in (("au", su / s), ("av", sv / s), ("bu", mu_ / s), ("bv", mv / s), ("ou", tau / tu),
                     ("ov", tau / tv)):
            self.register_buffer(k, v, persistent=False)

    def encode(self, geom: SphereGeom, u: torch.Tensor) -> torch.Tensor:
        """The wind channels of u -> (S, T), and 2 K more channels at the end: what the rows hold beyond the degrees
        < lmax (a latitude-longitude grid oversamples the circles next to the poles; about 1 % of the wind's energy
        at 5.625 degrees), so that nothing of the input is lost. Also returns the coefficients (S, T) (B, K, L, M) of
        the winds (in units of every level's wind std)."""
        U, V = u[:, self.iu] * self.au + self.bu, u[:, self.iv] * self.av + self.bv
        vec = torch.stack([-V, U], 2)
        S, T = geom.vsht(vec)
        res = vec - geom.ivsht(S, T)
        u = u.clone()
        u[:, self.iu], u[:, self.iv] = geom.isht(S), geom.isht(T)
        return torch.cat([u, res[:, :, 1], -res[:, :, 0]], 1), (S, T)

    def decode(self, geom: SphereGeom, y: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """The head's output y with (dS, dT) in the wind channels, and its 2 K grid-residual channels (du, dv beyond
        the degrees < lmax) -> the tendency of (u, v)."""
        K = len(self.iu)
        v = geom.ivsht(geom.sht(y[:, self.iu]), geom.sht(y[:, self.iv]))  # (B, K, 2, H, W)
        y = y.clone()
        y[:, self.iu], y[:, self.iv] = (v[:, :, 1] + res[:, :K]) * self.ou, (res[:, K:] - v[:, :, 0]) * self.ov
        return y


class MetricBlock(nn.Module):
    """One step of the generator on the learned manifold (module docstring). ``metrics`` metric tensors, each for
    ``per`` scalar fields read off the hidden state; ``l0``: the degree at which the scaled gradient has unit gain;
    ``lstat``: degrees of the position-only part of the geometry; ``smax``, ``gmax``: bounds of the log scale and of
    |w|."""

    def __init__(self, width: int, metrics: int = 4, per: int = 4, levels: int = 12, l0: float = 16.0,
                 lstat: int = 8, smax: float = 1.0, gmax: float = 2.0):
        super().__init__()
        self.C, self.M, self.r = width, metrics, per  # the generator acts on metrics x per channels read off h
        # the winds themselves in the geometry: b and w = + a mixture over the levels of the actual wind (a tangent
        # vector field as it is). The drift of metric m starts as the wind of one level (spread over the column),
        # so the block starts with the advection by the flow, v . grad q, among its terms
        steer = torch.zeros(2, metrics, levels)
        for m in range(metrics):
            steer[0, m, round((m + 0.5) * levels / metrics - 0.5)] = 1.0
        self.steer = nn.Parameter(steer)
        self.l0, self.lstat, self.smax, self.gmax = float(l0), lstat, smax, gmax
        self.pre = nn.Conv2d(width, metrics * per, 1)
        self.geo = nn.Conv2d(width, 5 * metrics, 1)  # s | potentials of w (2) | potentials of b (2), per metric
        nn.init.normal_(self.geo.weight, std=0.02)
        nn.init.zeros_(self.geo.bias)
        self.stat = nn.Parameter(torch.zeros(5 * metrics, lstat, lstat, 2))  # the position-only geometry
        self.mix = nn.Conv2d(4 * metrics * per, width, 1)
        self.out = nn.Conv2d(width, width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def fields(self, geom: SphereGeom, h: torch.Tensor, wind):
        """The geometry at the hidden state h and the winds' coefficients ``wind`` = (S, T): s (B, M, H, W) log
        scale, w and b (B, M, 2, H, W)."""
        M, n = self.M, self.lstat
        gc = geom.sht(self.geo(h))
        gc = torch.cat([torch.cat([gc[..., :n, :n] + torch.view_as_complex(self.stat), gc[..., :n, n:]], -1),
                        gc[..., n:, :]], -2)
        st = self.steer.to(gc.dtype)
        mixw = lambda i, c: torch.einsum("mk,bklq->bmlq", st[i], c)  # noqa: E731
        s = self.smax * torch.tanh(geom.isht(gc[:, :M]))
        w = geom.ivsht(gc[:, M:2 * M] + mixw(1, wind[0]), gc[:, 2 * M:3 * M] + mixw(1, wind[1]))
        b = geom.ivsht(gc[:, 3 * M:4 * M] + mixw(0, wind[0]), gc[:, 4 * M:] + mixw(0, wind[1]))
        nw = w.norm(dim=2, keepdim=True).clamp_min(1e-6)
        return s, w * (self.gmax * torch.tanh(nw) / nw), b

    def forward(self, geom: SphereGeom, h: torch.Tensor, wind) -> torch.Tensor:
        r = self.r
        s, w, b = self.fields(geom, h, wind)
        s, w, b = s.repeat_interleave(r, 1), w.repeat_interleave(r, 1), b.repeat_interleave(r, 1)
        q = self.pre(h)  # (B, M r, H, W): the scalars the generator acts on
        gq = geom.grad(geom.sht(q)) / self.l0  # (B, M r, 2, H, W)
        flux = torch.exp(s)[:, :, None] * (gq + w * (w * gq).sum(2, keepdim=True))
        lap = geom.isht(geom.div(flux)) / self.l0
        adv = (b * gq).sum(2)
        return h + self.out(F.gelu(self.mix(torch.cat([q, geom.mu * q, lap, adv], 1))))


class ManifoldTrunk(nn.Module):
    """(B, c_in, H, W) -> (B, width, H, W): the winds to the Helmholtz frame, L u + SFNO(u) on the exact geometry,
    then the metric blocks."""

    def __init__(self, c_in: int, width: int, layers: int, lmax: int, lat_deg, wind: WindFrame, blocks: int = 2,
                 metrics: int = 4):
        super().__init__()
        from neuralop.layers.spherical_convolution import SphericalConv
        from neuralop.models import SFNO
        lat = np.asarray(lat_deg, np.float64)
        self.c_in, self.width, self.lmax = c_in, width, int(lmax)
        self.lat0, self.asc = lat, bool(lat[0] < lat[-1])
        n_modes = (lmax, 2 * lmax)
        c_net = c_in + 2 * len(wind.iu)  # + the winds' grid residual (WindFrame.encode)
        self.sfno = SFNO(n_modes=n_modes, in_channels=c_net, out_channels=width, hidden_channels=width,
                         n_layers=layers, positional_embedding=None, factorization=None)
        self.sfno.state_dict = types.MethodType(nn.Module.state_dict, self.sfno)  # no "_metadata" entry (sfno_core)
        self.lin = SphericalConv(c_net, width, n_modes=n_modes, bias=False, factorization=None)
        self.geoms = nn.ModuleDict()
        for m in list(self.modules()):
            if hasattr(m, "sht_handle"):
                m.sht_handle = _Handle(self.geom_of)
        self.wind = wind
        self.blocks = nn.ModuleList(MetricBlock(width, metrics, levels=len(wind.iu)) for _ in range(blocks))

    def geom_of(self, hw) -> SphereGeom:
        """The geometry of an (H, W) grid: the training rows, or the rows of an equal-angle grid without pole rows
        with H rows (the transfer to another resolution)."""
        H, W = int(hw[0]), int(hw[1])
        k = f"{H}x{W}"
        if k not in self.geoms:
            lat = self.lat0
            if H != len(lat):
                lat = -90.0 + (np.arange(H) + 0.5) * 180.0 / H
                lat = lat if self.asc else lat[::-1].copy()
            self.geoms[k] = SphereGeom(lat, W, self.lmax).to(self.lin.weight.tensor.device
                                                              if hasattr(self.lin.weight, "tensor")
                                                              else next(self.parameters()).device)
        return self.geoms[k]

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        geom = self.geom_of(u.shape[-2:])
        u, wind = self.wind.encode(geom, u)
        h = self.sfno(u) + self.lin(u)
        for blk in self.blocks:
            h = blk(geom, h, wind)
        return h

    def geometry(self, u: torch.Tensor):
        """The learned geometry at the input u, block by block: [(s, w, b)] (MetricBlock.fields)."""
        geom = self.geom_of(u.shape[-2:])
        u, wind = self.wind.encode(geom, u)
        h, out = self.sfno(u) + self.lin(u), []
        for blk in self.blocks:
            out.append(blk.fields(geom, h, wind))
            h = blk(geom, h, wind)
        return out


class ManifoldHead(nn.Conv2d):
    """The zero-initialized 1 x 1 head; the wind channels of its output are (dS, dT) and leave as (du, dv), plus
    the grid residual of the winds from a second zero-initialized 1 x 1 map (``res``)."""

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        trunk = self._trunk[0]
        return trunk.wind.decode(trunk.geom_of(h.shape[-2:]), super().forward(h), self.res(h))


class ManifoldNet(nn.Module):
    """The drop-in for pgcfm.core.Net (.trunk, .head) of the manifold core."""

    def __init__(self, c_in: int, c_out: int, lat_deg, wind: WindFrame, width: int = 32, layers: int = 4,
                 lmax: int = 32, blocks: int = 2, metrics: int = 4):
        super().__init__()
        self.trunk = ManifoldTrunk(c_in, width, layers, lmax, lat_deg, wind, blocks, metrics)
        self.head = ManifoldHead(width, c_out, 1)
        self.head._trunk = (self.trunk,)  # a tuple: not a submodule of the head
        self.head.res = nn.Conv2d(width, 2 * len(wind.iu), 1)
        for m in (self.head, self.head.res):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(u))
