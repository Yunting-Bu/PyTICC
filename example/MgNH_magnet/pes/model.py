"""Ab initio Mg(1S) + NH(X 3Sigma-) RKHS potential energy surface for PyTICC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

import pyticc as ticc

_BOHR2ANG = 0.529177210903
_DATA_PATH = Path(__file__).resolve().parent / "pot-Mg_NH.data"
_NH_RE_BOHR = 1.958


def nh_potential(r: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Return a stiff harmonic/Morse monomer potential centered at r_e(NH) for rigid-rotor PODVR."""
    r_arr = np.asarray(r, dtype=np.float64)
    return 0.14 * (1.0 - np.exp(-1.15 * (r_arr - _NH_RE_BOHR))) ** 2


def _load_rkhs_model(path: Path) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]:
    lines = path.read_text().splitlines()
    idx = 0
    n_angles = int(lines[idx].split()[0])
    idx += 1

    angles_deg: list[float] = []
    r_grids: list[NDArray[np.float64]] = []
    v_grids: list[NDArray[np.float64]] = []
    for _ in range(n_angles):
        ang_str, nr_str = lines[idx].split()[:2]
        nr = int(nr_str)
        idx += 1
        r_arr = np.empty(nr, dtype=np.float64)
        v_arr = np.empty(nr, dtype=np.float64)
        for j in range(nr):
            cols = lines[idx].split()
            r_arr[j] = float(cols[0])
            v_arr[j] = float(cols[1])
            idx += 1
        angles_deg.append(float(ang_str))
        r_grids.append(r_arr)
        v_grids.append(v_arr)

    cos_theta = np.cos(np.deg2rad(np.asarray(angles_deg, dtype=np.float64)))
    pol = np.zeros((n_angles, n_angles), dtype=np.float64)
    pol[0] = 1.0
    pol[1] = cos_theta
    for k in range(1, n_angles - 1):
        pol[k + 1] = ((2 * k + 1) * cos_theta * pol[k] - k * pol[k - 1]) / (k + 1)
    weights = 2.0 / (n_angles * (n_angles - 1) * pol[-1] ** 2)

    # 1D reciprocal-power RKHS kernel with n=3, m=5 (asymptotic R^-6).
    beta1 = 3.0 / 56.0
    beta = np.array([beta1, -4.0 * beta1 / 3.0, 7.0 * beta1 / 15.0], dtype=np.float64)
    alphas: list[NDArray[np.float64]] = []
    for r_arr, v_arr in zip(r_grids, v_grids, strict=True):
        r_small = np.minimum(r_arr[:, None], r_arr[None, :])
        r_large = np.maximum(r_arr[:, None], r_arr[None, :])
        ratio = r_small / r_large
        kernel = (beta[0] + beta[1] * ratio + beta[2] * ratio * ratio) * (r_large**-6)
        alphas.append(np.linalg.solve(kernel, v_arr))

    # Pre-scale Legendre projector rows: 0.5 * (2*lam + 1) * P_lam(cos theta_a) * w_a * CM2AU for lam=0..6.
    projector = np.empty((7, n_angles), dtype=np.float64)
    for lam in range(7):
        projector[lam] = 0.5 * (2 * lam + 1) * pol[lam] * weights * ticc.CM2AU
    return r_grids, alphas, beta, projector


_R_GRIDS, _ALPHAS, _BETA, _PROJECTOR = _load_rkhs_model(_DATA_PATH)


def mg_nh_vlam_au(R_bohr: float) -> NDArray[np.float64]:
    """Evaluate Legendre coefficients V_lambda(R) (lambda = 0..6) in Hartree."""
    r_ang = R_bohr * _BOHR2ANG
    rr = np.empty(len(_R_GRIDS), dtype=np.float64)
    for idx, (r_arr, alpha) in enumerate(zip(_R_GRIDS, _ALPHAS, strict=True)):
        r_small = np.minimum(r_ang, r_arr)
        r_large = np.maximum(r_ang, r_arr)
        ratio = r_small / r_large
        kernel = (_BETA[0] + _BETA[1] * ratio + _BETA[2] * ratio * ratio) * (r_large**-6)
        rr[idx] = float(np.dot(kernel, alpha))
    return _PROJECTOR @ rr


def mg_nh_interaction(R: float, coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate V(R, theta) = sum_{lam=0}^{6} V_lam(R) P_lam(cos theta) in Hartree."""
    x = np.cos(coordinates[1])
    vlam = mg_nh_vlam_au(R)
    pm2 = np.ones_like(x)
    pm1 = x
    values = vlam[0] * pm2 + vlam[1] * pm1
    for lam in range(2, 7):
        pk = ((2 * lam - 1) * x * pm1 - (lam - 1) * pm2) / lam
        values = values + vlam[lam] * pk
        pm2, pm1 = pm1, pk
    return values


# Expose the potential to the TOML runner.
pes = ticc.PESWrapper(
    interaction=mg_nh_interaction,
    monomer_Y=nh_potential,
)
