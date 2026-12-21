"""12C3 composite PES from Schröder and Sebald, JCP 144, 044307 (2016), Table III."""

from pathlib import Path

import numpy as np

import pyticc as ticc

RE = 1.29397 * ticc.ANG2AU
MASSES = ticc.element_masses_au("C", "C", "C")
COEFF = np.loadtxt(Path(__file__).with_name("pes.csv"), delimiter=",", skiprows=1)


def potential(q: np.ndarray, wall: float = 0.1) -> np.ndarray:
    """Return energies in Hartree for a (3,n) Radau grid in bohr and radians."""
    a, b, c = ticc.radau_triatom_cartesian(q, MASSES, embedding="bisector_x")
    u, v = a - b, c - b
    r, s = np.linalg.norm(u, axis=0), np.linalg.norm(v, axis=0)
    bend = np.arccos(np.clip(-np.sum(u * v, axis=0) / (r * s), -1, 1))
    x, y = r - RE, s - RE
    z = np.minimum(bend, np.deg2rad(100))
    out = np.zeros_like(x)
    for i, j, k, w in COEFF:
        i, j, k = int(i), int(j), int(k)
        term = x**i * y**j
        if i != j:
            term += x**j * y**i
        out += w * term * z**k
    return np.minimum(np.where(bend > np.deg2rad(100), wall, out), wall)


def solve(n: int, lmax: int, j: int, exchange: int = 1) -> ticc.TriatomBasis:
    """Solve with PyTICC using a common absolute energy zero."""
    return ticc.prepare_Triatom(
        potential,
        r=((1.95, 3.05),) * 2,
        n_dvr=(100, 100),
        n_podvr=(n, n),
        vmax=(n - 1, n - 1),
        masses=MASSES,
        equilibrium=(RE, RE, np.pi),
        n_theta=100,
        j1max=lmax,
        j2max=j,
        tmax=24,
        exchange_parity=exchange,
        energy_zero=0.0,
        embedding="bisector_x",
    )
