"""12C3 composite PES from Schröder and Sebald, JCP 144, 044307 (2016), Table III."""

from pathlib import Path

import numpy as np

import pyticc as ticc

RE = 1.29397 * ticc.ANG2AU

# Load atomic masses in atomic units.
MASSES = (ticc.element_mass_au(symbol="C"),) * 3
COEFF = np.loadtxt(Path(__file__).with_name("pes.csv"), delimiter=",", skiprows=1)


def potential(q: np.ndarray, wall: float = 0.1) -> np.ndarray:
    """Return energies in Hartree for a (3,n) Radau grid in bohr and radians."""
    a, b, c = ticc.radau_triatom_cartesian(coordinates=q, masses=MASSES, embedding="bisector_x")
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
