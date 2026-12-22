"""Illustrative intramolecular and pair potentials in atomic units."""

import numpy as np


def water(q: np.ndarray) -> np.ndarray:
    """Use symmetric harmonic stretches and a bend in Radau coordinates."""
    r1, r2, angle = q
    return 0.25 * ((r1 - 1.8) ** 2 + (r2 - 1.8) ** 2) + 0.10 * (angle - np.deg2rad(105.0)) ** 2


def hydrogen(r: np.ndarray) -> np.ndarray:
    """Approximate the ground-state H2 well with a Morse potential."""
    return 0.174 * (1.0 - np.exp(-1.03 * (r - 1.4))) ** 2


def interaction(xyz: np.ndarray) -> np.ndarray:
    """Sum six intermolecular Lennard-Jones terms for H,O,H + H,H."""
    V = np.zeros(xyz.shape[-1])
    for site, sigma in enumerate((4.0, 5.0, 4.0)):
        for partner in (3, 4):
            distance = np.linalg.norm(xyz[site] - xyz[partner], axis=0)
            ratio = (sigma / distance) ** 6
            V += 4.0e-5 * ratio * (ratio - 1)
    return V
