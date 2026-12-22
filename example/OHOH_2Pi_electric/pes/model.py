"""Rigid OH pair. Yu et al. (2025), Sph, both bond lengths fixed at 1.83 bohr."""

from pathlib import Path

import numpy as np

import pyticc as ticc
from pyticc.basis.angle import norm_reduced_wigner_d_half

_COEFF = np.loadtxt(Path(__file__).with_name("yu.csv"), delimiter=",", skiprows=1)


def oh_potential(r: np.ndarray) -> np.ndarray:
    """Symmetric one-node PODVR reference centered at the rigid OH distance."""
    return 0.1 * (r - 1.83) ** 2


def _angular(coords):
    _, _, x, y, phi = coords
    terms = np.zeros((5, len(x), 4, 4), complex)
    for row in _COEFF:
        i, j, kx, ky, m = map(int, row[:5])
        dx = norm_reduced_wigner_d_half(2 * kx, 2 * m, 4 * (i // 2 - j // 2), x)
        dy = norm_reduced_wigner_d_half(2 * ky, -2 * m, 4 * (i % 2 - j % 2), y)
        wave = 2 * dx * dy * np.exp(1j * m * phi) / np.sqrt((2 * kx + 1) * (2 * ky + 1))
        terms[:, :, i, j] += row[5:, None] * wave
    for i, j in zip(*np.triu_indices(4, 1), strict=True):
        terms[:, :, j, i] = terms[:, :, i, j].conj()
    return terms


def _many(radial, coords):
    powers = np.asarray(radial)[:, None] ** (-np.arange(3.0, 8.0))
    v = np.einsum("rn,ngij->rgij", powers, _angular(coords))
    return np.repeat(v[:, :, None], 2, axis=2)


def _single(R, coords):
    return _many([R], coords)[0]


pes = ticc.SpinResolvedPES(
    interaction=_single,
    interaction_many=_many,
    two_total_spins=(0, 2),
    orbital_states=ticc.orbital_product_states((-2, 2), (-2, 2)),
    monomer_X=oh_potential,
    monomer_Y=oh_potential,
)
