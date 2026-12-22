"""Illustrative potentials for a small He + OH calculation."""

import numpy as np

import pyticc as ticc


def oh_potential(r: np.ndarray) -> np.ndarray:
    """Return the harmonic OH potential in Hartree for bond lengths in bohr."""
    return 0.1 * (r - 1.9) ** 2


def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
    """Set the background PES to zero to isolate the spin–orbit interaction."""
    return np.zeros(coordinates.shape[1])


def xi(R: float) -> float:
    """Return the spin–orbit coefficient in inverse centimetres for R in bohr."""
    return 2.0 * max(7.0 - R, 0.0) ** 3


# Expose the potential to the TOML runner.
pes = ticc.PESWrapper(interaction=interaction, monomer_Y=oh_potential)
