import numpy as np

import pyticc as ticc


def oh_potential(r: np.ndarray) -> np.ndarray:
    """Return a small Morse potential for isolated OH vibration."""
    return 0.16 * (1.0 - np.exp(-1.1 * (r - 1.83))) ** 2


def ohoh_model_interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
    """Return an exchange- and reflection-symmetric 4x4 OH(2Pi)--OH(2Pi) model matrix PES."""
    r_X, r_Y, theta_X, theta_Y, phi = coordinates
    # The attractive inner potential supports incoming-wave capture at R=7 bohr.
    radial = -1.0e-3 * np.exp(-0.75 * (R - 7.0))
    sym_ang = (
        1.0
        + 0.12 * np.cos(theta_X) * np.cos(theta_Y)
        + 0.06 * np.sin(theta_X) * np.sin(theta_Y) * np.cos(phi)
    )
    sym_vib = 1.0 + 0.05 * ((r_X - 1.83) + (r_Y - 1.83))
    base = radial * sym_ang * sym_vib
    # Orbital order: (-2,-2), (-2,+2), (+2,-2), (+2,+2); spins: S=0 (two_S=0), S=1 (two_S=2).
    values = np.zeros((r_X.size, 2, 4, 4), dtype=np.complex128)
    for spin_idx, scale in enumerate((1.0, 0.85)):
        for orb in range(4):
            values[:, spin_idx, orb, orb] = scale * base
        # W_{(-2,-2),(+2,+2)}(phi) = c * exp(i*phi) satisfies both reflection and X<->Y exchange symmetry.
        coup = 0.05 * scale * radial * np.sin(theta_X) * np.sin(theta_Y) * np.exp(1.0j * phi)
        values[:, spin_idx, 0, 3] = coup
        values[:, spin_idx, 3, 0] = coup.conj()
    return values


# Expose the potential to the TOML runner.
pes = ticc.SpinResolvedPES(
    interaction=ohoh_model_interaction,
    two_total_spins=(0, 2),
    orbital_states=ticc.orbital_product_states(monomer_X=(-2, 2), monomer_Y=(-2, 2)),
    monomer_X=oh_potential,
    monomer_Y=oh_potential,
)
