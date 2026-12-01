"""Physical constants and configurations for magnetic dipole-dipole interactions."""

from dataclasses import dataclass

import numpy as np

# NIST 2022 CODATA
ALPHA = 7.2973525643e-3
PROTON_MASS_AU = 1836.152673426
ELE_G = 2.00231930436092
PROTON_G = 5.5856946893
DD_ELE_NUC_COEFF = ALPHA**2 / (4.0 * PROTON_MASS_AU)
DD_ELE_ELE_COEFF = ALPHA**2 * ELE_G**2 / 4.0


def dd_ele_ele_coeff_au(g_S_X: float = ELE_G, g_S_Y: float = ELE_G) -> float:
    """Return C_dd = alpha_fs^2 * g_S_X * g_S_Y / 4 in Hartree * bohr^3."""
    return ALPHA**2 * float(g_S_X) * float(g_S_Y) / 4.0


@dataclass(frozen=True, slots=True)
class DDMonomer:
    r"""Magnetic moments and nuclear site masses for one atom (1 site) or diatom (2 sites).

    Formula:
        For an atom (1 site): d_1 = 0 (nucleus at monomer COM).
        For a diatom (2 sites): n points from site 2 to site 1, with
            d_1 = +m_2 r / (m_1 + m_2),  d_2 = -m_1 r / (m_1 + m_2).
        M = mu_ele / mu_B = -(g_orb L + g_spin S), mu_nuc,b / mu_N = g_b I_b.
    """

    masses: tuple[float, ...]
    nuc_g: tuple[float, ...]
    ele_g_spin: float = ELE_G
    ele_g_orb: float = 1.0

    def __post_init__(self) -> None:
        if len(self.masses) not in (1, 2) or len(self.nuc_g) != len(self.masses):
            raise ValueError("DDMonomer requires 1 (atom) or 2 (diatom) matching masses and nuc_g entries")
        if not np.all(np.isfinite((*self.masses, *self.nuc_g, self.ele_g_spin, self.ele_g_orb))) or min(self.masses) <= 0:
            raise ValueError("DD parameters must be finite and site masses strictly positive")
        object.__setattr__(self, "masses", tuple(float(x) for x in self.masses))
        object.__setattr__(self, "nuc_g", tuple(float(x) for x in self.nuc_g))

    @property
    def n_sites(self) -> int:
        return len(self.masses)

    @property
    def site_fractions(self) -> tuple[float, ...]:
        """Return signed COM displacement fractions (0.0,) for atom or (m2/(m1+m2), -m1/(m1+m2)) for diatom."""
        if len(self.masses) == 1:
            return (0.0,)
        first, second = self.masses
        return second / (first + second), -first / (first + second)


@dataclass(frozen=True, slots=True)
class EleNucDD:
    """Both directions (X->Y and Y->X) of the intermolecular electron-nuclear magnetic dipole operator."""

    monomer_X: DDMonomer
    monomer_Y: DDMonomer
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.monomer_X, DDMonomer) or not isinstance(self.monomer_Y, DDMonomer):
            raise TypeError("EleNucDD requires two DDMonomer objects")
        if not np.isfinite(self.scale):
            raise ValueError("DD scale must be finite")
