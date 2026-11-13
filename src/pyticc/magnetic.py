"""Physical inputs for intermolecular ele/nuc point-magnetic-dipole operators."""

from dataclasses import dataclass

import numpy as np

# NIST 2022 CODATA, https://physics.nist.gov/cuu/Constants/Table/allascii.txt
ALPHA = 7.2973525643e-3
PROTON_MASS_AU = 1836.152673426
ELE_G = 2.00231930436092
PROTON_G = 5.5856946893
DD_ELE_NUC_COEFF = ALPHA**2 / (4 * PROTON_MASS_AU)


@dataclass(frozen=True, slots=True)
class DDMonomer:
    r"""Magnetic moments and site masses for one fixed-isotope diatomic monomer.

    Formula:
        n points from nucleus 2 to nucleus 1 in the EXISTING molecular axis.
        Nuclear positions relative to the centre of mass are d_a n, with
        d_1=+m_2 r/(m_1+m_2), d_2=-m_1 r/(m_1+m_2).
        m_ele/mu_B=-(g_orb L+g_spin S), m_nuc,a/mu_N=g_a I_a.
        Angular momenta are dimensionless in hbar units. L is projected into
        the retained isolated-|Lambda| electronic space: only L_0=Lambda
        is retained, whereas every allowed S_0,S_+/-1 component is retained.
        Nuclear-spin labels remain those of the HFS monomer, not new channels.

    Members:
        masses: tuple[float,float] - positive site masses in electron masses;
            same physical site order as nuclear.two_spins and HFS constants
        nuc_g: tuple[float,float] - signed isotope g factors in nuclear magnetons
        ele_g_spin: float - positive electron spin g factor in the above sign
            convention, default free-electron 2022 CODATA value
        ele_g_orb: float - orbital g factor, default 1
    """

    masses: tuple[float, float]
    nuc_g: tuple[float, float]
    ele_g_spin: float = ELE_G
    ele_g_orb: float = 1.0

    def __post_init__(self) -> None:
        if len(self.masses) != 2 or len(self.nuc_g) != 2:
            raise ValueError("DDMonomer requires exactly two site masses and two nuclear g factors")
        if not np.all(np.isfinite((*self.masses, *self.nuc_g, self.ele_g_spin, self.ele_g_orb))) or min(self.masses) <= 0:
            raise ValueError("DD parameters must be finite and site masses strictly positive")
        object.__setattr__(self, "masses", tuple(float(x) for x in self.masses))
        object.__setattr__(self, "nuc_g", tuple(float(x) for x in self.nuc_g))

    @property
    def site_fractions(self) -> tuple[float, float]:
        r"""Return signed centre-of-mass displacement fractions.

        Formula:
            (fraction_1,fraction_2)=(m_2,-m_1)/(m_1+m_2),
            d_a=r*fraction_a; the unit vector n points from site 2 to 1.
            m_a are positive masses in electron masses and r is in bohr.

        Returns:
            fractions: tuple[float,float] - dimensionless values in site order
        """
        first, second = self.masses
        return second / (first + second), -first / (first + second)


@dataclass(frozen=True, slots=True)
class EleNucDD:
    r"""Both directions of the complete intermolecular electronic-nuclear DD.

    Formula:
        V_en=alpha^2/(4m_p) sum_(source,target) sum_(a in target)
          g_a [M_source.I_a-3(M_source.s_hat_a)(I_a.s_hat_a)]/s_a^3,
        M= m_ele/mu_B=-(g_orb L+g_spin S),
        s_a=x_target,a-x_source,COM.
        The ordered directions are (X,Y),(Y,X). Energies are Hartree,
        lengths bohr, m_p is the proton/electron mass ratio and alpha the
        fine-structure constant. All site terms, including nuclear-exchange
        symmetric and antisymmetric parts, are retained. FC is absent.
        The point-moment model is defined only with the source COM outside
        each target site's orientation sphere, R>max_a |d_a| on all retained
        vibrational nodes. This guarantees the closed angular formulas.

    Members:
        monomer_X,monomer_Y: DDMonomer - matching site/isotope input for X,Y
        scale: float - finite dimensionless multiplier, default physical 1;
            primarily useful for zero/weak-coupling validation
    """

    monomer_X: DDMonomer
    monomer_Y: DDMonomer
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.monomer_X, DDMonomer) or not isinstance(self.monomer_Y, DDMonomer):
            raise TypeError("EleNucDD requires two DDMonomer objects")
        if not np.isfinite(self.scale):
            raise ValueError("DD scale must be finite")
