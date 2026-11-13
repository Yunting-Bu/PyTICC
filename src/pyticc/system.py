from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Protocol

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.monomer.delves import DelvesMonomer
from pyticc.constants import AMU2AU
from pyticc.magnetic import EleNucDD
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.diabatic import DiabaticPESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved_atom_atom import SpinResolvedAtomAtomPES
from pyticc.pes.spin_resolved_atom_diatom import SpinResolvedAtomDiatomPES
from pyticc.pes.spin_resolved_diatom_diatom import (
    SpinResolvedDiatomDiatomPES,
    allowed_total_spins,
    orbital_product_states,
)
from pyticc.pes.total import TotalPES

if TYPE_CHECKING:
    from pyticc.fine_structure.atom import FSAtomBasis
    from pyticc.hyperfine_structure.monomer import HFSMonomerBasis

# ----------------------------------------------------------------------------------------
# Mass
ELEMENT_MASS_AMU: dict[str, float] = {
    "H": 1.00782503223,
    "D": 2.01410177812,
    "T": 3.0160492779,
    "He": 4.00260325413,
    "Li": 7.016003466,
    "Be": 9.012183065,
    "B": 11.00930536,
    "C": 12.0,  # C-12, exactly 12 u by definition (IUPAC)
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Ne": 19.9924401762,
    "Na": 22.9897692820,
    "Mg": 23.985041697,
    "Al": 27.98153853,
    "Si": 27.97692653465,
    "P": 30.97376199842,
    "S": 31.97376199842,
    "Cl": 34.968852682,
    "Ar": 39.9623831237,
    "K": 38.9637064864,
    "Ca": 39.962590863,
    "Rb": 86.909180531,
}
# ----------------------------------------------------------------------------------------

ELEMENT_MASS_AU: dict[str, float] = {symbol: mass * AMU2AU for symbol, mass in ELEMENT_MASS_AMU.items()}


SUPPORTED_ELEMENT_SYMBOLS = tuple(ELEMENT_MASS_AU)


# ----------------------------------------------------------------------------------------
def element_mass_au(symbol: str) -> float:
    """
    Get the atomic mass of one supported element in atomic units.

    Inputs:
        symbol: str - element symbol (e.g., "H", "D", "He", "Li", "C", "N", "O", "F", "S", "Cl", "Ar", "K", "Rb")

    Returns:
        mass: float - atomic mass in atomic units
    """
    if symbol in ELEMENT_MASS_AU:
        return ELEMENT_MASS_AU[symbol]

    supported = ", ".join(SUPPORTED_ELEMENT_SYMBOLS)
    message = f"Unsupported element symbol {symbol!r}. Supported: {supported}"
    logger.error(message)
    raise ValueError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def element_masses_au(*symbols: str) -> tuple[float, ...]:
    """
    Get the atomic masses of several supported elements in atomic units.

    Inputs:
        symbols: str - element symbols in the requested output order

    Returns:
        masses: tuple[float, ...] - atomic masses in the same order as symbols
    """
    return tuple(element_mass_au(symbol) for symbol in symbols)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def reduced_mass(mass1: float, mass2: float) -> float:
    r"""
    Get the reduced mass for two positive masses.

    Formula:
        \mu = m1 * m2 / (m1 + m2)

    Inputs:
        m1: float - mass of the first particle (must be positive)
        m2: float - mass of the second particle (must be positive)

    Returns:
        \mu: float - reduced mass of the two particles
    """
    m1 = float(mass1)
    m2 = float(mass2)
    return m1 * m2 / (m1 + m2)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
class MonomerType(Enum):
    ATOM = "1"
    DIATOM = "2"
    TRIATOM = "3"


# ----------------------------------------------------------------------------------------
class Approx(Enum):
    EXACT = "exact"
    CS = "cs"
    NNCC = "nncc"


# ----------------------------------------------------------------------------------------
class ScatteringType(Enum):
    """Supported scattering geometries and potential representations."""

    ATOM_DIATOM = "A+BC"
    ATOM_DIATOM_ELECTRIC = "A+BC_electric"
    ATOM_DIATOM_FINE_STRUCTURE = "A+BC_fine_structure"
    ATOM_ATOM_FINE_STRUCTURE = "A+B_fine_structure"
    ATOM_DIATOM_BOTH_FS = "A+BC_both_fs"
    ATOM_DIATOM_DIABATIC = "A+BC_diabatic"
    ATOM_DIATOM_DELVES = "A+BC_Delves"
    DIATOM_DIATOM = "AB+CD"
    DIATOM_DIATOM_FINE_STRUCTURE = "AB+CD_fine_structure"
    DIATOM_DIATOM_HYPERFINE = "AB+CD_hyperfine"
    ATOM_TRIATOM = "A+BCD"


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MolInnerState:
    j: int
    v: int | None = None
    t: int | None = None
    Eint: float = 0.0
    electronic_state: int | None = None


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
class MonomerSpec(Protocol):
    @property
    def type(self) -> MonomerType:
        """Return the monomer structural type."""
        ...

    def mis_iter(self, E_cut: float) -> Iterator[MolInnerState]:
        """Iterate over internal states below the requested energy cutoff."""
        ...

    def energy(self, mis: MolInnerState, K: int) -> float:
        """Return the internal energy of a state in one helicity block."""
        ...

    def allows_K(self, mis: MolInnerState, K: int) -> bool:
        """Return whether a state exists in the requested helicity block."""
        ...


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
class ElectricMonomerSpec(Protocol):
    @property
    def m_values(self) -> tuple[int, ...]:
        """Return available space-fixed monomer projections."""
        ...

    def relative_energies(self, m: int) -> NDArray[np.float64]:
        """Return dressed energies for one space-fixed projection."""
        ...


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
class FineStructureMonomerSpec(Protocol):
    @property
    def energy_zero(self) -> float:
        """Return the fine-structure threshold zero in atomic units."""
        ...

    @property
    def two_lambda_abs(self) -> int:
        """Return twice the absolute electronic orbital projection."""
        ...

    @property
    def two_S(self) -> int:
        """Return twice the electronic spin."""
        ...


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
class ChannelBasisSpec(Protocol):
    @property
    def n_channel(self) -> int:
        """Return the number of prepared scattering channels."""
        ...

    @property
    def E_int(self) -> NDArray[np.float64]:
        """Return channel thresholds with shape (n_channel,)."""
        ...

    @property
    def molecule_exchange(self) -> int:
        """Return the complete-molecule exchange block, or zero if unused."""
        ...


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """
    Selection rules and truncations used to construct scattering channels.

    A scalar ``vmin`` or ``exchange_parity`` applies to every electronic state.
    A tuple supplies one value per diabatic electronic state.

    Members:
        vmin_X: int | tuple[int,...] - smallest retained vibrational quantum
            number of monomer X
        vmin_Y: int | tuple[int,...] - smallest retained vibrational quantum
            number of monomer Y
        exchange_parity_X: int | tuple[int,...] - rotational exchange parity of
            monomer X: -1 odd j, 0 every j, or 1 even j
        exchange_parity_Y: int | tuple[int,...] - rotational exchange parity of
            monomer Y: -1 odd j, 0 every j, or 1 even j; this is ABC ``jpar``
            for a Delves 1+2 calculation
        E_X_cut: float - X-monomer internal-energy cutoff in atomic units
        E_Y_cut: float - Y-monomer internal-energy cutoff in atomic units; this
            is ABC ``emax`` for a Delves 1+2 calculation
        K_cut: int | None - maximum retained helicity, or None to retain every
            angular-momentum-allowed K
    """

    vmin_X: int | tuple[int, ...] = 0
    vmin_Y: int | tuple[int, ...] = 0
    exchange_parity_X: int | tuple[int, ...] = 0
    exchange_parity_Y: int | tuple[int, ...] = 0
    E_X_cut: float = math.inf
    E_Y_cut: float = math.inf
    K_cut: int | None = None

    def __post_init__(self) -> None:
        for name, values in (("vmin_X", self.vmin_X), ("vmin_Y", self.vmin_Y)):
            selected = (values,) if isinstance(values, int) else values
            if not selected or any(value < 0 for value in selected):
                message = f"{name} must contain non-negative integers, but got {values!r}"
                logger.error(message)
                raise ValueError(message)
        for name, values in (
            ("exchange_parity_X", self.exchange_parity_X),
            ("exchange_parity_Y", self.exchange_parity_Y),
        ):
            selected = (values,) if isinstance(values, int) else values
            if not selected or any(value not in (-1, 0, 1) for value in selected):
                message = f"{name} must contain only -1, 0, or 1, but got {values!r}"
                logger.error(message)
                raise ValueError(message)
        if any(np.isnan(value) or np.isneginf(value) for value in (self.E_X_cut, self.E_Y_cut)):
            message = f"Energy cutoffs must be finite or positive infinity, but got E_X_cut={self.E_X_cut}, E_Y_cut={self.E_Y_cut}"
            logger.error(message)
            raise ValueError(message)
        if self.K_cut is not None and self.K_cut < 0:
            message = f"K_cut must be non-negative, but got K_cut={self.K_cut}"
            logger.error(message)
            raise ValueError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ScattSystem:
    """Physical definition of one scattering block.

    Members:
        monomer_X: MonomerSpec | FSAtomBasis | FineStructureMonomerSpec |
            DelvesMonomer - first monomer internal-state model, or physical
            Delves monomer information
        monomer_Y: MonomerSpec | FSAtomBasis | ElectricMonomerSpec | FineStructureMonomerSpec | HFSMonomerBasis | None -
            second monomer internal-state model; None for a Delves calculation
        scattering_type: ScatteringType | None - internally resolved scattering
            geometry and potential representation; None only for low-level construction
        Jtot: int | None - conserved total angular momentum for a field-free
            closed-shell calculation
        two_J: int | None - twice the conserved total angular momentum for a
            fine-structure calculation
        system_parity: int | None - conserved total parity for a field-free
            calculation, -1 or 1
        M: int | None - conserved projection on the SF electric-field axis for
            an electric-field calculation
        approx: Approx - exact CC, CS, or NNCC approximation
        K_delta: int - neighboring-K range used by NNCC
        potential: PESWrapper | LambdaPES | DiabaticPESWrapper |
            SpinResolvedDiatomDiatomPES | SpinResolvedAtomDiatomPES | SpinResolvedAtomAtomPES | None -
            interaction PES for a nonreactive calculation
        total_potential: TotalPES | None - scalar total three-body PES for a
            Delves reactive calculation
        reduced_mass: float | None - collision reduced mass in atomic units
        dd_ele_ele_coeff: float | None - electronic-spin dipole coefficient,
            Hartree bohr^3; None uses the legacy value or zero
        magnetic_dipole_coefficient: float | None - compatibility alias for
            dd_ele_ele_coeff; conflicting explicitly supplied values are rejected
        dd_ele_nuc: EleNucDD | None - complete point-ele/nuc coupling in two-HFS
            diatom scattering; includes both directions and all physical nuclei
        channel_spec: ChannelSpec | None - channel selections used to prepare
            ``basis``; None is allowed only for low-level direct construction
        basis: ChannelBasisSpec | None - channel basis prepared together with
            the system; direct construction may leave it unset for low-level use
        molecule_exchange: int - complete-molecule exchange eigenvalue +/-1,
            or 0 for labeled channels; exact AB+CD, including FS/HFS
    """

    monomer_X: MonomerSpec | FSAtomBasis | FineStructureMonomerSpec | HFSMonomerBasis | DelvesMonomer
    monomer_Y: MonomerSpec | FSAtomBasis | ElectricMonomerSpec | FineStructureMonomerSpec | HFSMonomerBasis | None = None
    scattering_type: ScatteringType | None = None
    Jtot: int | None = None
    two_J: int | None = None
    system_parity: int | None = None
    M: int | None = None
    approx: Approx = Approx.EXACT
    K_delta: int = 1
    potential: (
        PESWrapper | LambdaPES | DiabaticPESWrapper | SpinResolvedDiatomDiatomPES | SpinResolvedAtomDiatomPES | SpinResolvedAtomAtomPES | None
    ) = None
    total_potential: TotalPES | None = None
    reduced_mass: float | None = None
    magnetic_dipole_coefficient: float | None = None
    channel_spec: ChannelSpec | None = None
    basis: ChannelBasisSpec | None = None
    molecule_exchange: int = 0
    dd_ele_ele_coeff: float | None = None
    dd_ele_nuc: EleNucDD | None = None

    def __post_init__(self) -> None:
        legacy, canonical = self.magnetic_dipole_coefficient, self.dd_ele_ele_coeff
        if legacy is not None and canonical is not None and legacy != canonical:
            raise ValueError("Conflicting dd_ele_ele_coeff and legacy magnetic_dipole_coefficient")
        coefficient = float(legacy if canonical is None and legacy is not None else (0.0 if canonical is None else canonical))
        if not np.isfinite(coefficient):
            raise ValueError("dd_ele_ele_coeff must be finite")
        object.__setattr__(self, "dd_ele_ele_coeff", coefficient)
        object.__setattr__(self, "magnetic_dipole_coefficient", coefficient)
        if self.dd_ele_nuc is not None:
            if not isinstance(self.dd_ele_nuc, EleNucDD):
                raise TypeError("dd_ele_nuc must be an EleNucDD configuration")
            if self.scattering_type is not ScatteringType.DIATOM_DIATOM_HYPERFINE:
                raise ValueError("dd_ele_nuc requires two HFS monomers and a hyperfine scattering system")
        if isinstance(self.molecule_exchange, bool) or not isinstance(self.molecule_exchange, int) or self.molecule_exchange not in (-1, 0, 1):
            raise ValueError("molecule_exchange must be -1, 0, or 1")
        if self.molecule_exchange:
            if self.scattering_type not in (
                None,
                ScatteringType.DIATOM_DIATOM,
                ScatteringType.DIATOM_DIATOM_FINE_STRUCTURE,
                ScatteringType.DIATOM_DIATOM_HYPERFINE,
            ):
                raise ValueError("molecule_exchange currently supports only AB+CD with or without fine structure")
            if self.approx is not Approx.EXACT:
                raise ValueError("molecule_exchange currently supports only exact CC, not CS/NNCC")
            if self.monomer_X is not self.monomer_Y:
                raise ValueError("molecule_exchange requires the same diatomic monomer basis object for X and Y")
            fine_structure = self.scattering_type in (ScatteringType.DIATOM_DIATOM_FINE_STRUCTURE, ScatteringType.DIATOM_DIATOM_HYPERFINE)
            if not fine_structure and getattr(self.monomer_X, "type", None) is not MonomerType.DIATOM:
                raise ValueError("molecule_exchange requires the same diatomic monomer basis object for X and Y")
            if not fine_structure and self.potential is not None and not isinstance(self.potential, PESWrapper):
                raise ValueError("molecule_exchange requires a scalar PESWrapper")
        if self.scattering_type is ScatteringType.DIATOM_DIATOM_HYPERFINE:
            if self.approx is not Approx.EXACT:
                raise ValueError("Hyperfine scattering currently requires exact CC with complete K ladders")
            if self.dd_ele_ele_coeff != 0.0:
                raise ValueError("dd_ele_ele is not implemented for hyperfine scattering; use dd_ele_nuc for electronic-nuclear coupling")
        if self.Jtot is not None and self.Jtot < 0:
            message = f"Invalid Jtot {self.Jtot}. Must be non-negative."
            logger.error(message)
            raise ValueError(message)
        if self.two_J is not None and self.two_J < 0:
            message = f"Invalid two_J {self.two_J}. Must be non-negative."
            logger.error(message)
            raise ValueError(message)
        if self.Jtot is not None and self.two_J is not None:
            message = "Specify Jtot for closed-shell channels or two_J for fine-structure channels, not both"
            logger.error(message)
            raise ValueError(message)
        if self.system_parity is not None and self.system_parity not in (-1, 1):
            message = f"Invalid system_parity {self.system_parity}. Must be -1 or 1."
            logger.error(message)
            raise ValueError(message)
        if self.K_delta < 1:
            message = f"Invalid K_delta {self.K_delta}. Must be positive."
            logger.error(message)
            raise ValueError(message)
        if self.reduced_mass is not None and self.reduced_mass <= 0.0:
            message = f"Invalid reduced_mass {self.reduced_mass}. Must be positive."
            logger.error(message)
            raise ValueError(message)
        if not np.isfinite(self.magnetic_dipole_coefficient):
            message = f"magnetic_dipole_coefficient must be finite, but got {self.magnetic_dipole_coefficient}"
            logger.error(message)
            raise ValueError(message)

    @property
    def n_channel(self) -> int:
        """Return the number of channels prepared for this system."""
        if self.basis is None:
            message = "Scattering channels have not been prepared; use build_ScattSystem"
            logger.error(message)
            raise ValueError(message)
        return self.basis.n_channel


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _infer_scattering_type(
    monomer_X: MonomerSpec | FSAtomBasis | FineStructureMonomerSpec | HFSMonomerBasis | DelvesMonomer,
    monomer_Y: MonomerSpec | FSAtomBasis | ElectricMonomerSpec | FineStructureMonomerSpec | HFSMonomerBasis | None = None,
    *,
    total_potential: TotalPES | None = None,
) -> ScatteringType:
    """Infer the internal scattering implementation from prepared monomers."""
    from pyticc.basis.monomer import AtomSpec, DiabaticDiatomBasis, DiatomElectricBasis
    from pyticc.fine_structure.atom import FSAtomBasis
    from pyticc.fine_structure.channel import FSMonomerBasis
    from pyticc.hyperfine_structure.monomer import HFSMonomerBasis

    if isinstance(monomer_X, DelvesMonomer):
        if monomer_Y is not None or not isinstance(total_potential, TotalPES):
            message = "A DelvesMonomer can be inferred only with monomer_Y=None and a TotalPES"
            logger.error(message)
            raise TypeError(message)
        return ScatteringType.ATOM_DIATOM_DELVES
    if isinstance(monomer_X, FSAtomBasis) and isinstance(monomer_Y, FSAtomBasis):
        return ScatteringType.ATOM_ATOM_FINE_STRUCTURE
    if isinstance(monomer_X, FSAtomBasis) and isinstance(monomer_Y, FSMonomerBasis):
        return ScatteringType.ATOM_DIATOM_BOTH_FS
    if isinstance(monomer_X, AtomSpec) and isinstance(monomer_Y, FSMonomerBasis):
        return ScatteringType.ATOM_DIATOM_FINE_STRUCTURE
    if isinstance(monomer_X, HFSMonomerBasis) and isinstance(monomer_Y, HFSMonomerBasis):
        return ScatteringType.DIATOM_DIATOM_HYPERFINE
    if isinstance(monomer_X, FSMonomerBasis) and isinstance(monomer_Y, FSMonomerBasis):
        return ScatteringType.DIATOM_DIATOM_FINE_STRUCTURE
    if isinstance(monomer_X, AtomSpec) and isinstance(monomer_Y, DiatomElectricBasis):
        return ScatteringType.ATOM_DIATOM_ELECTRIC
    if isinstance(monomer_X, AtomSpec) and isinstance(monomer_Y, DiabaticDiatomBasis):
        return ScatteringType.ATOM_DIATOM_DIABATIC
    if isinstance(monomer_X, AtomSpec) and getattr(monomer_Y, "type", None) is MonomerType.DIATOM:
        return ScatteringType.ATOM_DIATOM
    if getattr(monomer_X, "type", None) is MonomerType.DIATOM and getattr(monomer_Y, "type", None) is MonomerType.DIATOM:
        return ScatteringType.DIATOM_DIATOM
    if isinstance(monomer_X, AtomSpec) and getattr(monomer_Y, "type", None) is MonomerType.TRIATOM:
        return ScatteringType.ATOM_TRIATOM

    message = f"Unsupported scattering monomer combination: monomer_X={type(monomer_X).__name__}, monomer_Y={type(monomer_Y).__name__}"
    logger.error(message)
    raise TypeError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def build_ScattSystem(
    monomer_X: MonomerSpec | FSAtomBasis | FineStructureMonomerSpec | HFSMonomerBasis | DelvesMonomer,
    monomer_Y: MonomerSpec | FSAtomBasis | ElectricMonomerSpec | FineStructureMonomerSpec | HFSMonomerBasis | None = None,
    *,
    Jtot: int | None = None,
    two_J: int | None = None,
    system_parity: int | None = None,
    M: int | None = None,
    channel: ChannelSpec | None = None,
    jmax: int | None = None,
    lmax: int | None = None,
    approx: Approx = Approx.EXACT,
    K_delta: int = 1,
    potential: PESWrapper
    | LambdaPES
    | DiabaticPESWrapper
    | SpinResolvedDiatomDiatomPES
    | SpinResolvedAtomDiatomPES
    | SpinResolvedAtomAtomPES
    | None = None,
    total_potential: TotalPES | None = None,
    reduced_mass: float | None = None,
    magnetic_dipole_coefficient: float | None = None,
    molecule_exchange: int = 0,
    dd_ele_ele_coeff: float | None = None,
    dd_ele_nuc: EleNucDD | None = None,
) -> ScattSystem:
    """
    Build a scattering system and its channel basis in one step.

    Inputs:
        monomer_X: MonomerSpec | FSAtomBasis | FineStructureMonomerSpec |
            DelvesMonomer - prepared first monomer, or physical Delves monomer
            information
        monomer_Y: MonomerSpec | FSAtomBasis | ElectricMonomerSpec | FineStructureMonomerSpec | HFSMonomerBasis | None -
            prepared second monomer; None for a Delves calculation
        Jtot: int | None - conserved total angular momentum for a field-free block
        two_J: int | None - twice conserved total angular momentum for a
            fine-structure or hyperfine block; two_J=2J
        system_parity: int | None - conserved field-free total parity, -1 or 1
        M: int | None - conserved SF projection for an electric-field block
        channel: ChannelSpec | None - vibrational, exchange-parity, energy, and
            helicity selections used to construct channels
        jmax: int | None - largest diatomic rotational quantum number for a
            Delves channel basis
        lmax: int | None - largest end-over-end angular momentum for an
            electric-field block
        approx: Approx - exact CC, CS, or NNCC approximation
        K_delta: int - neighboring-K range used by NNCC
        potential: PESWrapper | LambdaPES | DiabaticPESWrapper |
            SpinResolvedDiatomDiatomPES | SpinResolvedAtomDiatomPES | SpinResolvedAtomAtomPES | None -
            interaction PES
        total_potential: TotalPES | None - Delves scalar total three-body PES
        reduced_mass: float | None - collision reduced mass in atomic units
        dd_ele_ele_coeff: float | None - electronic-spin dipole coefficient,
            Hartree bohr^3; None selects zero or the legacy alias
        magnetic_dipole_coefficient: float | None - legacy alias; two supplied
            different values are rejected
        dd_ele_nuc: EleNucDD | None - complete electronic/nuclear point-DD
            configuration for two hyperfine diatoms; None disables this term
        molecule_exchange: int - 0 keeps labeled channels; +/-1 selects a
            complete-molecule exchange block of exact AB+CD, with or without
            fine or hyperfine structure.
            Reuse the same monomer object for X and Y. No nuclear-spin
            statistical weights are inferred.

    Returns:
        system: ScattSystem - physical system containing its prepared channels
    """
    from pyticc.basis.channel import ChannelBasis, ChannelBasisElectricSF, build_ChannelBasis, build_ChannelBasisElectricSF
    from pyticc.basis.monomer import AtomSpec, DiatomElectricBasis
    from pyticc.fine_structure.atom import FSAtomBasis
    from pyticc.fine_structure.atom_diatom import FSAtomDiatomBasis, build_fs_atom_diatom_channels
    from pyticc.fine_structure.channel import FSChannelBasis, FSMonomerBasis, build_fs_channels
    from pyticc.fine_structure.diatom_diatom import FSDiatomDiatomBasis, build_fs_diatom_diatom_channels
    from pyticc.hyperfine_structure import HFSMonomerBasis, build_hfs_diatom_diatom_channels
    from pyticc.match.hyperfine import get_Bmat_HFS_DiatomDiatom_BF_to_SF
    from pyticc.pes.spin_resolved_atom_diatom import SpinResolvedAtomDiatomPES, atom_diatom_orbital_states

    selected_type = _infer_scattering_type(
        monomer_X,
        monomer_Y,
        total_potential=total_potential,
    )

    channel_spec = ChannelSpec() if channel is None else channel
    system = ScattSystem(
        scattering_type=selected_type,
        monomer_X=monomer_X,
        monomer_Y=monomer_Y,
        Jtot=Jtot,
        two_J=two_J,
        system_parity=system_parity,
        M=M,
        approx=approx,
        K_delta=K_delta,
        potential=potential,
        total_potential=total_potential,
        reduced_mass=reduced_mass,
        magnetic_dipole_coefficient=magnetic_dipole_coefficient,
        dd_ele_ele_coeff=dd_ele_ele_coeff,
        dd_ele_nuc=dd_ele_nuc,
        molecule_exchange=molecule_exchange,
        channel_spec=channel_spec,
    )

    if selected_type is ScatteringType.ATOM_DIATOM_DELVES:
        from pyticc.basis.delves import build_delves_channels
        from pyticc.basis.monomer.delves import build_delves_diatom_basis
        from pyticc.matrix.delves import asymptotic_potential

        if not isinstance(monomer_X, DelvesMonomer):
            message = "A+BC_Delves requires a DelvesMonomer as monomer_X"
            logger.error(message)
            raise TypeError(message)
        if monomer_Y is not None:
            message = "Delves system construction accepts one prepared three-arrangement monomer object"
            logger.error(message)
            raise TypeError(message)
        if Jtot is None or system_parity is None:
            message = "Delves system construction requires Jtot and system_parity"
            logger.error(message)
            raise ValueError(message)
        if not isinstance(total_potential, TotalPES):
            message = "Delves system construction requires total_potential to be a TotalPES"
            logger.error(message)
            raise TypeError(message)
        if jmax is None or jmax < 0:
            message = f"Delves system construction requires non-negative jmax, but got {jmax}"
            logger.error(message)
            raise ValueError(message)
        if not np.isfinite(channel_spec.E_Y_cut):
            message = f"Delves system construction requires finite channel.E_Y_cut, but got {channel_spec.E_Y_cut}"
            logger.error(message)
            raise ValueError(message)
        if not isinstance(channel_spec.exchange_parity_Y, int):
            message = "Delves system construction requires scalar channel.exchange_parity_Y"
            logger.error(message)
            raise TypeError(message)
        if potential is not None:
            message = "Delves system construction uses total_potential, not the nonreactive interaction potential"
            logger.error(message)
            raise ValueError(message)
        if reduced_mass is not None:
            message = "Delves hyperradial mass is derived from the three atomic masses; do not provide reduced_mass"
            logger.error(message)
            raise ValueError(message)
        if approx is not Approx.EXACT:
            message = "Delves reactive scattering currently supports only exact coupled channels"
            logger.error(message)
            raise ValueError(message)
        native_total_potential = total_potential
        shifted_total_potential = native_total_potential
        if monomer_X.energy_zero != 0.0:
            shifted_total_potential = TotalPES(lambda bonds: native_total_potential(bonds) - monomer_X.energy_zero)
        diatom_basis = build_delves_diatom_basis(
            asymptotic_potential(shifted_total_potential, monomer_X.mass),
            monomer_X.mass,
            jmax=jmax,
            E_max=channel_spec.E_Y_cut,
            energy_zero=monomer_X.energy_zero,
        )
        K_cut = jmax if channel_spec.K_cut is None else channel_spec.K_cut
        delves_basis = build_delves_channels(
            diatom_basis,
            Jtot=Jtot,
            system_parity=system_parity,
            exchange_parity=channel_spec.exchange_parity_Y,
            K_cut=K_cut,
        )
        return replace(system, basis=delves_basis)

    if monomer_Y is None:
        message = "Nonreactive system construction requires two prepared monomers"
        logger.error(message)
        raise ValueError(message)
    if total_potential is not None:
        message = "Nonreactive system construction uses potential, not total_potential"
        logger.error(message)
        raise ValueError(message)

    if selected_type is ScatteringType.DIATOM_DIATOM_HYPERFINE:
        if not isinstance(monomer_X, HFSMonomerBasis) or not isinstance(monomer_Y, HFSMonomerBasis):
            raise TypeError("AB+CD_hyperfine requires two HFSMonomerBasis monomers")
        if two_J is None or system_parity is None:
            raise ValueError("AB+CD_hyperfine requires two_J and system_parity")
        if not isinstance(potential, PESWrapper | SpinResolvedDiatomDiatomPES):
            raise TypeError("AB+CD_hyperfine requires a scalar PESWrapper or SpinResolvedDiatomDiatomPES")
        if M is not None:
            raise ValueError("Field-free hyperfine scattering uses two_J and system_parity, not M")
        if any(value != 0 for value in (channel_spec.vmin_X, channel_spec.vmin_Y, channel_spec.exchange_parity_X, channel_spec.exchange_parity_Y)):
            raise ValueError("Select hyperfine vibrational manifolds and nuclear statistics in the monomer, not ChannelSpec")
        if isinstance(potential, SpinResolvedDiatomDiatomPES):
            fs_X, fs_Y = monomer_X.fine_structure, monomer_Y.fine_structure
            expected_spins = allowed_total_spins(fs_X.two_S, fs_Y.two_S)
            expected_orbitals = orbital_product_states(fs_X.two_lambda_abs, fs_Y.two_lambda_abs)
            if len(potential.two_total_spins) != len(expected_spins) or set(potential.two_total_spins) != set(expected_spins):
                raise ValueError("HFS PES requires all allowed total electronic spin surfaces exactly once")
            if len(potential.orbital_states) != len(expected_orbitals) or set(potential.orbital_states) != set(expected_orbitals):
                raise ValueError("HFS PES requires the complete signed-Lambda orbital product space exactly once")
        hfs_basis = build_hfs_diatom_diatom_channels(
            monomer_X,
            monomer_Y,
            two_J,
            system_parity,
            E_X_cut=channel_spec.E_X_cut,
            E_Y_cut=channel_spec.E_Y_cut,
            two_K_cut=None if channel_spec.K_cut is None else 2 * channel_spec.K_cut,
            molecule_exchange=molecule_exchange,
        )
        if hfs_basis.n_channel:
            get_Bmat_HFS_DiatomDiatom_BF_to_SF(hfs_basis)
        return replace(system, basis=hfs_basis)

    if selected_type is ScatteringType.DIATOM_DIATOM_FINE_STRUCTURE:
        if not isinstance(monomer_X, FSMonomerBasis) or not isinstance(monomer_Y, FSMonomerBasis):
            message = "AB+CD_fine_structure requires two FSMonomerBasis monomers"
            logger.error(message)
            raise TypeError(message)
        if two_J is None or system_parity is None:
            message = "AB+CD_fine_structure system construction requires two_J and system_parity"
            logger.error(message)
            raise ValueError(message)
        if not isinstance(potential, PESWrapper | SpinResolvedDiatomDiatomPES):
            message = "AB+CD_fine_structure requires a scalar PESWrapper or SpinResolvedDiatomDiatomPES"
            logger.error(message)
            raise TypeError(message)
        if isinstance(potential, SpinResolvedDiatomDiatomPES):
            expected_spins = allowed_total_spins(monomer_X.two_S, monomer_Y.two_S)
            if set(potential.two_total_spins) != set(expected_spins):
                message = f"Spin-resolved PES total spins {potential.two_total_spins} do not match required {expected_spins}"
                logger.error(message)
                raise ValueError(message)
            expected_orbitals = orbital_product_states(monomer_X.two_lambda_abs, monomer_Y.two_lambda_abs)
            if set(potential.orbital_states) != set(expected_orbitals):
                message = "Spin-resolved PES orbital_states do not match the two monomer signed-Lambda manifolds"
                logger.error(message)
                raise ValueError(message)
        two_K_cut = None if channel_spec.K_cut is None else 2 * channel_spec.K_cut
        basis: ChannelBasis | ChannelBasisElectricSF | FSChannelBasis | FSAtomDiatomBasis | FSDiatomDiatomBasis = build_fs_diatom_diatom_channels(
            monomer_X,
            monomer_Y,
            two_J=two_J,
            system_parity=system_parity,
            E_X_cut=channel_spec.E_X_cut,
            E_Y_cut=channel_spec.E_Y_cut,
            two_K_cut=two_K_cut,
            molecule_exchange=molecule_exchange,
        )
    elif selected_type is ScatteringType.ATOM_DIATOM_FINE_STRUCTURE:
        if not isinstance(monomer_X, AtomSpec) or not isinstance(monomer_Y, FSMonomerBasis):
            message = "A+BC_fine_structure requires AtomSpec and FSMonomerBasis monomers"
            logger.error(message)
            raise TypeError(message)
        if two_J is None or system_parity is None:
            message = "Fine-structure system construction requires two_J and system_parity"
            logger.error(message)
            raise ValueError(message)
        if not isinstance(potential, LambdaPES):
            message = "Fine-structure system construction requires a LambdaPES"
            logger.error(message)
            raise TypeError(message)
        two_K_cut = None if channel_spec.K_cut is None else 2 * channel_spec.K_cut
        basis = build_fs_channels(
            monomer_Y,
            two_J=two_J,
            system_parity=system_parity,
            E_cut=channel_spec.E_Y_cut,
            two_K_cut=two_K_cut,
        )
    elif selected_type is ScatteringType.ATOM_ATOM_FINE_STRUCTURE:
        from pyticc.fine_structure.atom_atom import build_fs_atom_atom_channels

        if not isinstance(monomer_X, FSAtomBasis) or not isinstance(monomer_Y, FSAtomBasis):
            raise TypeError("A+B_fine_structure requires two FSAtomBasis monomers")
        if two_J is None or system_parity is None:
            raise ValueError("Atomic scattering requires two_J and system_parity")
        if not isinstance(potential, SpinResolvedAtomAtomPES):
            raise TypeError("Atomic scattering requires SpinResolvedAtomAtomPES")
        if reduced_mass is None or not np.isfinite(reduced_mass) or reduced_mass <= 0:
            raise ValueError("Atomic scattering requires a positive reduced_mass in atomic units")
        if molecule_exchange:
            raise ValueError("Atomic exchange adaptation is not implemented; use labeled atoms")
        potential.validate_basis(monomer_X.two_L, monomer_X.two_S, monomer_Y.two_L, monomer_Y.two_S)
        two_K_cut = None if channel_spec.K_cut is None else 2 * channel_spec.K_cut
        basis = build_fs_atom_atom_channels(
            monomer_X,
            monomer_Y,
            two_J,
            system_parity,
            E_X_cut=channel_spec.E_X_cut,
            E_Y_cut=channel_spec.E_Y_cut,
            two_K_cut=two_K_cut,
        )
    elif selected_type is ScatteringType.ATOM_DIATOM_BOTH_FS:
        if not isinstance(monomer_X, FSAtomBasis) or not isinstance(monomer_Y, FSMonomerBasis):
            message = "A+BC_both_fs requires FSAtomBasis and FSMonomerBasis monomers"
            logger.error(message)
            raise TypeError(message)
        if two_J is None or system_parity is None:
            message = "A+BC_both_fs system construction requires two_J and system_parity"
            logger.error(message)
            raise ValueError(message)
        if not isinstance(potential, SpinResolvedAtomDiatomPES):
            message = "A+BC_both_fs requires a SpinResolvedAtomDiatomPES"
            logger.error(message)
            raise TypeError(message)
        expected_spins = allowed_total_spins(monomer_X.two_S, monomer_Y.two_S)
        if set(potential.two_total_spins) != set(expected_spins):
            message = f"Spin-resolved PES total spins {potential.two_total_spins} do not match required {expected_spins}"
            logger.error(message)
            raise ValueError(message)
        expected_orbitals = atom_diatom_orbital_states(monomer_X.two_L, monomer_Y.two_lambda_abs)
        if set(potential.orbital_states) != set(expected_orbitals):
            message = "Spin-resolved PES orbital_states do not match the atomic L manifold and the molecular signed-Lambda manifold"
            logger.error(message)
            raise ValueError(message)
        two_K_cut = None if channel_spec.K_cut is None else 2 * channel_spec.K_cut
        basis = build_fs_atom_diatom_channels(
            monomer_X,
            monomer_Y,
            two_J=two_J,
            system_parity=system_parity,
            E_X_cut=channel_spec.E_X_cut,
            E_Y_cut=channel_spec.E_Y_cut,
            two_K_cut=two_K_cut,
        )
    elif selected_type is ScatteringType.ATOM_DIATOM_ELECTRIC:
        if not isinstance(monomer_X, AtomSpec) or not isinstance(monomer_Y, DiatomElectricBasis):
            message = "A+BC_electric requires AtomSpec and DiatomElectricBasis monomers"
            logger.error(message)
            raise TypeError(message)
        if not isinstance(potential, PESWrapper):
            message = "A+BC_electric requires a scalar PESWrapper"
            logger.error(message)
            raise TypeError(message)
        if M is None or lmax is None:
            message = "Electric-field system construction requires M and lmax"
            logger.error(message)
            raise ValueError(message)
        basis = build_ChannelBasisElectricSF(
            monomer_Y,
            M=M,
            lmax=lmax,
            channel=channel_spec,
        )
    else:
        if Jtot is None or system_parity is None:
            message = "Field-free system construction requires Jtot and system_parity"
            logger.error(message)
            raise ValueError(message)
        basis = build_ChannelBasis(system, channel_spec)

    return replace(system, basis=basis)


# ----------------------------------------------------------------------------------------
