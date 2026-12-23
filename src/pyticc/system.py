from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum
from numbers import Integral
from typing import TYPE_CHECKING, Protocol

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.monomer.delves import DelvesMonomer
from pyticc.constants import AMU2AU
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.diabatic import DiabaticPESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES
from pyticc.pes.total import TotalPES
from pyticc.spin.interactions import EleNucDD

if TYPE_CHECKING:
    from pyticc.basis.monomer.atom_electric_fs import AtomFSElectricBasis
    from pyticc.basis.monomer.diatom_electric_fs import DiatomFSElectricBasis
    from pyticc.basis.monomer.spin_magnetic import SpinMagneticMonomerBasis
    from pyticc.spin.monomer import SpinMonomerBasis
    from pyticc.tensor import TensorTerm

ELEMENT_MASS_AMU: dict[str, float] = {
    "H": 1.00782503223,
    "D": 2.01410177812,
    "T": 3.0160492779,
    "He": 4.00260325413,
    "Li": 7.016003466,
    "Be": 9.012183065,
    "B": 11.00930536,
    "C": 12.0,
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

ELEMENT_MASS_AU: dict[str, float] = {symbol: mass * AMU2AU for symbol, mass in ELEMENT_MASS_AMU.items()}
SUPPORTED_ELEMENT_SYMBOLS = tuple(ELEMENT_MASS_AU)


def element_mass_au(symbol: str) -> float:
    if symbol in ELEMENT_MASS_AU:
        return ELEMENT_MASS_AU[symbol]
    supported = ", ".join(SUPPORTED_ELEMENT_SYMBOLS)
    message = f"Unsupported element symbol {symbol!r}. Supported: {supported}"
    logger.error(message)
    raise ValueError(message)


def element_masses_au(*symbols: str) -> tuple[float, ...]:
    return tuple(element_mass_au(symbol) for symbol in symbols)


def reduced_mass(mass1: float, mass2: float) -> float:
    m1 = float(mass1)
    m2 = float(mass2)
    return m1 * m2 / (m1 + m2)


class MonomerType(Enum):
    ATOM = "1"
    DIATOM = "2"
    TRIATOM = "3"


class Approx(Enum):
    EXACT = "exact"
    CS = "cs"
    NNCC = "nncc"


class ScatteringType(Enum):
    """Supported scattering geometries and potential representations."""

    ATOM_DIATOM = "A+BC"
    ATOM_DIATOM_ELECTRIC = "A+BC_electric"
    ATOM_DIATOM_MAGNETIC = "A+BC_magnetic"
    ATOM_DIATOM_DIABATIC = "A+BC_diabatic"
    ATOM_DIATOM_DELVES = "A+BC_Delves"
    DIATOM_DIATOM = "AB+CD"
    DIATOM_DIATOM_ELECTRIC = "AB+CD_electric"
    DIATOM_DIATOM_MAGNETIC = "AB+CD_magnetic"
    ATOM_TRIATOM = "A+BCD"
    TRIATOM_DIATOM = "ABC+DE"
    SPIN_RESOLVED = "spin_resolved"


@dataclass(frozen=True)
class MolInnerState:
    j: int
    v: int | None = None
    t: int | None = None
    Eint: float = 0.0
    electronic_state: int | None = None


class MonomerSpec(Protocol):
    @property
    def type(self) -> MonomerType: ...
    def mis_iter(self, E_cut: float) -> Iterator[MolInnerState]: ...
    def energy(self, mis: MolInnerState, K: int) -> float: ...
    def allows_K(self, mis: MolInnerState, K: int) -> bool: ...


class ChannelBasisSpec(Protocol):
    @property
    def n_channel(self) -> int: ...
    @property
    def E_int(self) -> NDArray[np.float64]: ...
    @property
    def molecule_exchange(self) -> int: ...


@dataclass(frozen=True, slots=True)
class ChannelSpec:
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
                raise ValueError(f"{name} must contain non-negative integers, but got {values!r}")
        for name, values in (("exchange_parity_X", self.exchange_parity_X), ("exchange_parity_Y", self.exchange_parity_Y)):
            selected = (values,) if isinstance(values, int) else values
            if not selected or any(value not in (-1, 0, 1) for value in selected):
                raise ValueError(f"{name} must contain only -1, 0, or 1, but got {values!r}")
        if any(np.isnan(value) or np.isneginf(value) for value in (self.E_X_cut, self.E_Y_cut)):
            raise ValueError(f"Energy cutoffs must be finite or positive infinity, but got E_X_cut={self.E_X_cut}, E_Y_cut={self.E_Y_cut}")
        if self.K_cut is not None and self.K_cut < 0:
            raise ValueError(f"K_cut must be non-negative, but got K_cut={self.K_cut}")


@dataclass(frozen=True)
class ScattSystem:
    """Physical definition of one scattering block."""

    monomer_X: MonomerSpec | SpinMonomerBasis | DelvesMonomer | DiatomFSElectricBasis | AtomFSElectricBasis | SpinMagneticMonomerBasis
    monomer_Y: MonomerSpec | SpinMonomerBasis | DiatomFSElectricBasis | SpinMagneticMonomerBasis | None = None
    scattering_type: ScatteringType | None = None
    Jtot: int | None = None
    two_J: int | None = None
    system_parity: int | None = None
    M: int | None = None
    two_M: int | None = None
    approx: Approx = Approx.EXACT
    K_delta: int = 1
    potential: PESWrapper | LambdaPES | DiabaticPESWrapper | SpinResolvedPES | None = None
    total_potential: TotalPES | None = None
    reduced_mass: float | None = None
    channel_spec: ChannelSpec | None = None
    basis: ChannelBasisSpec | None = None
    molecule_exchange: int = 0
    reflection_symmetry: int = 0
    dd_ele_ele_coeff: float | None = None
    dd_ele_nuc: EleNucDD | None = None
    interaction_terms: tuple[TensorTerm, ...] = ()

    def __post_init__(self) -> None:
        coefficient = 0.0 if self.dd_ele_ele_coeff is None else float(self.dd_ele_ele_coeff)
        if not np.isfinite(coefficient):
            raise ValueError("dd_ele_ele_coeff must be finite")
        object.__setattr__(self, "dd_ele_ele_coeff", coefficient)
        if self.interaction_terms:
            from pyticc.spin.monomer import SpinMonomerBasis
            from pyticc.tensor.registry import channel_id

            x, y = self.monomer_X, self.monomer_Y
            if (
                self.scattering_type is not ScatteringType.SPIN_RESOLVED
                or not isinstance(x, SpinMonomerBasis)
                or not isinstance(y, SpinMonomerBasis)
                or any(term.operator.basis != channel_id(x, y) for term in self.interaction_terms)
            ):
                raise ValueError("interaction_terms require matching field-free monomer order and FS/HFS channel type")
            object.__setattr__(self, "interaction_terms", tuple(self.interaction_terms))
        if self.dd_ele_nuc is not None:
            if not isinstance(self.dd_ele_nuc, EleNucDD):
                raise TypeError("dd_ele_nuc must be an EleNucDD configuration")
            if self.scattering_type not in (None, ScatteringType.SPIN_RESOLVED):
                raise ValueError("dd_ele_nuc requires a spin-resolved scattering system")
        if isinstance(self.molecule_exchange, bool) or not isinstance(self.molecule_exchange, int) or self.molecule_exchange not in (-1, 0, 1):
            raise ValueError("molecule_exchange must be -1, 0, or 1")
        if self.molecule_exchange:
            if self.scattering_type not in (
                None,
                ScatteringType.DIATOM_DIATOM,
                ScatteringType.DIATOM_DIATOM_ELECTRIC,
                ScatteringType.DIATOM_DIATOM_MAGNETIC,
                ScatteringType.SPIN_RESOLVED,
            ):
                raise ValueError("molecule_exchange supports only AB+CD, AB+CD_electric, AB+CD_magnetic, or spin-resolved identical monomers")
            if self.approx is not Approx.EXACT:
                raise ValueError("molecule_exchange currently supports only exact CC, not CS/NNCC")
            if self.monomer_X is not self.monomer_Y:
                raise ValueError("molecule_exchange requires the same monomer basis object for X and Y")
        if (
            isinstance(self.reflection_symmetry, bool)
            or not isinstance(self.reflection_symmetry, Integral)
            or self.reflection_symmetry not in (-1, 0, 1)
        ):
            raise ValueError("reflection_symmetry must be -1, 0, or 1")
        object.__setattr__(self, "reflection_symmetry", int(self.reflection_symmetry))
        if self.reflection_symmetry:
            if self.scattering_type not in (None, ScatteringType.DIATOM_DIATOM_ELECTRIC, ScatteringType.ATOM_DIATOM_ELECTRIC):
                raise ValueError("reflection_symmetry supports only AB+CD_electric or A+BC_electric")
            if self.two_M is not None and self.two_M != 0:
                raise ValueError("reflection_symmetry requires two_M=0")
        if self.scattering_type in (ScatteringType.ATOM_DIATOM_MAGNETIC, ScatteringType.DIATOM_DIATOM_MAGNETIC):
            if self.two_M is None or self.system_parity is None:
                raise ValueError(f"{self.scattering_type.value} requires two_M and system_parity")
            if self.reflection_symmetry:
                raise ValueError(f"{self.scattering_type.value} does not support reflection_symmetry")
            if self.Jtot is not None or self.two_J is not None or self.M is not None:
                raise ValueError(f"{self.scattering_type.value} uses two_M, system_parity, and lmax, not Jtot, two_J, or M")
            if self.scattering_type is ScatteringType.ATOM_DIATOM_MAGNETIC and self.molecule_exchange:
                raise ValueError("Atom-diatom magnetic scattering does not support molecule_exchange")
        if self.Jtot is not None and self.Jtot < 0:
            raise ValueError(f"Invalid Jtot {self.Jtot}. Must be non-negative.")
        if self.two_M is not None:
            if isinstance(self.two_M, bool) or not isinstance(self.two_M, Integral):
                raise ValueError(f"Invalid two_M {self.two_M}. Must be an integer.")
            object.__setattr__(self, "two_M", int(self.two_M))
        if self.two_J is not None and self.two_J < 0:
            raise ValueError(f"Invalid two_J {self.two_J}. Must be non-negative.")
        if self.Jtot is not None and self.two_J is not None:
            raise ValueError("Specify Jtot for closed-shell channels or two_J for spin-resolved channels, not both")
        if self.system_parity is not None and self.system_parity not in (-1, 1):
            raise ValueError(f"Invalid system_parity {self.system_parity}. Must be -1 or 1.")
        if self.K_delta < 1:
            raise ValueError(f"Invalid K_delta {self.K_delta}. Must be positive.")
        if self.reduced_mass is not None and self.reduced_mass <= 0.0:
            raise ValueError(f"Invalid reduced_mass {self.reduced_mass}. Must be positive.")

    @property
    def n_channel(self) -> int:
        if self.basis is None:
            raise ValueError("Scattering channels have not been prepared; use build_ScattSystem")
        return self.basis.n_channel


def _infer_scattering_type(
    monomer_X: MonomerSpec | SpinMonomerBasis | DelvesMonomer | DiatomFSElectricBasis | AtomFSElectricBasis | SpinMagneticMonomerBasis,
    monomer_Y: MonomerSpec | SpinMonomerBasis | DiatomFSElectricBasis | SpinMagneticMonomerBasis | None = None,
    *,
    total_potential: TotalPES | None = None,
) -> ScatteringType:
    from pyticc.basis.monomer import AtomSpec, DiabaticDiatomBasis
    from pyticc.basis.monomer.atom_electric_fs import AtomFSElectricBasis
    from pyticc.basis.monomer.diatom_electric_fs import DiatomFSElectricBasis
    from pyticc.basis.monomer.spin_magnetic import SpinMagneticMonomerBasis
    from pyticc.spin.monomer import SpinMonomerBasis

    if isinstance(monomer_X, DelvesMonomer):
        if monomer_Y is not None or not isinstance(total_potential, TotalPES):
            raise TypeError("A DelvesMonomer can be inferred only with monomer_Y=None and a TotalPES")
        return ScatteringType.ATOM_DIATOM_DELVES
    if isinstance(monomer_X, SpinMagneticMonomerBasis) and isinstance(monomer_Y, SpinMagneticMonomerBasis):
        if monomer_X.is_atom and monomer_Y.is_diatom:
            return ScatteringType.ATOM_DIATOM_MAGNETIC
        if monomer_X.is_diatom and monomer_Y.is_diatom:
            return ScatteringType.DIATOM_DIATOM_MAGNETIC
        raise TypeError("Magnetic scattering requires an atom+diatom or diatom+diatom monomer pair")
    if isinstance(monomer_X, AtomFSElectricBasis) and isinstance(monomer_Y, DiatomFSElectricBasis):
        return ScatteringType.ATOM_DIATOM_ELECTRIC
    if isinstance(monomer_X, SpinMonomerBasis) and monomer_X.is_atom and isinstance(monomer_Y, DiatomFSElectricBasis):
        return ScatteringType.ATOM_DIATOM_ELECTRIC
    if isinstance(monomer_X, SpinMonomerBasis) and isinstance(monomer_Y, SpinMonomerBasis):
        return ScatteringType.SPIN_RESOLVED
    if isinstance(monomer_X, AtomSpec) and isinstance(monomer_Y, DiabaticDiatomBasis):
        return ScatteringType.ATOM_DIATOM_DIABATIC
    if isinstance(monomer_X, AtomSpec) and getattr(monomer_Y, "type", None) is MonomerType.DIATOM:
        return ScatteringType.ATOM_DIATOM
    if isinstance(monomer_X, DiatomFSElectricBasis) and isinstance(monomer_Y, DiatomFSElectricBasis):
        return ScatteringType.DIATOM_DIATOM_ELECTRIC
    if getattr(monomer_X, "type", None) is MonomerType.DIATOM and getattr(monomer_Y, "type", None) is MonomerType.DIATOM:
        return ScatteringType.DIATOM_DIATOM
    if isinstance(monomer_X, AtomSpec) and getattr(monomer_Y, "type", None) is MonomerType.TRIATOM:
        return ScatteringType.ATOM_TRIATOM
    if getattr(monomer_X, "type", None) is MonomerType.TRIATOM and getattr(monomer_Y, "type", None) is MonomerType.DIATOM:
        return ScatteringType.TRIATOM_DIATOM
    raise TypeError(f"Unsupported scattering monomer combination: monomer_X={type(monomer_X).__name__}, monomer_Y={type(monomer_Y).__name__}")


def build_ScattSystem(
    monomer_X: MonomerSpec | SpinMonomerBasis | DelvesMonomer | DiatomFSElectricBasis | AtomFSElectricBasis | SpinMagneticMonomerBasis,
    monomer_Y: MonomerSpec | SpinMonomerBasis | DiatomFSElectricBasis | SpinMagneticMonomerBasis | None = None,
    *,
    Jtot: int | None = None,
    two_J: int | None = None,
    system_parity: int | None = None,
    M: int | None = None,
    two_M: int | None = None,
    channel: ChannelSpec | None = None,
    jmax: int | None = None,
    lmax: int | None = None,
    approx: Approx = Approx.EXACT,
    K_delta: int = 1,
    potential: PESWrapper | LambdaPES | DiabaticPESWrapper | SpinResolvedPES | None = None,
    total_potential: TotalPES | None = None,
    reduced_mass: float | None = None,
    molecule_exchange: int = 0,
    reflection_symmetry: int = 0,
    dd_ele_ele_coeff: float | None = None,
    dd_ele_nuc: EleNucDD | None = None,
    interaction_terms: tuple[TensorTerm, ...] = (),
) -> ScattSystem:
    """Build a scattering system and its channel basis in one step."""
    from pyticc.basis.channel import build_ChannelBasis
    from pyticc.spin.channel import SpinChannelBasis, build_spin_channels
    from pyticc.spin.monomer import SpinMonomerBasis

    # Ordinary channel builders use a zero-energy, even-parity AtomSpec.
    if (
        isinstance(monomer_X, SpinMonomerBasis)
        and monomer_X.is_atom
        and getattr(monomer_Y, "type", None)
        in (
            MonomerType.DIATOM,
            MonomerType.TRIATOM,
        )
    ):
        from pyticc.basis.monomer import AtomSpec

        if (
            monomer_X.two_L != 0
            or monomer_X.two_S != 0
            or monomer_X.has_nuclear_spin
            or monomer_X.blocks[0].parity != 1
            or monomer_X.blocks[0].energies[0] != monomer_X.energy_zero
        ):
            raise ValueError("Ordinary molecular bases require a structureless atom at zero energy; use a spin-resolved partner for atomic structure")
        monomer_X = AtomSpec()

    selected_type = _infer_scattering_type(monomer_X, monomer_Y, total_potential=total_potential)
    channel_spec = ChannelSpec() if channel is None else channel
    system = ScattSystem(
        scattering_type=selected_type,
        monomer_X=monomer_X,
        monomer_Y=monomer_Y,
        Jtot=Jtot,
        two_J=two_J,
        system_parity=system_parity,
        M=M,
        two_M=two_M,
        approx=approx,
        K_delta=K_delta,
        potential=potential,
        total_potential=total_potential,
        reduced_mass=reduced_mass,
        dd_ele_ele_coeff=dd_ele_ele_coeff,
        dd_ele_nuc=dd_ele_nuc,
        interaction_terms=interaction_terms,
        molecule_exchange=molecule_exchange,
        reflection_symmetry=reflection_symmetry,
        channel_spec=channel_spec,
    )

    if selected_type is ScatteringType.ATOM_DIATOM_DELVES:
        from pyticc.basis.delves import build_delves_channels
        from pyticc.basis.monomer.delves import build_delves_diatom_basis
        from pyticc.matrix.delves import asymptotic_potential

        if not isinstance(monomer_X, DelvesMonomer):
            raise TypeError("A+BC_Delves requires a DelvesMonomer as monomer_X")
        if monomer_Y is not None:
            raise TypeError("Delves system construction accepts one prepared three-arrangement monomer object")
        if Jtot is None or system_parity is None:
            raise ValueError("Delves system construction requires Jtot and system_parity")
        if not isinstance(total_potential, TotalPES):
            raise TypeError("Delves system construction requires total_potential to be a TotalPES")
        if jmax is None or jmax < 0:
            raise ValueError(f"Delves system construction requires non-negative jmax, but got {jmax}")
        if not np.isfinite(channel_spec.E_Y_cut):
            raise ValueError(f"Delves system construction requires finite channel.E_Y_cut, but got {channel_spec.E_Y_cut}")
        if not isinstance(channel_spec.exchange_parity_Y, int):
            raise TypeError("Delves system construction requires scalar channel.exchange_parity_Y")
        if potential is not None:
            raise ValueError("Delves system construction uses total_potential, not the nonreactive interaction potential")
        if reduced_mass is not None:
            raise ValueError("Delves hyperradial mass is derived from the three atomic masses; do not provide reduced_mass")
        if approx is not Approx.EXACT:
            raise ValueError("Delves reactive scattering currently supports only exact coupled channels")
        shifted_total_potential = (
            TotalPES(lambda bonds: total_potential(bonds) - monomer_X.energy_zero) if monomer_X.energy_zero != 0.0 else total_potential
        )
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
        raise ValueError("Nonreactive system construction requires two prepared monomers")
    if total_potential is not None:
        raise ValueError("Nonreactive system construction uses potential, not total_potential")

    if selected_type is ScatteringType.SPIN_RESOLVED:
        if not isinstance(monomer_X, SpinMonomerBasis) or not isinstance(monomer_Y, SpinMonomerBasis):
            raise TypeError("Spin-resolved scattering requires two SpinMonomerBasis monomers")
        if two_J is None or system_parity is None:
            raise ValueError("Spin-resolved scattering requires two_J and system_parity")
        if M is not None:
            raise ValueError("Field-free spin-resolved scattering uses two_J and system_parity, not M")
        if not isinstance(potential, PESWrapper | LambdaPES | SpinResolvedPES):
            raise TypeError("Spin-resolved scattering requires a PESWrapper, LambdaPES, or SpinResolvedPES")
        if isinstance(potential, SpinResolvedPES):
            potential.validate_monomers(monomer_X, monomer_Y)
        if any(value != 0 for value in (channel_spec.vmin_X, channel_spec.vmin_Y, channel_spec.exchange_parity_X, channel_spec.exchange_parity_Y)):
            raise ValueError("Select spin-resolved vibrational manifolds and nuclear statistics in the monomer, not ChannelSpec")
        two_K_cut = None if channel_spec.K_cut is None else 2 * channel_spec.K_cut
        spin_basis: SpinChannelBasis = build_spin_channels(
            monomer_X,
            monomer_Y,
            two_J,
            system_parity,
            E_X_cut=channel_spec.E_X_cut,
            E_Y_cut=channel_spec.E_Y_cut,
            two_K_cut=two_K_cut,
            molecule_exchange=molecule_exchange,
        )
        return replace(system, basis=spin_basis)

    if selected_type in (ScatteringType.DIATOM_DIATOM_MAGNETIC, ScatteringType.ATOM_DIATOM_MAGNETIC):
        from pyticc.basis.monomer.spin_magnetic import SpinMagneticMonomerBasis
        from pyticc.spin.magnetic_channel import build_SpinMagneticChannels

        label = selected_type.value
        is_atom_diatom = selected_type is ScatteringType.ATOM_DIATOM_MAGNETIC
        if is_atom_diatom:
            if not (isinstance(monomer_X, SpinMagneticMonomerBasis) and monomer_X.is_atom):
                raise TypeError(f"{label} requires a field-dressed atomic SpinMagneticMonomerBasis as monomer_X")
            if not (isinstance(monomer_Y, SpinMagneticMonomerBasis) and monomer_Y.is_diatom):
                raise TypeError(f"{label} requires a field-dressed diatomic SpinMagneticMonomerBasis as monomer_Y")
            if molecule_exchange:
                raise ValueError(f"{label} does not support molecule_exchange")
        else:
            if not (
                isinstance(monomer_X, SpinMagneticMonomerBasis)
                and monomer_X.is_diatom
                and isinstance(monomer_Y, SpinMagneticMonomerBasis)
                and monomer_Y.is_diatom
            ):
                raise TypeError(f"{label} requires two field-dressed diatomic SpinMagneticMonomerBasis monomers")
            if molecule_exchange and monomer_X is not monomer_Y:
                raise ValueError(f"{label} molecule exchange requires the same field-dressed monomer object for X and Y")
        if two_M is None or system_parity is None or lmax is None:
            raise ValueError(f"{label} requires two_M, system_parity, and lmax")
        if M is not None or Jtot is not None or two_J is not None:
            raise ValueError(f"{label} uses two_M, system_parity, and lmax, not M, Jtot, or two_J")
        if system_parity not in (-1, 1):
            raise ValueError(f"Invalid system_parity {system_parity}. Must be -1 or 1.")
        if reflection_symmetry:
            raise ValueError(f"{label} does not support reflection_symmetry")
        if system.dd_ele_ele_coeff != 0.0:
            raise ValueError(f"{label} does not yet support dd_ele_ele_coeff")
        if approx is not Approx.EXACT:
            raise ValueError(f"{label} currently supports only exact CC")
        if channel_spec.K_cut is not None:
            raise ValueError(f"{label} does not support K_cut; truncate via lmax and monomer energy cutoffs")
        if not isinstance(potential, PESWrapper | LambdaPES | SpinResolvedPES):
            raise TypeError(f"{label} requires a PESWrapper, LambdaPES, or SpinResolvedPES")
        if isinstance(potential, SpinResolvedPES):
            potential.validate_monomers(monomer_X.monomer, monomer_Y.monomer)
        if any(
            value != 0
            for value in (
                channel_spec.vmin_X,
                channel_spec.vmin_Y,
                channel_spec.exchange_parity_X,
                channel_spec.exchange_parity_Y,
            )
        ):
            raise ValueError(f"Select {label} vibrational manifolds and nuclear statistics in the monomer, not ChannelSpec")
        basis = build_SpinMagneticChannels(
            monomer_X,
            monomer_Y,
            two_M=int(two_M),
            system_parity=int(system_parity),
            lmax=lmax,
            E_X_cut=channel_spec.E_X_cut,
            E_Y_cut=channel_spec.E_Y_cut,
            molecule_exchange=molecule_exchange,
        )
        return replace(system, basis=basis)

    if selected_type in (ScatteringType.DIATOM_DIATOM_ELECTRIC, ScatteringType.ATOM_DIATOM_ELECTRIC):
        from pyticc.basis.monomer.atom_electric_fs import AtomFSElectricBasis
        from pyticc.basis.monomer.diatom_electric_fs import DiatomFSElectricBasis
        from pyticc.spin.electric_channel import build_FSElectricChannels

        label = selected_type.value
        is_atom_diatom = selected_type is ScatteringType.ATOM_DIATOM_ELECTRIC
        if is_atom_diatom:
            if isinstance(monomer_X, AtomFSElectricBasis):
                free_X = monomer_X.monomer
            elif isinstance(monomer_X, SpinMonomerBasis) and monomer_X.is_atom:
                free_X = monomer_X
            else:
                raise TypeError(f"{label} requires an atomic SpinMonomerBasis or AtomFSElectricBasis as monomer_X")
            if not isinstance(monomer_Y, DiatomFSElectricBasis):
                raise TypeError(f"{label} requires a DiatomFSElectricBasis as monomer_Y")
            if molecule_exchange:
                raise ValueError(f"{label} does not support molecule_exchange")
        else:
            if not isinstance(monomer_X, DiatomFSElectricBasis) or not isinstance(monomer_Y, DiatomFSElectricBasis):
                raise TypeError(f"{label} requires two DiatomFSElectricBasis monomers")
            free_X = monomer_X.monomer
            if molecule_exchange and monomer_X is not monomer_Y:
                raise ValueError(f"{label} molecule exchange requires the same field-dressed monomer object for X and Y")

        if two_M is None or lmax is None:
            raise ValueError(f"{label} requires two_M and lmax")
        if M is not None:
            raise ValueError(f"{label} uses two_M, not M")
        if Jtot is not None or two_J is not None or system_parity is not None:
            raise ValueError(f"{label} uses two_M and lmax, not Jtot, two_J, or system_parity")
        if system.dd_ele_ele_coeff != 0.0:
            raise ValueError(f"{label} does not yet support dd_ele_ele_coeff")
        if approx is not Approx.EXACT:
            raise ValueError(f"{label} currently supports only exact CC")
        if channel_spec.K_cut is not None:
            raise ValueError(f"{label} does not support K_cut; truncate via lmax and monomer energy cutoffs")
        if not isinstance(potential, PESWrapper | LambdaPES | SpinResolvedPES):
            raise TypeError(f"{label} requires a PESWrapper, LambdaPES, or SpinResolvedPES")
        if isinstance(potential, SpinResolvedPES):
            potential.validate_monomers(free_X, monomer_Y.monomer)
        if any(
            value != 0
            for value in (
                channel_spec.vmin_X,
                channel_spec.vmin_Y,
                channel_spec.exchange_parity_X,
                channel_spec.exchange_parity_Y,
            )
        ):
            raise ValueError(f"Select {label} vibrational manifolds and nuclear statistics in the monomer, not ChannelSpec")
        basis = build_FSElectricChannels(
            monomer_X,
            monomer_Y,
            two_M=int(two_M),
            lmax=lmax,
            E_X_cut=channel_spec.E_X_cut,
            E_Y_cut=channel_spec.E_Y_cut,
            molecule_exchange=molecule_exchange,
            reflection_symmetry=reflection_symmetry,
        )
        return replace(system, basis=basis)

    if Jtot is None or system_parity is None:
        raise ValueError("Field-free system construction requires Jtot and system_parity")
    basis = build_ChannelBasis(system, channel_spec)
    return replace(system, basis=basis)
