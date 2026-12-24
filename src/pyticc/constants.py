from math import isfinite
from typing import Final, Literal, TypeAlias, overload

import numpy as np
from numpy.typing import NDArray

# Energy
AU2EV = 27.211386245988
AU2CM = 219474.6313705
AU2K = 315775.02480407
AU2KCAL = 627.5094740631
AU2HZ = 6.5796839204999e15
AU2KHZ = AU2HZ / 1.0e3
AU2MHZ = AU2HZ / 1.0e6
AU2GHZ = AU2HZ / 1.0e9

EV2AU = 1.0 / AU2EV
CM2AU = 1.0 / AU2CM
K2AU = 1.0 / AU2K
KCAL2AU = 1.0 / AU2KCAL
HZ2AU = 1.0 / AU2HZ
KHZ2AU = 1.0 / AU2KHZ
MHZ2AU = 1.0 / AU2MHZ
GHZ2AU = 1.0 / AU2GHZ

EnergyUnit: TypeAlias = Literal["au", "cm-1", "eV", "K", "kcal/mol", "Hz", "kHz", "MHz", "GHz"]
ENERGY_TO_AU: Final[dict[EnergyUnit, float]] = {
    "au": 1.0,
    "cm-1": CM2AU,
    "eV": EV2AU,
    "K": K2AU,
    "kcal/mol": KCAL2AU,
    "Hz": HZ2AU,
    "kHz": KHZ2AU,
    "MHz": MHZ2AU,
    "GHz": GHZ2AU,
}


# ----------------------------------------------------------------------------------------
def energy_to_au(value: float, unit: EnergyUnit) -> float:
    """
    Convert one energy or frequency value to Hartree.

    Inputs:
        value: float - value expressed in the selected unit
        unit: EnergyUnit - au, cm-1, eV, K, kcal/mol, Hz, kHz, MHz, or GHz

    Returns:
        converted: float - value in Hartree
    """
    if unit not in ENERGY_TO_AU:
        raise ValueError(f"Unsupported energy unit {unit!r}; expected one of {tuple(ENERGY_TO_AU)}")
    return float(value) * ENERGY_TO_AU[unit]


def energy_from_au(value: float, unit: EnergyUnit) -> float:
    """Convert one energy or frequency value from Hartree to the selected unit."""
    if unit not in ENERGY_TO_AU:
        raise ValueError(f"Unsupported energy unit {unit!r}; expected one of {tuple(ENERGY_TO_AU)}")
    return float(value) / ENERGY_TO_AU[unit]


# ----------------------------------------------------------------------------------------
# Electric field (2022 CODATA: E_h / (e a_0) = 5.14220675112e11 V/m).
AU2KVCM = 5.14220675112e6
KVCM2AU = 1.0 / AU2KVCM

ElectricFieldUnit: TypeAlias = Literal["au", "kV/cm", "KV/cm"]


def electric_field_to_au(value: float, unit: ElectricFieldUnit = "au") -> float:
    r"""Convert a signed electric field to atomic units.

    Formula:
        E_au = E_kV/cm * 10^5 / (5.14220675112 * 10^11).

    Inputs:
        value: float - finite field component along SF-Z in the selected unit
        unit: ElectricFieldUnit - au or kV/cm (also written KV/cm)

    Returns:
        converted: float - signed field component in atomic units
    """
    if isinstance(value, bool):
        raise ValueError(f"electric_strength must be a finite real number, but got {value!r}")
    strength = float(value)
    if not isfinite(strength):
        raise ValueError(f"electric_strength must be finite, but got {value!r}")
    if unit == "au":
        return strength
    if unit in ("kV/cm", "KV/cm"):
        return strength * KVCM2AU
    raise ValueError(f"Unsupported electric field unit {unit!r}; expected 'au' or 'kV/cm'")


def electric_field_from_au(value: float, unit: ElectricFieldUnit = "au") -> float:
    """Convert a signed electric field from atomic units to the selected unit."""
    if isinstance(value, bool):
        raise ValueError(f"electric_strength must be a finite real number, but got {value!r}")
    strength = float(value)
    if not isfinite(strength):
        raise ValueError(f"electric_strength must be finite, but got {value!r}")
    if unit == "au":
        return strength
    if unit in ("kV/cm", "KV/cm"):
        return strength * AU2KVCM
    raise ValueError(f"Unsupported electric field unit {unit!r}; expected 'au' or 'kV/cm'")


# ----------------------------------------------------------------------------------------
# Magnetic field (2022 CODATA: B_0 = hbar / (e a_0^2) = 2.35051756758e5 T).
AU2TESLA = 2.35051756758e5
TESLA2AU = 1.0 / AU2TESLA
AU2GAUSS = AU2TESLA * 1.0e4
GAUSS2AU = 1.0 / AU2GAUSS

BOHR_MAGNETON_AU = 0.5
PROTON_ELECTRON_MASS_RATIO = 1836.15267343
NUCLEAR_MAGNETON_AU = BOHR_MAGNETON_AU / PROTON_ELECTRON_MASS_RATIO
G_ELECTRON_FREE = 2.00231930436256

MagneticFieldUnit: TypeAlias = Literal["au", "T", "G", "mT", "kG"]
FieldUnit: TypeAlias = ElectricFieldUnit | MagneticFieldUnit
_MAGNETIC_TO_AU: Final[dict[MagneticFieldUnit, float]] = {
    "au": 1.0,
    "T": TESLA2AU,
    "G": GAUSS2AU,
    "mT": 1.0e-3 * TESLA2AU,
    "kG": 1.0e3 * GAUSS2AU,
}


def _finite_magnetic_field(value: float, name: str) -> float:
    if isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number, but got {value!r}")
    return float(value)


def magnetic_field_to_au(value: float, unit: MagneticFieldUnit = "au") -> float:
    """Convert a signed magnetic field to atomic units.

    Inputs:
        value: float - signed field strength in the selected unit
        unit: MagneticFieldUnit - au, T, G, mT, or kG

    Returns:
        converted: float - signed field strength in atomic units
    """
    strength = _finite_magnetic_field(value, "magnetic_strength")
    if unit not in _MAGNETIC_TO_AU:
        raise ValueError(f"Unsupported magnetic field unit {unit!r}; expected one of {tuple(_MAGNETIC_TO_AU)}")
    # Scale laboratory fields to tesla first so equivalent inputs round identically.
    if unit == "au":
        return strength
    return (strength / {"G": 1e4, "kG": 10.0, "mT": 1e3, "T": 1.0}[unit]) * TESLA2AU


def magnetic_field_from_au(value: float, unit: MagneticFieldUnit = "au") -> float:
    """Convert a signed magnetic field from atomic units to the selected unit."""
    strength = _finite_magnetic_field(value, "magnetic_strength")
    if unit not in _MAGNETIC_TO_AU:
        raise ValueError(f"Unsupported magnetic field unit {unit!r}; expected one of {tuple(_MAGNETIC_TO_AU)}")
    return strength / _MAGNETIC_TO_AU[unit]


def validate_field_unit(unit: FieldUnit, field_kind: str) -> None:
    """Check that the requested unit describes the physical field of a scan."""
    if field_kind not in ("electric", "magnetic"):
        raise ValueError(f"Unknown field kind {field_kind!r}")
    if unit != "au" and ((unit in _MAGNETIC_TO_AU) != (field_kind == "magnetic")):
        raise ValueError(f"Unit {unit!r} is incompatible with a {field_kind} field")


def field_to_au(value: float, unit: FieldUnit = "au") -> float:
    """Convert a signed electric or magnetic field to atomic units."""
    if unit in ("T", "G", "mT", "kG"):
        return magnetic_field_to_au(value, unit)
    return electric_field_to_au(value, unit)


def field_from_au(value: float, unit: FieldUnit = "au") -> float:
    """Convert a signed electric or magnetic field from atomic units."""
    if unit in ("T", "G", "mT", "kG"):
        return magnetic_field_from_au(value, unit)
    return electric_field_from_au(value, unit)


# ----------------------------------------------------------------------------------------
# Electric dipole moment (1 e a0 in debye).
AU2D = 2.541746
D2AU = 1.0 / AU2D

DipoleUnit: TypeAlias = Literal["au", "D", "Debye", "debye"]


def _dipole_factor(unit: DipoleUnit) -> float:
    """Return the number of selected units per e a0."""
    if unit == "au":
        return 1.0
    if unit in ("D", "Debye", "debye"):
        return AU2D
    raise ValueError(f"Unsupported dipole unit {unit!r}; expected 'au', 'D' or 'Debye'")


def _finite_dipole(value: float) -> float:
    if isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"dipole must be a finite real number, but got {value!r}")
    return float(value)


def dipole_to_au(value: float, unit: DipoleUnit = "D") -> float:
    """Convert a signed dipole from the given unit (default debye) to e a0."""
    return _finite_dipole(value) / _dipole_factor(unit)


def dipole_from_au(value: float, unit: DipoleUnit = "D") -> float:
    """Convert a signed dipole from e a0 to the given unit (default debye)."""
    return _finite_dipole(value) * _dipole_factor(unit)


# ----------------------------------------------------------------------------------------
# Length
AU2ANG = 0.529177210903
ANG2AU = 1.0 / AU2ANG

# Time
AU2S = 2.4188843265857e-17
S2AU = 1.0 / AU2S

# Area / Cross section
AU2ANG2 = AU2ANG**2
AU2CM2 = (AU2ANG * 1.0e-8) ** 2
AU2M2 = (AU2ANG * 1.0e-10) ** 2

# Rate coefficient (volume / time)
AU2CM3S = (AU2ANG * 1.0e-8) ** 3 / AU2S
AU2M3S = (AU2ANG * 1.0e-10) ** 3 / AU2S

# Mass
AMU2AU = 1822.888486209
AU2AMU = 1.0 / AMU2AU

CrossSectionUnit: TypeAlias = Literal["au", "bohr2", "A2", "angstrom2", "cm2", "m2"]
DCSUnit: TypeAlias = Literal["au", "bohr2/sr", "A2/sr", "angstrom2/sr", "cm2/sr", "m2/sr"]
RateUnit: TypeAlias = Literal["au", "cm3/s", "m3/s"]

CROSS_SECTION_FROM_AU: Final[dict[CrossSectionUnit, float]] = {
    "au": 1.0,
    "bohr2": 1.0,
    "A2": AU2ANG2,
    "angstrom2": AU2ANG2,
    "cm2": AU2CM2,
    "m2": AU2M2,
}

DCS_FROM_AU: Final[dict[DCSUnit, float]] = {
    "au": 1.0,
    "bohr2/sr": 1.0,
    "A2/sr": AU2ANG2,
    "angstrom2/sr": AU2ANG2,
    "cm2/sr": AU2CM2,
    "m2/sr": AU2M2,
}

RATE_FROM_AU: Final[dict[RateUnit, float]] = {
    "au": 1.0,
    "cm3/s": AU2CM3S,
    "m3/s": AU2M3S,
}


def _cross_section_factor(unit: CrossSectionUnit) -> float:
    if unit not in CROSS_SECTION_FROM_AU:
        raise ValueError(f"Unsupported cross section unit {unit!r}; expected one of {tuple(CROSS_SECTION_FROM_AU)}")
    return CROSS_SECTION_FROM_AU[unit]


def _dcs_factor(unit: DCSUnit) -> float:
    if unit not in DCS_FROM_AU:
        raise ValueError(f"Unsupported DCS unit {unit!r}; expected one of {tuple(DCS_FROM_AU)}")
    return DCS_FROM_AU[unit]


def _rate_factor(unit: RateUnit) -> float:
    if unit not in RATE_FROM_AU:
        raise ValueError(f"Unsupported rate unit {unit!r}; expected one of {tuple(RATE_FROM_AU)}")
    return RATE_FROM_AU[unit]


@overload
def cross_section_from_au(value: float, unit: CrossSectionUnit = "bohr2") -> float: ...


@overload
def cross_section_from_au(value: NDArray[np.float64], unit: CrossSectionUnit = "bohr2") -> NDArray[np.float64]: ...


def cross_section_from_au(value: float | NDArray[np.float64], unit: CrossSectionUnit = "bohr2") -> float | NDArray[np.float64]:
    """Convert an integral cross section from atomic units (bohr2) to ``unit``."""
    factor = _cross_section_factor(unit)
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float64) * factor
    return float(value) * factor


@overload
def dcs_from_au(value: float, unit: DCSUnit = "bohr2/sr") -> float: ...


@overload
def dcs_from_au(value: NDArray[np.float64], unit: DCSUnit = "bohr2/sr") -> NDArray[np.float64]: ...


def dcs_from_au(value: float | NDArray[np.float64], unit: DCSUnit = "bohr2/sr") -> float | NDArray[np.float64]:
    """Convert a differential cross section from atomic units (bohr2/sr) to ``unit``."""
    factor = _dcs_factor(unit)
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float64) * factor
    return float(value) * factor


@overload
def rate_from_au(value: float, unit: RateUnit = "cm3/s") -> float: ...


@overload
def rate_from_au(value: NDArray[np.float64], unit: RateUnit = "cm3/s") -> NDArray[np.float64]: ...


def rate_from_au(value: float | NDArray[np.float64], unit: RateUnit = "cm3/s") -> float | NDArray[np.float64]:
    """Convert a rate coefficient from atomic units (bohr3 / t_au) to ``unit``."""
    factor = _rate_factor(unit)
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float64) * factor
    return float(value) * factor
