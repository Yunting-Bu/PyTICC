"""Explicit tensor-convention hyperfine constants and vibrational CSV tables."""

import csv
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import cast

from pyticc.constants import ENERGY_TO_AU, EnergyUnit, energy_to_au

SITE_CONSTANT_NAMES = (
    "orbital",
    "fermi",
    "spin_dipole",
    "spin_dipole_offdiag",
    "spin_rotation",
    "quadrupole",
    "quadrupole_offdiag",
)
PAIR_CONSTANT_NAMES = ("spin_spin_scalar", "spin_spin_dipole")
HFS_CONSTANT_COLUMNS = ("v", "nucleus", "constant", "value", "unit")


@dataclass(frozen=True)
class HFSConstants:
    r"""
    Hyperfine energy coefficients for one vibrational manifold.

    Formula:
        With a=1,2, dimensionless angular momenta, and n the molecular axis,

        C^2_q(n)=sqrt(4*pi/5) Y_(2q)(n), q=-2,...,2,
        A^k dot B^k=sum_(q=-k)^k (-1)^q A^k_q B^k_(-q),
        [A^k1 x B^k2]^k_q=sum_(q1,q2) <k1 q1,k2 q2|k q>
                                      A^k1_q1 B^k2_q2,

        with normalized spherical harmonics and Condon--Shortley phases.

        H = sum_a [orbital_a L_z^mol I_az^mol + fermi_a I_a dot S
            + spin_dipole_a {3(I_a dot n)(S dot n)-I_a dot S}
            + spin_dipole_offdiag_a I_a dot D^1
            + spin_rotation_a I_a dot N
            + quadrupole_a C^2(n) dot [I_a x I_a]^2
            + quadrupole_offdiag_a E^2 dot [I_a x I_a]^2]
            + spin_spin_scalar I_1 dot I_2
            + spin_spin_dipole {I_1 dot I_2-3(I_1 dot n)(I_2 dot n)}.

        N=j-S is the existing PyTICC molecular angular momentum excluding
        electronic spin, not the pure mechanical rotation j-S-L.
        E^2 has local electronic elements
        <Lambda' Sigma'|E^2_p|Lambda Sigma>
          = delta_(Sigma'Sigma) delta_(Lambda',Lambda+p), p=+/-2.
        D^1_0=0 and D^1_p=E^2_(2p) S_(-p), p=+/-1. These are local
        components; D^1 is sqrt(5/3) [E^2 x S^1]^1. Its coefficient is
        a raw tensor coefficient, not the spectroscopic d by name alone.
        The raw tensor quadrupole coefficients include no hidden spectroscopic
        denominators. Imported Duo/Brown constants require convention mapping.
        For an equivalent spin-half Sigma singlet at fixed N, Ramsey -c I.N
        uses spin_rotation=(-c,-c), and its direct dipolar d uses
        spin_spin_dipole=5d. N=1 constants do not determine real N=3 data.

    Members:
        orbital, fermi, spin_dipole, spin_dipole_offdiag,
        spin_rotation: tuple[float,float] -
            site-1/site-2 coefficients in Hartree
        quadrupole, quadrupole_offdiag: tuple[float,float] - axial and
            Delta-Lambda=+/-2 raw quadrupole coefficients in Hartree
        spin_spin_scalar, spin_spin_dipole: float - nuclear-pair coefficients
            in Hartree; a nonzero scalar coefficient is an independent input
    """

    orbital: tuple[float, float] = (0.0, 0.0)
    fermi: tuple[float, float] = (0.0, 0.0)
    spin_dipole: tuple[float, float] = (0.0, 0.0)
    spin_dipole_offdiag: tuple[float, float] = (0.0, 0.0)
    spin_rotation: tuple[float, float] = (0.0, 0.0)
    quadrupole: tuple[float, float] = (0.0, 0.0)
    quadrupole_offdiag: tuple[float, float] = (0.0, 0.0)
    spin_spin_scalar: float = 0.0
    spin_spin_dipole: float = 0.0

    def __post_init__(self) -> None:
        for name in SITE_CONSTANT_NAMES:
            values = getattr(self, name)
            if len(values) != 2 or not all(isfinite(x) for x in values):
                raise ValueError(f"{name} requires two finite site coefficients")
            object.__setattr__(self, name, tuple(float(x) for x in values))
        if not all(isfinite(getattr(self, name)) for name in PAIR_CONSTANT_NAMES):
            raise ValueError("Nuclear-pair hyperfine coefficients must be finite")

    @classmethod
    def from_unit(
        cls,
        unit: EnergyUnit,
        *,
        orbital: tuple[float, float] = (0.0, 0.0),
        fermi: tuple[float, float] = (0.0, 0.0),
        spin_dipole: tuple[float, float] = (0.0, 0.0),
        spin_dipole_offdiag: tuple[float, float] = (0.0, 0.0),
        spin_rotation: tuple[float, float] = (0.0, 0.0),
        quadrupole: tuple[float, float] = (0.0, 0.0),
        quadrupole_offdiag: tuple[float, float] = (0.0, 0.0),
        spin_spin_scalar: float = 0.0,
        spin_spin_dipole: float = 0.0,
    ) -> "HFSConstants":
        """
        Convert explicitly defined hyperfine coefficients to Hartree.

        Inputs:
            unit: EnergyUnit - common input energy/frequency unit
            orbital, fermi, spin_dipole, spin_dipole_offdiag,
            spin_rotation: tuple[float,float] -
                site coefficients in the selected unit
            quadrupole, quadrupole_offdiag: tuple[float,float] - raw tensor
                quadrupole site coefficients in the selected unit
            spin_spin_scalar, spin_spin_dipole: float - pair coefficients

        Returns:
            constants: HFSConstants - coefficients stored in Hartree
        """
        factor = energy_to_au(1.0, unit)
        values = cls(
            orbital,
            fermi,
            spin_dipole,
            spin_dipole_offdiag,
            spin_rotation,
            quadrupole,
            quadrupole_offdiag,
            spin_spin_scalar,
            spin_spin_dipole,
        )
        return cls(
            **{
                field.name: tuple(x * factor for x in value) if isinstance(value, tuple) else value * factor
                for field in fields(cls)
                for value in (getattr(values, field.name),)
            }
        )


@dataclass(frozen=True)
class HFSConstantsTable:
    """
    Discrete vibrational hyperfine constants with explicit source units.

    Members:
        entries: tuple[tuple[int,HFSConstants],...] - unique ascending v values
            and coefficients stored in Hartree; no cross-v coupling implied
    """

    entries: tuple[tuple[int, HFSConstants], ...]

    def __post_init__(self) -> None:
        levels = tuple(v for v, _ in self.entries)
        if any(v < 0 for v in levels) or levels != tuple(sorted(set(levels))):
            raise ValueError("Hyperfine tables require unique ascending nonnegative v values")

    def for_v(self, v: int) -> HFSConstants:
        """Return one explicitly supplied vibrational constants set."""
        for level, constants in self.entries:
            if level == v:
                return constants
        raise ValueError(f"No hyperfine constants were supplied for v={v}; available: {tuple(x[0] for x in self.entries)}")


def load_hfs_constants_csv(path: str | Path) -> HFSConstantsTable:
    """
    Read a long-format vibrational hyperfine constants CSV.

    Inputs:
        path: str | Path - CSV with header v,nucleus,constant,value,unit.
            nucleus is 1 or 2 for site constants and 'pair' for pair constants.
            Names are the HFSConstants field names. Missing constants within
            an explicitly supplied v are zero; a missing v is an error.
            Comments beginning with # are ignored. Units use ENERGY_TO_AU.

    Returns:
        table: HFSConstantsTable - validated coefficients in Hartree
    """
    by_v: dict[int, dict[str, tuple[float, float] | float]] = {}
    seen: set[tuple[int, str, str]] = set()
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.lstrip().startswith("#"))
        if tuple(x.strip() for x in reader.fieldnames or ()) != HFS_CONSTANT_COLUMNS:
            raise ValueError("Hyperfine CSV header must be v,nucleus,constant,value,unit")
        for number, row in enumerate(reader, 2):
            try:
                text_v, nucleus, name = (
                    row["v"].strip(),
                    row["nucleus"].strip(),
                    row["constant"].strip(),
                )
                v = int(text_v)
                value, unit = float(row["value"]), row["unit"].strip()
                if v < 0 or str(v) != text_v or not isfinite(value) or unit not in ENERGY_TO_AU:
                    raise ValueError("invalid v, value, or unit")
                if not ((name in SITE_CONSTANT_NAMES and nucleus in ("1", "2")) or (name in PAIR_CONSTANT_NAMES and nucleus == "pair")):
                    raise ValueError("invalid constant or nucleus designation")
                key = (v, nucleus, name)
                if key in seen:
                    raise ValueError("duplicate constant")
                seen.add(key)
                converted = energy_to_au(value, cast(EnergyUnit, unit))
                data = by_v.setdefault(v, {})
                if name in SITE_CONSTANT_NAMES:
                    pair = list(cast(tuple[float, float], data.get(name, (0.0, 0.0))))
                    pair[int(nucleus) - 1] = converted
                    data[name] = tuple(pair)
                else:
                    data[name] = converted
            except (ValueError, TypeError, AttributeError, KeyError) as error:
                raise ValueError(f"Invalid hyperfine CSV row {number}: {error}") from error
    if not by_v:
        raise ValueError("Hyperfine constants CSV contains no data")
    return HFSConstantsTable(tuple((v, HFSConstants(**data)) for v, data in sorted(by_v.items())))
