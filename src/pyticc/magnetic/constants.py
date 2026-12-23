"""Discrete atomic and vibrational diatomic Zeeman parameter tables."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from pyticc.constants import G_ELECTRON_FREE

_COLUMNS = ("v", "site", "constant", "value")
_GLOBAL = ("g_L", "g_S", "g_r", "g_l", "g_l_prime", "g_r_e_prime")
_NAMES = (*_GLOBAL, "g_I")


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number, but got {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number, but got {value!r}") from error
    if not isfinite(result):
        raise ValueError(f"{name} must be finite, but got {value!r}")
    return result


@dataclass(frozen=True)
class AtomZeemanConstants:
    """Dimensionless atomic Zeeman factors.

    Members:
        g_L, g_S: orbital and spin factors in Bohr magneton units
        g_I: signed nuclear factor in nuclear magneton units
    """

    g_L: float = 1.0
    g_S: float = G_ELECTRON_FREE
    g_I: float = 0.0

    def __post_init__(self) -> None:
        for name in ("g_L", "g_S", "g_I"):
            object.__setattr__(self, name, _finite_real(getattr(self, name), f"AtomZeemanConstants.{name}"))


@dataclass(frozen=True)
class DiatomZeemanConstants:
    """Dimensionless diatomic Zeeman parameters for one vibrational manifold.

    Members:
        g_L, g_S: electronic orbital and spin factors
        g_r: rotational factor
        g_l: transverse spin correction
        g_l_prime, g_r_e_prime: off-diagonal electronic corrections for Lambda doubling
        g_I: two nuclear factors in site order, in nuclear magneton units
    """

    g_L: float = 1.0
    g_S: float = G_ELECTRON_FREE
    g_r: float = 0.0
    g_l: float = 0.0
    g_l_prime: float = 0.0
    g_r_e_prime: float = 0.0
    g_I: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for name in _GLOBAL:
            object.__setattr__(self, name, _finite_real(getattr(self, name), f"DiatomZeemanConstants.{name}"))
        values = self.g_I
        if not isinstance(values, tuple | list) or len(values) != 2:
            raise ValueError("DiatomZeemanConstants.g_I requires two finite site coefficients")
        converted = tuple(_finite_real(value, "DiatomZeemanConstants.g_I") for value in values)
        object.__setattr__(self, "g_I", converted)

    @classmethod
    def closed_shell(
        cls,
        *,
        g_r: float = 0.0,
        g_I: tuple[float, float] = (0.0, 0.0),
        g_L: float = 1.0,
        g_S: float = G_ELECTRON_FREE,
    ) -> DiatomZeemanConstants:
        """Return 1Sigma constants with all non-axial Lambda-doublet terms set to zero."""
        return cls(g_L=g_L, g_S=g_S, g_r=g_r, g_l=0.0, g_l_prime=0.0, g_r_e_prime=0.0, g_I=g_I)


@dataclass(frozen=True)
class DiatomZeemanConstantsTable:
    """Discrete vibrationally resolved diatomic Zeeman constants.

    Members:
        entries: (v, constants) pairs in strictly increasing vibrational order
    """

    entries: tuple[tuple[int, DiatomZeemanConstants], ...]

    def __post_init__(self) -> None:
        levels = tuple(v for v, _ in self.entries)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in levels):
            raise ValueError("Zeeman constant-table vibrational quantum numbers must be nonnegative integers")
        if levels != tuple(sorted(set(levels))):
            raise ValueError("Zeeman constant-table entries must have unique, ascending v values")
        if any(not isinstance(constants, DiatomZeemanConstants) for _, constants in self.entries):
            raise TypeError("Zeeman constant-table entries must contain DiatomZeemanConstants")

    @property
    def vibrational_levels(self) -> tuple[int, ...]:
        """Return the vibrational indices in ascending order."""
        return tuple(v for v, _ in self.entries)

    def for_v(self, v: int) -> DiatomZeemanConstants:
        """Return the constants for vibrational level v, requiring an exact match."""
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"Vibrational quantum number must be an integer, but got {v!r}")
        for table_v, constants in self.entries:
            if table_v == v:
                return constants
        available = ", ".join(str(value) for value in self.vibrational_levels) or "none"
        raise ValueError(f"No Zeeman constants were supplied for v={v}; available v values: {available}")


def load_zeeman_constants_csv(path: str | Path) -> DiatomZeemanConstantsTable:
    """Load a long-format CSV table (v,site,constant,value) of diatomic Zeeman constants."""
    csv_path = Path(path).expanduser()
    values_by_v: dict[int, dict[str, object]] = {}
    seen: set[tuple[int, str, str]] = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = (line for line in stream if not line.lstrip().startswith("#"))
        reader = csv.DictReader(rows)
        columns = tuple(name.strip() for name in reader.fieldnames or ())
        if columns != _COLUMNS:
            expected = ",".join(_COLUMNS)
            raise ValueError(f"Zeeman constants CSV header must be {expected}, but got {','.join(columns)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                text_v = row["v"].strip()
                v = int(text_v)
                if str(v) != text_v or v < 0:
                    raise ValueError("v must be a nonnegative integer")
                site = row["site"].strip()
                name = row["constant"].strip()
                value = float(row["value"])
                if not isfinite(value):
                    raise ValueError("value must be finite")
                if name not in _NAMES:
                    raise ValueError(f"unknown constant {name!r}; supported constants: {', '.join(_NAMES)}")
                if name == "g_I":
                    if site not in ("1", "2"):
                        raise ValueError("g_I rows require site 1 or 2")
                elif site not in ("", "all"):
                    raise ValueError(f"{name} rows require an empty or 'all' site")
                key = (v, name, site if name == "g_I" else "")
                if key in seen:
                    raise ValueError(f"duplicate entry for v={v}, site={site!r}, constant={name}")
            except (AttributeError, TypeError, ValueError) as error:
                detail = f": {error}" if str(error) else ""
                raise ValueError(f"Invalid Zeeman constant in {csv_path} at line {line_number}{detail}") from error
            seen.add(key)
            data = values_by_v.setdefault(v, {})
            if name == "g_I":
                pair = list(data.get(name, (0.0, 0.0)))  # type: ignore[arg-type]
                pair[int(site) - 1] = value
                data[name] = tuple(pair)
            else:
                data[name] = value

    if not values_by_v:
        raise ValueError(f"Zeeman constants CSV {csv_path} contains no data rows")
    return DiatomZeemanConstantsTable(tuple((v, DiatomZeemanConstants(**data)) for v, data in sorted(values_by_v.items())))
