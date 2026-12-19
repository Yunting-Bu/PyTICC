import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

ELECTRIC_RESPONSE_COLUMNS = ("r", "mu_z", "alpha_xx", "alpha_zz", "beta_zzz", "beta_xxz", "alpha_xx_off", "beta_xxz_off")


# ----------------------------------------------------------------------------------------
def _readonly_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.array(values, dtype=np.float64, copy=True)
    if array.ndim != 1:
        message = f"{name} must be one-dimensional, but got shape {array.shape}"
        logger.error(message)
        raise ValueError(message)
    if not np.all(np.isfinite(array)):
        message = f"{name} contains non-finite values"
        logger.error(message)
        raise ValueError(message)
    array.setflags(write=False)
    return array


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ElectricResponseValues:
    """
    Electric-response components evaluated at one or more bond lengths.

    Members:
        mu_z: NDArray[np.float64] - body-fixed dipole component along the
            molecular axis, shape (...)
        alpha_xx: NDArray[np.float64] - perpendicular dipole polarizability,
            shape (...)
        alpha_zz: NDArray[np.float64] - parallel dipole polarizability,
            shape (...)
        beta_zzz: NDArray[np.float64] - parallel first hyperpolarizability,
            shape (...)
        beta_xxz: NDArray[np.float64] - mixed first hyperpolarizability,
            shape (...)
        alpha_xx_off: real <+1|alpha_xx|-1> in atomic units, shape (...)
        beta_xxz_off: real <+1|beta_xxz|-1> in atomic units, shape (...)
    """

    mu_z: NDArray[np.float64]
    alpha_xx: NDArray[np.float64] | None = None
    alpha_zz: NDArray[np.float64] | None = None
    beta_zzz: NDArray[np.float64] | None = None
    beta_xxz: NDArray[np.float64] | None = None
    alpha_xx_off: NDArray[np.float64] | None = None
    beta_xxz_off: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        names = [name for name in ELECTRIC_RESPONSE_COLUMNS[1:] if name == "mu_z" or getattr(self, name) is not None]
        arrays = tuple(np.array(getattr(self, name), dtype=np.float64, copy=True) for name in names)
        if len({array.shape for array in arrays}) != 1:
            message = f"Electric-response components must have one common shape, but got {[array.shape for array in arrays]}"
            logger.error(message)
            raise ValueError(message)
        if not all(np.all(np.isfinite(array)) for array in arrays):
            message = "Electric-response values contain non-finite entries"
            logger.error(message)
            raise ValueError(message)
        for name, array in zip(names, arrays, strict=True):
            array.setflags(write=False)
            object.__setattr__(self, name, array)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ElectricResponseTable:
    """
    Tabulated diatomic electric-response properties in atomic units.

    Only r and mu_z are required. Absent components remain None.
    Rows are sorted by bond length during initialization. Every response column
    is reordered with the same permutation, so tensor components remain paired
    with their original bond length.

    Members:
        r: NDArray[np.float64] - bond lengths in bohr, shape (n_r,)
        mu_z: NDArray[np.float64] - body-fixed dipole component, shape (n_r,)
        alpha_xx: NDArray[np.float64] - perpendicular polarizability,
            shape (n_r,)
        alpha_zz: NDArray[np.float64] - parallel polarizability, shape (n_r,)
        beta_zzz: NDArray[np.float64] - parallel first hyperpolarizability,
            shape (n_r,)
        beta_xxz: NDArray[np.float64] - mixed first hyperpolarizability,
            shape (n_r,)
        alpha_xx_off: real <+1|alpha_xx|-1> in atomic units, shape (n_r,)
        beta_xxz_off: real <+1|beta_xxz|-1> in atomic units, shape (n_r,)
    """

    r: NDArray[np.float64]
    mu_z: NDArray[np.float64]
    alpha_xx: NDArray[np.float64] | None = None
    alpha_zz: NDArray[np.float64] | None = None
    beta_zzz: NDArray[np.float64] | None = None
    beta_xxz: NDArray[np.float64] | None = None
    alpha_xx_off: NDArray[np.float64] | None = None
    beta_xxz_off: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        arrays = {
            name: _readonly_vector(getattr(self, name), name)
            for name in ELECTRIC_RESPONSE_COLUMNS
            if name in ("r", "mu_z") or getattr(self, name) is not None
        }
        sizes = {array.size for array in arrays.values()}
        if len(sizes) != 1:
            message = f"Electric-response columns must have one common length, but got {[array.size for array in arrays.values()]}"
            logger.error(message)
            raise ValueError(message)
        if arrays["r"].size < 2:
            message = "Electric-response CSV must contain at least two rows"
            logger.error(message)
            raise ValueError(message)

        order = np.argsort(arrays["r"], kind="stable")
        arrays = {name: array[order] for name, array in arrays.items()}
        if np.any(np.diff(arrays["r"]) == 0.0):
            message = "Electric-response bond lengths must not contain duplicates"
            logger.error(message)
            raise ValueError(message)
        for name, array in arrays.items():
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    def evaluate(self, r: ArrayLike) -> ElectricResponseValues:
        r"""
        Interpolate all electric-response components with natural cubic splines.

        Formula:
            For each response component f(r), construct a piecewise cubic
            polynomial S(r) satisfying

            S(r_i) = f(r_i),
            S'(r_i^-) = S'(r_i^+),
            S''(r_i^-) = S''(r_i^+),

            with the natural boundary conditions

            S''(r_0) = S''(r_{n_r-1}) = 0.

            Extrapolation outside [r_0, r_{n_r-1}] is not allowed.

        Inputs:
            r: ArrayLike - bond length or bond-length array in bohr, shape (...)

        Returns:
            response: ElectricResponseValues - interpolated response components
                in atomic units, each with shape (...)
        """
        points = np.asarray(r, dtype=np.float64)
        if not np.all(np.isfinite(points)):
            message = "Interpolation coordinates contain non-finite values"
            logger.error(message)
            raise ValueError(message)
        if np.any(points < self.r[0]) or np.any(points > self.r[-1]):
            message = f"Interpolation coordinates must lie within [{self.r[0]}, {self.r[-1]}] bohr"
            logger.error(message)
            raise ValueError(message)

        names = [name for name in ELECTRIC_RESPONSE_COLUMNS[1:] if getattr(self, name) is not None]
        values = np.column_stack([getattr(self, name) for name in names])
        interpolated = CubicSpline(self.r, values, axis=0, bc_type="natural", extrapolate=False)(points)
        return ElectricResponseValues(**{name: interpolated[..., i] for i, name in enumerate(names)})


def _read_tables(path: str | Path, *, resolved: bool) -> dict[int, ElectricResponseTable]:
    """Group response columns by doubled Lambda, using key zero for scalar data."""
    grouped: dict[int, dict[str, list[float]]] = {}
    with Path(path).expanduser().open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = [name.strip() for name in reader.fieldnames or ()]
        names = ["mu_z" if key == "mu" else key for key in names]
        columns = [key for key in names if key != "two_lambda"]
        if (
            ("two_lambda" in names) != resolved
            or len(set(names)) != len(names)
            or not {"r", "mu_z"} <= set(columns) <= set(ELECTRIC_RESPONSE_COLUMNS)
        ):
            raise ValueError(
                f"Invalid response CSV header {names}. Require r, mu_z (or mu){', two_lambda' if resolved else ''}. "
                f"Optional columns are {ELECTRIC_RESPONSE_COLUMNS[2:]}"
            )
        reader.fieldnames = names
        for number, row in enumerate(reader, 2):
            try:
                if None in row:
                    raise ValueError("extra column")
                key = int(row["two_lambda"]) if resolved else 0
                if key % 2:
                    raise ValueError("two_lambda must be an even integer")
                if key not in grouped:
                    grouped[key] = {name: [] for name in columns}
                for name in columns:
                    grouped[key][name].append(float(row[name]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid response in {path} at line {number}: {error}") from error
    if not grouped:
        raise ValueError(f"Electric-response CSV {path} contains no data rows")
    return {key: ElectricResponseTable(**{k: np.asarray(v) for k, v in data.items()}) for key, data in grouped.items()}


def load_electric_response_csv(path: str | Path) -> ElectricResponseTable:
    """Load a scalar CSV with required r and mu_z (alias mu) and optional alpha and beta components in atomic units."""
    return _read_tables(path, resolved=False)[0]
