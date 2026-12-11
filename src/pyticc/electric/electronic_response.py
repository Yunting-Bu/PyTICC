"""State-resolved axial electric-response tables keyed by signed Lambda."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger
from numpy.typing import ArrayLike

from pyticc.electric.response import (
    ELECTRIC_RESPONSE_COLUMNS,
    ElectricResponseTable,
    ElectricResponseValues,
    load_electric_response_csv,
)

ELECTRONIC_RESPONSE_COLUMNS = ("r", "two_lambda", "mu_z", "alpha_xx", "alpha_zz", "beta_zzz", "beta_xxz")


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ElectronicElectricResponseTable:
    r"""
    Axial electric-response functions resolved by signed doubled Lambda.

    Formula:
        For every retained signed projection two_lambda = 2 Lambda, the table
        stores the tabulated columns

        mu_z(r), alpha_xx(r), alpha_zz(r), beta_zzz(r), beta_xxz(r).

        Permanent-dipole Stark calculations use mu_z(r), which is invariant
        under Lambda -> -Lambda by axial reflection symmetry.

    Members:
        components: tuple[tuple[int, ElectricResponseTable], ...] - sorted
            (two_lambda, response table) pairs
    """

    components: tuple[tuple[int, ElectricResponseTable], ...]

    def __post_init__(self) -> None:
        if not self.components:
            raise ValueError("ElectronicElectricResponseTable requires at least one component")
        for two_lambda, table in self.components:
            if isinstance(two_lambda, bool) or not isinstance(two_lambda, int) or two_lambda % 2:
                raise ValueError(f"two_lambda must be an even integer, but got {two_lambda!r}")
            if not isinstance(table, ElectricResponseTable):
                raise TypeError("Electronic response components must be ElectricResponseTable objects")
        keys = tuple(two_lambda for two_lambda, _ in self.components)
        if len(set(keys)) != len(keys):
            raise ValueError("Electronic response components must have unique two_lambda values")
        object.__setattr__(self, "components", tuple(sorted(self.components, key=lambda item: item[0])))

    @property
    def two_lambda_values(self) -> tuple[int, ...]:
        """Return the available signed doubled Lambda values."""
        return tuple(two_lambda for two_lambda, _ in self.components)

    def table(self, two_lambda: int) -> ElectricResponseTable:
        """Return the component table for one signed doubled Lambda."""
        for key, table in self.components:
            if key == two_lambda:
                return table
        message = f"two_lambda={two_lambda} is unavailable; available components are {self.two_lambda_values}"
        logger.error(message)
        raise KeyError(message)

    def evaluate(self, r: ArrayLike) -> dict[int, ElectricResponseValues]:
        """Interpolate every component at the requested bond lengths."""
        return {two_lambda: table.evaluate(r) for two_lambda, table in self.components}


# ----------------------------------------------------------------------------------------
def load_electronic_response_csv(path: str | Path) -> ElectronicElectricResponseTable:
    r"""
    Load one long-format state-resolved electric-response CSV.

    The required header is

    ``r,two_lambda,mu_z,alpha_xx,alpha_zz,beta_zzz,beta_xxz``.

    Every row carries one signed doubled Lambda component. All quantities use
    atomic units, and r is measured in bohr.

    Inputs:
        path: str | Path - CSV file path

    Returns:
        table: ElectronicElectricResponseTable - validated components grouped
            by two_lambda
    """
    csv_path = Path(path).expanduser()
    grouped: dict[int, dict[str, list[float]]] = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(name.strip() for name in reader.fieldnames or ())
        if columns != ELECTRONIC_RESPONSE_COLUMNS:
            message = f"Electronic electric-response CSV header must be {','.join(ELECTRONIC_RESPONSE_COLUMNS)}, but got {','.join(columns)}"
            logger.error(message)
            raise ValueError(message)
        reader.fieldnames = list(columns)

        for line_number, row in enumerate(reader, start=2):
            try:
                two_lambda_text = row["two_lambda"].strip()
                two_lambda = int(two_lambda_text)
                if str(two_lambda) != two_lambda_text or two_lambda % 2:
                    raise ValueError("two_lambda must be an even integer")
                values = [float(row[name]) for name in ELECTRONIC_RESPONSE_COLUMNS if name not in ("r", "two_lambda")]
            except (AttributeError, TypeError, ValueError) as error:
                message = f"Invalid electronic response row in {csv_path} at line {line_number}: {error}"
                logger.error(message)
                raise ValueError(message) from error
            component = grouped.setdefault(two_lambda, {name: [] for name in ELECTRIC_RESPONSE_COLUMNS})
            component["r"].append(float(row["r"]))
            for name, value in zip(ELECTRIC_RESPONSE_COLUMNS[1:], values, strict=True):
                component[name].append(value)

    if not grouped:
        message = f"Electronic electric-response CSV {csv_path} contains no data rows"
        logger.error(message)
        raise ValueError(message)

    components = tuple(
        (
            two_lambda,
            ElectricResponseTable(
                r=np.asarray(values["r"], dtype=np.float64),
                mu_z=np.asarray(values["mu_z"], dtype=np.float64),
                alpha_xx=np.asarray(values["alpha_xx"], dtype=np.float64),
                alpha_zz=np.asarray(values["alpha_zz"], dtype=np.float64),
                beta_zzz=np.asarray(values["beta_zzz"], dtype=np.float64),
                beta_xxz=np.asarray(values["beta_xxz"], dtype=np.float64),
            ),
        )
        for two_lambda, values in sorted(grouped.items())
    )
    return ElectronicElectricResponseTable(components)


# ----------------------------------------------------------------------------------------
def load_response_csv(path: str | Path) -> ElectricResponseTable | ElectronicElectricResponseTable:
    """Load a scalar or state-resolved electric-response CSV by its header."""
    csv_path = Path(path).expanduser()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        header = tuple(name.strip() for name in next(csv.reader(stream), ()))
    if header == ELECTRIC_RESPONSE_COLUMNS:
        return load_electric_response_csv(csv_path)
    if header == ELECTRONIC_RESPONSE_COLUMNS:
        return load_electronic_response_csv(csv_path)
    message = (
        f"Electric-response CSV header must be either {','.join(ELECTRIC_RESPONSE_COLUMNS)} "
        f"or {','.join(ELECTRONIC_RESPONSE_COLUMNS)}, but got {','.join(header)}"
    )
    logger.error(message)
    raise ValueError(message)


# ----------------------------------------------------------------------------------------
