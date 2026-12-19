"""State-resolved electric-response tables keyed by signed Lambda."""

import csv
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from numpy.typing import ArrayLike

from pyticc.electric.response import (
    ElectricResponseTable,
    ElectricResponseValues,
    _read_tables,
    load_electric_response_csv,
)


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ElectronicElectricResponseTable:
    r"""
    Electric-response functions resolved by signed doubled Lambda.

    Formula:
        For every retained signed projection two_lambda = 2 Lambda, the table
        stores the tabulated columns

        mu_z(r) and optional diagonal and off-diagonal alpha and beta components.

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
    """Load r, two_lambda, mu_z (alias mu) and optional response columns in atomic units."""
    return ElectronicElectricResponseTable(tuple(_read_tables(path, resolved=True).items()))


def load_response_csv(path: str | Path) -> ElectricResponseTable | ElectronicElectricResponseTable:
    """Load a scalar or state-resolved electric-response CSV by its header."""
    csv_path = Path(path).expanduser()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        header = tuple(name.strip() for name in next(csv.reader(stream), ()))
    if "two_lambda" in header:
        return load_electronic_response_csv(csv_path)
    return load_electric_response_csv(csv_path)
