"""Load trusted local PyTICC numerical plugins and bind input parameters."""

import csv
import runpy
import tomllib
from pathlib import Path
from typing import Any, cast

from pyticc.constants import ENERGY_TO_AU, EnergyUnit, energy_to_au
from pyticc.tensor.compiler import Operator, TensorTerm
from pyticc.tensor.field import FieldResult, FieldTerm

from .runtime import bind


def _vibrational(path: Path, names: set[str]) -> dict[str, dict[int, float]]:
    result = {name: {} for name in names}
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        if len(rows.fieldnames or ()) != len(names) + 2 or set(rows.fieldnames or ()) != names | {"v", "unit"}:
            raise ValueError("Expected v, parameter columns and unit")
        for row in rows:
            if None in row or None in row.values() or row["unit"] not in ENERGY_TO_AU:
                raise ValueError(f"Invalid row or unit at line {rows.line_num}")
            v = int(row["v"])
            for name, table in result.items():
                if v < 0 or v in table:
                    raise ValueError(f"Invalid or duplicate v={v}")
                table[v] = energy_to_au(float(row[name]), cast(EnergyUnit, row["unit"]))
    return result


def load_plugin(
    path: str | Path,
    parameters: dict[str, Any] | None = None,
    *,
    unit: EnergyUnit = "au",
    parameters_csv: str | Path | None = None,
    expected: tuple[str, ...] | None = None,
) -> tuple[TensorTerm, ...] | tuple[FieldTerm, ...]:
    """Load executable Python from a trusted, explicitly selected plugin directory.

    Inputs:
        path: exported directory with plugin.toml and kernel.py.
        parameters, unit: constants, Python callbacks and their energy unit.
        parameters_csv: optional table with v, coefficient columns and unit.
        expected: allowed internal bases for this extension point.

    Returns:
        Ordered terms bound to physical inputs. No symbolic derivation runs.
    """
    directory = Path(path)
    with (directory / "plugin.toml").open("rb") as f:
        meta = tomllib.load(f)
    if meta.get("version") != 1 or meta.get("kernel") != "kernel.py":
        raise ValueError("Unsupported PyTICC plugin format")
    if expected is not None and meta.get("basis") not in expected:
        raise ValueError(f"Wrong plugin basis, expected {expected}")
    module = runpy.run_path(str(directory / "kernel.py"))
    if meta["basis"] in ("Electric", "Magnetic"):
        if parameters_csv is not None:
            raise ValueError("Bind field parameters directly, without a vibrational CSV")
        model = module.get("MODEL")
        if not isinstance(model, FieldResult) or model.basis != meta["basis"] or module.get("manifest_terms", lambda: None)() != meta.get("terms"):
            raise ValueError("Field plugin manifest and kernel disagree")
        return module["bind"](parameters or {}, unit=unit)
    kernels = module["KERNELS"]
    if not kernels or any(not isinstance(op, Operator) or op.basis != meta["basis"] for _, _, op in kernels):
        raise ValueError("Plugin basis and kernel disagree")
    if [(x["parameter"], x["kind"]) for x in meta["terms"]] != [(name, kind) for name, kind, _ in kernels]:
        raise ValueError("Plugin manifest and kernel parameters disagree")
    if parameters_csv is not None:
        if parameters or unit != "au":
            raise ValueError("CSV provides both coefficients and units")
        parameters = _vibrational(Path(parameters_csv), {name for name, _, _ in kernels if name})
    return bind(kernels, parameters or {}, unit)


def configured_terms(table: dict[str, Any], base: Path, expected: tuple[str, ...]) -> tuple[TensorTerm, ...] | tuple[FieldTerm, ...]:
    """Resolve explicitly enabled spin plugins relative to the parent calculation TOML."""
    result = []
    entries = table.get("plugins", [])
    if not isinstance(entries, list):
        raise ValueError("plugins must be an array of tables")
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("enabled", True), bool):
            raise ValueError("Expected a plugin table with an optional boolean enabled")
        if not entry.get("enabled", True):
            continue
        if set(entry) - {"path", "enabled", "parameters", "parameters_csv"} or "path" not in entry:
            raise ValueError("Expected plugin path and parameters or parameters_csv")
        params = dict(entry.get("parameters", {}))
        unit = params.pop("unit", "au")
        for name, value in params.items():
            if isinstance(value, str) and ":" in value:
                file, callback = value.rsplit(":", 1)
                params[name] = runpy.run_path(str(base / file))[callback]
        csv_path = base / entry["parameters_csv"] if "parameters_csv" in entry else None
        result.extend(load_plugin(base / entry["path"], params, unit=unit, parameters_csv=csv_path, expected=expected))
    return tuple(result)
