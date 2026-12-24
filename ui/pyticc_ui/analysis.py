"""Offline observables from the same archives used by the Python API."""

from __future__ import annotations

import csv
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from .config import Project, literal, write_toml
from .schema import Field

_QUANTITIES = ("Probability", "ICS", "DCS", "Collision rate", "Thermal rate")
_DEFAULTS = {
    "quantity": "Probability",
    "probability": "transition",
    "cross_section": "state_to_state",
    "scope": "total",
    "angles": "181",
    "field_unit": "auto",
    "temperatures": "[1, 10, 100, 300]",
}


def analysis_fields(project: Project) -> list[Field]:
    """Show only options supported by the selected observable."""
    values = project.sections.setdefault("analysis", {})
    for key, value in _DEFAULTS.items():
        values.setdefault(key, value)
    quantity = values["quantity"]
    result = [
        Field(
            "analysis",
            "archive",
            "S matrices (.ptsm)",
            path=True,
            hint="Use a file or a glob such as runs/*/smatrix.ptsm for multiple partial waves.",
        ),
        Field("analysis", "quantity", "Observable", _QUANTITIES),
    ]
    if quantity == "Probability":
        key, kinds = "probability", ("transition", "tmatrix", "capture")
    elif quantity == "DCS":
        key, kinds = "differential", ("state_to_state", "total")
        values.setdefault(key, kinds[0])
    else:
        key, kinds = "cross_section", ("state_to_state", "total", "capture")
    result.extend(
        [
            Field("analysis", key, "Kind", kinds),
            Field("analysis", "initial", "Initial state", placeholder="Choose States… or enter v=0, j=0"),
        ]
    )
    if values[key] not in ("capture", "total"):
        result.append(Field("analysis", "final", "Final state", placeholder="Blank for all"))
    if quantity == "DCS":
        result.append(Field("analysis", "angles", "θ points (0 to π)", hint="Exact CC only. Azimuth and incident angles use the core defaults."))
    if quantity == "Thermal rate":
        result.append(Field("analysis", "temperatures", "Temperatures (K)"))
    return result + [
        Field("analysis", "scope", "Energy filter", ("total", "collision")),
        Field("analysis", "energy_range", "Energy range (cm⁻¹)", placeholder="[min, max] or blank"),
        Field(
            "analysis",
            "field_unit",
            "Field unit",
            ("auto", "kV/cm", "G", "mT", "kG", "T", "au"),
            hint="Auto uses G for magnetic scans and kV/cm for electric scans.",
        ),
        Field("analysis", "field_range", "Field range", placeholder="[min, max] or blank"),
        Field("analysis", "J_max", "Maximum J", placeholder="All"),
        Field("analysis", "M_max", "Maximum |M|", placeholder="All"),
    ]


def state_options(path: Path) -> list[tuple[str, str]]:
    """List archive state labels with unambiguous physical selectors."""
    from pyticc.postprocess import load_smatrix
    from pyticc.postprocess.adapters import normalize_results

    states = normalize_results(load_smatrix(path, energy_indices=[0])).all_states()
    return [(state.label, ", ".join(f"{k}={v}" for k, v in state.fields if v is not None)) for state in states]


def _selector(text: str) -> dict[str, Any]:
    if not text.strip():
        raise ValueError("Choose an initial state with States…")
    return tomllib.loads("state = {" + text + "}")["state"]


def _calculate(project: Project) -> Any:
    from pyticc import postprocess as pp

    options = project.sections["analysis"]
    quantity = options["quantity"]
    data = pp.load_smatrix(project.path(options["archive"]))
    unit = options.get("field_unit", "auto")
    if unit == "auto":
        unit = "G" if getattr(data[0], "field_kind", None) == "magnetic" else "kV/cm"
    kwargs = dict(initial=_selector(options["initial"]), energy_scope=options["scope"], energy_unit="cm-1", field_unit=unit)
    for name in ("energy_range", "field_range", "J_max", "M_max"):
        if options.get(name, "").strip():
            kwargs[name] = literal(options[name])
    key = {"Probability": "probability", "DCS": "differential"}.get(quantity, "cross_section")
    kind = options[key]
    if kind not in ("capture", "total") and options.get("final", "").strip():
        kwargs["final"] = _selector(options["final"])
    if quantity == "Probability":
        return pp.probability(data, kind=kind, **kwargs)
    if quantity == "DCS":
        count = int(options["angles"])
        if count < 2:
            raise ValueError("Use at least two polar angles")
        return pp.dcs(data, kind=kind, theta=np.linspace(0, np.pi, count), unit="A2/sr", **kwargs)
    ics = pp.ics(data, kind=kind, unit="A2", **kwargs)
    if quantity == "Collision rate":
        return pp.collision_rate(ics)
    if quantity == "Thermal rate":
        return pp.rate(ics, temperatures=literal(options["temperatures"]))
    return ics


def _write_table(path: Path, result: Any, quantity: str, unit: str) -> None:
    from pyticc import AU2CM

    axes = result.axes
    if unit == "auto":
        unit = "G" if result.initial_state.kind == "magnetic" else "kV/cm"
    fields = result.strengths(unit)
    columns = {
        "block": "block",
        "final": "final",
        "theta": "theta_rad",
        "phi": "phi_rad",
        "field": "field_" + unit.replace("/", "_"),
        "temperature": "temperature_K",
    }
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        headers = ["initial"]
        for axis in axes:
            headers.extend(["Etot_cm-1", "Ecoll_cm-1"] if axis == "energy" else [columns[axis]])
        writer.writerow([*headers, f"{quantity} ({getattr(result, 'unit', '1')})"])
        for indices, value in np.ndenumerate(result.values):
            position = dict(zip(axes, indices, strict=True))
            row = [result.initial_state.label]
            for axis, index in position.items():
                if axis == "energy":
                    entry = (position["field"], index) if "field" in position else index
                    row.extend([result.energies_au[entry] * AU2CM, result.collision_energies_au[entry] * AU2CM])
                elif axis == "field":
                    row.append(fields[index])
                elif axis == "block":
                    row.append(result.blocks[index].label)
                elif axis == "final":
                    row.append(result.final_states[index].label)
                elif axis == "temperature":
                    row.append(result.temperatures_K[index])
                else:
                    row.append(getattr(result, axis)[index])
            writer.writerow([*row, value])


def analyze(project: Project, directory: Path) -> None:
    """Compute an observable and expose its CSV and any core warnings in Results."""
    from loguru import logger

    result = _calculate(project)
    quantity = project.get("analysis", "quantity")
    path = directory / "observable.csv"
    _write_table(path, result, quantity, project.get("analysis", "field_unit") or "auto")
    reports = {quantity: path.name}
    if result.warnings:
        for warning in result.warnings:
            logger.warning(warning)
        (directory / "warnings.txt").write_text("\n".join(result.warnings), encoding="utf-8")
        reports["Warnings"] = "warnings.txt"
    write_toml(directory / "artifacts.toml", {"reports": reports, "archive": project.get("analysis", "archive")})
