"""Editable PyTICC inputs using the core's TOML types and dispatch rules."""

from __future__ import annotations

import tomllib
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import tomli_w

from .config import Project
from .schema import Field

_STEPS = {
    "channels": 2,
    "approximation": 2,
    "electric": 2,
    "magnetic": 2,
    "potential_grid": 3,
    "quadrature": 3,
    "propagation": 4,
    "spin": 1,
    "triatom_basis": 1,
    "basis": 1,
    "basis_X": 1,
    "basis_Y": 1,
}
_CHOICES = {
    "boundary": ("adiabatic", "capture"),
    "device": ("auto", "cpu", "gpu"),
    "method": ("exact", "cs", "nncc"),
    "embedding": ("bisector_z", "bisector_x", "jacobi_z"),
    "compression": ("fast", "small", "none"),
}
_HINTS = {
    "M": "Conserved space-fixed projection M.",
    "Jtot": "Total angular momentum J.",
    "energies_cm": "Energy grid in cm⁻¹ or a quoted filename.",
    "collision_energies_cm": "Collision energy grid in cm⁻¹ or a quoted filename.",
    "energies_eV": "Energy grid in eV.",
    "boundaries": "Radial interval boundaries in bohr.",
    "half_steps": "One half-step in bohr per interval.",
    "memory_mb": "Memory budget in MiB.",
}


def system_name(data: dict[str, Any]) -> str:
    """Resolve the geometry without loading a PES or executing plugins."""
    from pyticc.input.driver import _resolve_scattering_type, _validate_input_keys

    if not isinstance(data, dict) or "ui" in data:
        raise ValueError("Expected a PyTICC calculation input")
    if data.get("type") in ("ABC", "A+BCD", "ABC+DE", "A+BC_Delves"):
        _validate_input_keys(data)
        return data["type"]
    code = _resolve_scattering_type(data).value
    if code != "spin_resolved":
        return code
    spin = data.get("spin", {})
    if not isinstance(spin, dict):
        raise ValueError("Expected a spin table")
    if "atom_X" in spin or "atom_X" in data:
        pair = "A+B"
    elif "diatom_X" in spin or "diatom_X" in data:
        pair = "AB+CD"
    else:
        pair = "A+BC"
    if any(isinstance(table, dict) and {"I", "hfs_constants", "hfs_constants_csv"}.intersection(table) for table in spin.values()):
        return pair + "_hyperfine"
    return pair + "_fine_structure"


def examples() -> dict[str, Path]:
    """Discover checkout examples, including new systems added by the core."""
    base = Path(__file__).resolve().parents[2] / "example"
    return {path.parents[1].name: path for path in sorted(base.glob("*/parameter/input.toml"))}


def _leaves(table: dict[str, Any], group: str = "") -> Iterator[tuple[str, dict[str, Any], str]]:
    for key, value in table.items():
        name = f"{group}.{key}" if group else key
        if isinstance(value, dict):
            yield from _leaves(value, name)
        elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            for i, item in enumerate(value):
                yield from _leaves(item, f"{name}[{i}]")
        else:
            yield group, table, key


def _step(group: str, key: str) -> int:
    if group.startswith("spin.interaction."):
        return 2
    if group:
        return _STEPS.get(group.partition(".")[0], 0)
    if key.startswith(("energies", "collision_energies")) or key.startswith("incident_"):
        return 4
    if key in ("Jtot", "M", "system_parity", "reflection_symmetry", "molecule_exchange", "lmax", "jmax", "reduced_mass_amu"):
        return 2
    return 0


def _display(value: Any, *, quoted: bool = False) -> str:
    if isinstance(value, str) and not quoted:
        return value
    if isinstance(value, list):
        return "[" + ", ".join(_display(item, quoted=True) for item in value) + "]"
    return tomli_w.dumps({"v": value}).partition("=")[2].strip()


def native_fields(project: Project, step: int) -> list[Field]:
    """Group native parameters by task, retaining all unrecognized fields."""
    result = []
    if step == 0:
        result = [
            Field("project", "name", "Project"),
            Field("project", "workspace", "Input base directory", path=True, directory=True),
            Field("output", "directory", "Result directory", path=True, directory=True),
        ]
    for index, (group, table, key) in enumerate(_leaves(project.native or {})):
        if step != _step(group, key):
            continue
        value = table[key]
        token = str(index)
        project.sections.setdefault("params", {}).setdefault(token, _display(value))
        choices = ("true", "false") if isinstance(value, bool) else _CHOICES.get(key, ())
        if key == "unit" and group in ("electric", "magnetic"):
            choices = ("au", "kV/cm") if group == "electric" else ("G", "T", "mT", "kG", "au")
        if _display(value) not in choices:
            choices = ()
        path = isinstance(value, str) and (key.endswith("_csv") or key in ("model", "triatom_total", "path", "file"))
        hint = _HINTS.get(key, "")
        if group in ("electric", "magnetic") and key in ("strength", "strengths"):
            if group == "electric" and any(name.startswith("unit_dipoles") for name in table):
                hint = "Explicit dipole matrices require a single strength."
            else:
                hint = "Enter one strength or a TOML array for a field scan."
        result.append(
            Field(
                "params",
                token,
                key,
                choices,
                path=path,
                directory=path and project.path(value).is_dir(),
                group=group or "System",
                hint=hint,
            )
        )
    return result


def edited_input(project: Project) -> dict[str, Any]:
    """Apply changed controls to a copy and reject malformed TOML before launch."""
    if project.native is None:
        raise ValueError("Open a native input first")
    data = deepcopy(project.native)
    for index, (group, table, key) in enumerate(_leaves(data)):
        text = project.sections.get("params", {}).get(str(index))
        original = table[key]
        if text is None or text == _display(original):
            continue
        if isinstance(original, str) and key in ("energies_cm", "collision_energies_cm") and not text.startswith(("[", '"', "'")):
            table[key] = text
            continue
        if isinstance(original, str) and key not in ("K_cut", "energies_cm", "collision_energies_cm"):
            table[key] = text
            continue
        if key == "K_cut" and text == "none":
            table[key] = text
            continue
        try:
            parsed = tomllib.loads(f"value = {text}")
            if len(parsed) != 1 or isinstance(parsed["value"], dict):
                raise ValueError("Enter one TOML value")
            table[key] = parsed["value"]
        except ValueError as exc:
            raise ValueError(f"{group or 'System'} / {key}: {exc}") from exc
    for section_name in ("electric", "magnetic"):
        field_cfg = data.get(section_name)
        if isinstance(field_cfg, dict):
            if "strength" in field_cfg and "strengths" in field_cfg:
                raise ValueError(f"Choose one {section_name}-field strength or a scan")
            if isinstance(field_cfg.get("strength"), list):
                field_cfg["strengths"] = field_cfg.pop("strength")
            elif "strengths" in field_cfg and isinstance(field_cfg["strengths"], (float, int)):
                field_cfg["strength"] = field_cfg.pop("strengths")
            if section_name == "electric" and "strengths" in field_cfg and any(name.startswith("unit_dipoles") for name in field_cfg):
                raise ValueError("Field scans require response tables instead of explicit unit dipoles")
    system_name(data)
    return data
