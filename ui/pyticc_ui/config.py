"""Project files and explicit UI configuration values."""

from __future__ import annotations

import ast
import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomli_w


@dataclass
class Project:
    """One editable calculation project.

    Members:
        name: str - user-visible calculation name.
        system: str - PyTICC scattering type or preparation-only hyperfine mode.
        workspace: Path | None - explicitly selected base directory; None in a new project.
        sections: dict - explicit text values grouped by scientific responsibility.
        source: Path | None - last saved UI project file.
    """

    name: str
    system: str
    workspace: Path | None
    sections: dict[str, dict[str, str]] = field(default_factory=dict)
    source: Path | None = None

    def get(self, section: str, key: str, default: str = "") -> str:
        """Return one editable value without implicit unit conversion."""
        if section == "project":
            return str({"name": self.name, "system": self.system, "workspace": self.workspace or ""}.get(key, default))
        return self.sections.get(section, {}).get(key, default)

    def set(self, section: str, key: str, value: str) -> None:
        """Update one explicit configuration value."""
        if section == "project":
            if key == "workspace":
                self.workspace = Path(value).expanduser().resolve() if value.strip() else None
            elif key == "name":
                self.name = value
            elif key == "system":
                self.system = value
            return
        self.sections.setdefault(section, {})[key] = value
        if section.startswith("monomer_") and key in ("two_jmax", "two_j_values"):
            self.sections[section]["two_j_values" if key == "two_jmax" else "two_jmax"] = ""

    def path(self, value: str) -> Path:
        """Resolve a path relative to the project's workspace."""
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def base_dir(self) -> Path:
        """Return a file-dialog base without assigning an unset workspace."""
        return self.workspace or (self.source.parent if self.source else Path.cwd())

    def to_dict(self) -> dict[str, Any]:
        """Return the versioned, serializable project representation."""
        return {
            "ui": {"version": 1, "name": self.name, "system": self.system, "workspace": str(self.workspace) if self.workspace else ""},
            **self.sections,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: Path | None = None) -> Project:
        """Read an explicit UI configuration dictionary."""
        from .schema import SYSTEMS, default_project, new_project

        ui = data["ui"]
        if ui.get("version") != 1:
            raise ValueError("Unsupported PyTICC UI project version")
        if ui.get("system") not in (*SYSTEMS, ""):
            raise ValueError(f"Unsupported system: {ui.get('system')}")
        workspace = Path(ui["workspace"]).expanduser() if ui["workspace"] else None
        if workspace is not None and not workspace.is_absolute():
            workspace = ((source.parent if source else Path.cwd()) / workspace).resolve()
        sections = default_project(str(ui["system"]), workspace).sections if ui["system"] else new_project().sections
        for name, values in data.items():
            if name == "ui":
                continue
            if not isinstance(values, dict):
                raise ValueError(f"Project section {name} must be a TOML table")
            sections.setdefault(name, {}).update({key: str(value) for key, value in values.items()})
            if "two_j_values" in values and "two_jmax" not in values:
                sections[name]["two_jmax"] = ""
        project = cls(str(ui["name"]), str(ui["system"]), workspace, sections, source)
        _upgrade_rotational_cutoffs(project)
        return project


def _upgrade_rotational_cutoffs(project: Project) -> None:
    """Convert complete legacy selections while preserving sparse physical bases."""
    for values in project.sections.values():
        if values.get("kind") not in ("FS diatom", "HFS diatom") or not values.get("two_j_values", "").strip():
            continue
        if values.get("two_jmax", "").strip():
            values["two_j_values"] = ""
            continue
        try:
            from pyticc.fine_structure.basis import build_primitive_states

            retained = literal(values["two_j_values"])
            if not isinstance(retained, list | tuple) or not retained or any(type(value) is not int or value < 0 for value in retained):
                continue
            maximum = max(retained)
            states = build_primitive_states((0,), range(maximum + 1), literal(values["two_lambda_abs"]), literal(values["two_S"]))
            if tuple(sorted(set(retained))) == tuple(sorted({state.two_j for state in states})):
                values.update(two_jmax=str(maximum), two_j_values="")
        except (ValueError, TypeError):
            continue


def literal(text: str) -> Any:
    """Parse typed parameter values, including explicit None and infinity."""
    if text.strip().lower() in ("none", "null", "auto"):
        return None
    if text.strip().lower() in ("inf", "+inf"):
        return float("inf")
    if text.strip().lower() in ("true", "false"):
        return text.strip().lower() == "true"
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"Invalid parameter value {text!r}; use Python literal syntax") from error


def save_project(project: Project, path: Path) -> None:
    """Atomically save an editable TOML project."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(tomli_w.dumps(project.to_dict()), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    project.source = path


def load_project(path: Path) -> Project:
    """Load a UI project or import a legacy PyTICC TOML calculation."""
    path = path.expanduser().resolve()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if "ui" in data:
        return Project.from_dict(data, path)
    return import_input(data, path)


def import_input(data: dict[str, Any], source: Path) -> Project:
    """Translate the existing TOML front end into editable UI sections."""
    from .schema import default_project

    system = str(data.get("type", "auto"))
    if system == "auto":
        system = "AB+CD" if "diatom_X" in data else "A+BC"
    fs = data.get("fine_structure", {})
    if "atom_X" in fs:
        system = "A+B_fine_structure"
    elif "diatom_X" in fs:
        system = "AB+CD_fine_structure"
    elif "atom" in fs and "diatom" in fs:
        system = "A+BC_both_fs"
    elif "electric" in data:
        system = "A+BC_electric"
    elif fs and system in ("A+BC", "A+BC_fine_structure"):
        system = "A+BC_fine_structure"
    project = default_project(system, source.parent)
    project.name = source.parent.name
    for key in ("Jtot", "two_J", "system_parity", "M", "lmax", "jmax", "magnetic_dipole_coefficient", "molecule_exchange"):
        if key in data:
            if key == "two_J":
                project.set("channels", "J", str(data[key] / 2))
            else:
                project.set("channels", "J" if key == "Jtot" else key, repr(data[key]))
    for name in ("pes", "quadrature"):
        for key, value in data.get(name, {}).items():
            mapped = "directory" if key == "path" and name == "pes" else key
            project.set(name, mapped, repr(value) if isinstance(value, list | bool | dict) else str(value))
    for name, symbol in (("X", "diatom_X"), ("Y", "diatom_Y")):
        if symbol in data:
            project.set(f"monomer_{name}", "elements", repr(data[symbol]))
        for key, value in data.get(f"basis_{name}", {}).items():
            project.set(f"monomer_{name}", key, repr(value))
    if "atom" in data and isinstance(data["atom"], str):
        project.set("monomer_X", "elements", repr([data["atom"]]))
    if "diatom" in data:
        project.set("monomer_Y", "elements", repr(data["diatom"]))
    for key, value in data.get("basis", {}).items():
        project.set("monomer_Y", key, repr(value))
    if "electric" in data:
        electric = data["electric"]
        project.set("monomer_Y", "electric_strength", str(electric.get("strength_au", 0.0)))
        project.set("monomer_Y", "response", str(electric.get("response_csv", "response.csv")))
        for key in ("M", "lmax"):
            project.set("channels", key, project.get("monomer_Y", key, str(data.get(key, 0))))
        project.set("monomer_Y", "M", str(data.get("M", 0)))
    if "reduced_mass_amu" in data:
        project.set("channels", "reduced_mass_amu", str(data["reduced_mass_amu"]))
    for key, value in data.get("channels", {}).items():
        mapped = key.replace("_cut_cm", "_cut")
        project.set("channels", mapped, "None" if value == "none" else repr(value))
    for key, value in data.get("propagation", {}).items():
        project.set("propagation", "memory_mb" if key == "memory_limit_mb" else key, repr(value) if not isinstance(value, str) else value)
    for key, value in data.get("approximation", {}).items():
        project.set("channels", "approx" if key == "method" else key, str(value))
    for key, value in data.get("potential_grid", {}).items():
        project.set("grid", {"radial_boundaries": "boundaries", "radial_half_steps": "half_steps"}.get(key, key), repr(value))
    if "energies_cm" in data:
        value = data["energies_cm"]
        project.set("energy", "kind", "total")
        project.set("energy", "unit", "cm-1")
        project.set("energy", "source", "file" if isinstance(value, str) else "values")
        project.set("energy", "file" if isinstance(value, str) else "values", value if isinstance(value, str) else repr(value))
    for monomer, table in (
        ("X", fs.get("atom_X", fs.get("atom", fs.get("diatom_X", {})))),
        ("Y", fs.get("atom_Y", fs.get("diatom", fs.get("diatom_Y", {})))),
    ):
        for key, value in table.items():
            key = {"constants_csv": "constants", "energy_unit": "level_unit", "energy_zero_au": "energy_zero"}.get(key, key)
            project.set(f"monomer_{monomer}", key, repr(value) if not isinstance(value, str) else value)
    if system == "A+BC_fine_structure" and not any(key in fs for key in ("atom", "diatom", "diatom_X", "atom_X")):
        for key, value in fs.items():
            project.set("monomer_Y", "constants" if key == "constants_csv" else key, repr(value) if not isinstance(value, str) else value)
    if system == "A+BC_diabatic":
        project.set("monomer_Y", "n_state", project.get("pes", "n_state", "2"))
    _upgrade_rotational_cutoffs(project)
    return project


def write_json(path: Path, values: Any) -> None:
    """Atomically write a JSON status or metadata file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
