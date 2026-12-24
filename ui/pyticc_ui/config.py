"""Project files and explicit UI configuration values."""

from __future__ import annotations

import ast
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
        system: str - PyTICC geometry, staged workflow or offline archive.
        workspace: Path | None - explicitly selected base directory; None in a new project.
        sections: dict - explicit text values grouped by scientific responsibility.
        source: Path | None - last saved UI project file.
        native: dict | None - original typed PyTICC input, independent of form edits.
    """

    name: str
    system: str
    workspace: Path | None
    sections: dict[str, dict[str, str]] = field(default_factory=dict)
    source: Path | None = None
    native: dict[str, Any] | None = None

    def get(self, section: str, key: str, default: str = "") -> str:
        """Return one editable value without implicit unit conversion."""
        if section == "project":
            if key in ("geometry", "model"):
                from .schema import geometry, model_name

                return geometry(self.system) if key == "geometry" else model_name(self.system)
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
        ui = {"version": 1, "name": self.name, "system": self.system, "workspace": str(self.workspace) if self.workspace else ""}
        if self.native is not None:
            from .native import edited_input

            return {
                "ui": {**ui, "version": 2},
                "input": edited_input(self),
                "output": self.sections["output"],
                "analysis": self.sections.get("analysis", {}),
                "generator": self.sections.get("generator", {}),
            }
        return {"ui": ui, **self.sections}

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: Path | None = None) -> Project:
        """Read an explicit UI configuration dictionary."""
        from .schema import SYSTEMS, default_project, new_project

        ui = data["ui"]
        if not isinstance(ui, dict) or not all(isinstance(ui.get(key), str) for key in ("workspace", "system", "name")):
            raise ValueError("Invalid UI project header")
        if ui.get("version") == 1 and ui["system"] == "hyperfine":
            ui = {**ui, "system": "AB+CD_hyperfine"}
        if ui.get("version") not in (1, 2):
            raise ValueError("Unsupported PyTICC UI project version")
        if ui["version"] == 1 and ui["system"] not in (*SYSTEMS, "", "Archive"):
            raise ValueError(f"Unsupported system: {ui.get('system')}")
        workspace = Path(ui["workspace"]).expanduser() if ui["workspace"] else None
        if workspace is not None and not workspace.is_absolute():
            workspace = ((source.parent if source else Path.cwd()) / workspace).resolve()
        if ui["version"] == 2 or ui["system"] == "Archive":
            from .native import system_name

            native = data.get("input") if ui["version"] == 2 else None
            system = system_name(native) if ui["version"] == 2 else "Archive"
            sections = {name: data[name] for name in ("output", "analysis", "generator") if name in data}
            return cls(ui["name"], system, workspace, sections, source, native)
        sections = default_project(str(ui["system"]), workspace).sections if ui["system"] else new_project().sections
        for name, values in data.items():
            if name == "ui":
                continue
            if not isinstance(values, dict):
                raise ValueError(f"Project section {name} must be a TOML table")
            if name == "propagation" and ("mode" in values or "inelastic_boundary" in values):
                raise ValueError("Replace mode and inelastic_boundary with boundary in the propagation section")
            if name.startswith("monomer_") and any(key.startswith("two_") for key in values):
                raise ValueError("Convert legacy doubled angular momenta to physical values before loading this project")
            sections.setdefault(name, {}).update({key: str(value) for key, value in values.items()})
            if "j_values" in values and "jmax" not in values:
                sections[name]["jmax"] = ""
        if ui["system"] == "A+BC_electric" and "strength" not in data.get("channels", {}):
            sections["channels"]["strength"] = sections["monomer_Y"].pop("electric_strength", "0.0")
        project = cls(str(ui["name"]), str(ui["system"]), workspace, sections, source)
        if project.get("energy", "entrance_key").lstrip().startswith("{"):
            project.set("energy", "entrance_key", "")
        return project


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
    write_toml(path, project.to_dict())
    project.source = path


def load_project(path: Path) -> Project:
    """Open a staged project, a native calculation or an offline archive."""
    path = path.expanduser().resolve()
    if path.is_dir():
        path = path / "parameter/input.toml" if (path / "parameter/input.toml").exists() else path / "input.toml"
    if path.suffix.lower() == ".ptsm":
        if not path.is_file():
            raise ValueError(f"Missing S-matrix archive: {path}")
        return Project(path.stem, "Archive", path.parent, {"output": {"directory": "outputs"}, "analysis": {"archive": str(path)}})
    data = read_toml(path)
    if "ui" in data:
        return Project.from_dict(data, path)
    return import_input(data, path)


def import_input(data: dict[str, Any], source: Path) -> Project:
    """Keep the entire input tree, including arrays of plugin tables."""
    from .native import system_name

    base = source.parent
    example = base.name == "parameter"
    name = base.parent.name if example else source.stem
    output = "../results/pyticc-ui" if example else "outputs"
    return Project(name, system_name(data), base, {"output": {"directory": output}}, native=data)


def read_toml(path: Path) -> dict[str, Any]:
    """Read one complete TOML document."""
    with path.open("rb") as stream:
        return tomllib.load(stream)


def write_toml(path: Path, values: dict[str, Any]) -> None:
    """Replace a TOML snapshot atomically, omitting unset status fields."""
    if path.suffix.lower() != ".toml":
        raise ValueError("Use a .toml filename")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(tomli_w.dumps({key: value for key, value in values.items() if value is not None}), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
