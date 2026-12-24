"""Content fingerprints for core potential-grid archives and entrance states."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w

from .config import Project, literal


def basis_key(project: Project) -> str:
    """Identify the configured channel basis independently of energies and propagation."""
    values = {name: section for name, section in project.sections.items() if name in ("pes", "channels", "monomer_X", "monomer_Y")}
    return hashlib.sha256(tomli_w.dumps({"system": project.system, **values}).encode()).hexdigest()


def fingerprint(project: Project, monomers: dict[str, Any] | None = None) -> str:
    """Hash all grid inputs, selected PES files, constants and current core sources."""
    import pyticc

    digest = hashlib.sha256()
    values = {name: section for name, section in project.sections.items() if name not in ("energy", "propagation", "output", "analysis")}
    values["grid"] = {key: project.get("grid", key) for key in ("boundaries", "half_steps")}
    digest.update(tomli_w.dumps({"version": 1, "system": project.system, **values}).encode())

    def hash_basis(value: Any) -> None:
        if isinstance(value, np.ndarray):
            digest.update(str((value.shape, value.dtype.str)).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif dataclasses.is_dataclass(value):
            digest.update(type(value).__name__.encode())
            for item in dataclasses.fields(value):
                if not item.name.startswith("_"):
                    digest.update(item.name.encode())
                    hash_basis(getattr(value, item.name))
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(str(key).encode())
                hash_basis(value[key])
        elif isinstance(value, list | tuple):
            for item in value:
                hash_basis(item)
        elif value is None or isinstance(value, str | int | float | bool):
            digest.update(repr(value).encode())

    if monomers:
        hash_basis(monomers)
    paths: set[Path] = set()
    excluded = [project.path(project.get("grid", "directory")), project.path(project.get("output", "directory"))]
    if project.get("pes", "loader") == "python":
        module = project.get("pes", "factory").rpartition(":")[0]
        path = project.path(module)
        if path.is_file():
            paths.add(path)
        elif module:
            spec = importlib.util.find_spec(module)
            if spec and spec.origin:
                paths.add(Path(spec.origin))
    else:
        directory = project.path(project.get("pes", "directory"))
        for filename in (*literal(project.get("pes", "sources").strip() or "[]"), project.get("pes", "wrapper"), project.get("pes", "manifest")):
            path = directory / filename
            if path.is_file():
                paths.add(path.resolve())
        runtime = (directory / (project.get("pes", "workdir").strip() or ".")).resolve()
        for root in {directory, runtime}:
            for path in root.rglob("*"):
                if path.is_file() and not any(part in (".git", ".venv", "__pycache__") for part in path.parts):
                    if not any(path.is_relative_to(parent) for parent in excluded) and path.suffix not in (".so", ".o", ".mod", ".pyc"):
                        paths.add(path.resolve())
    for side in ("X", "Y"):
        section = project.sections.get(f"monomer_{side}", {})
        for key in ("constants", "hfs_constants", "response", "zeeman"):
            if key in section and not section[key].lstrip().startswith("{") and project.path(section[key]).is_file():
                paths.add(project.path(section[key]))
        potential = section.get("potential", "")
        if ":" in potential:
            path = project.path(potential.rpartition(":")[0])
            if path.is_file():
                paths.add(path)
    if project.system.endswith(("_electric", "_magnetic", "_fine_structure", "_both_fs", "_hyperfine")):
        from .monomers import plugin_entries

        controls = [
            project.get("channels", "interaction_plugins"),
            project.get("monomer_X", "field_plugins"),
            project.get("monomer_X", "spin_plugins"),
        ]
        if not literal(project.get("monomer_Y", "reuse_X").strip() or "False"):
            controls.extend([project.get("monomer_Y", "field_plugins"), project.get("monomer_Y", "spin_plugins")])
        for control in controls:
            for entry in plugin_entries(control):
                if not entry.get("enabled", True):
                    continue
                directory = project.path(entry["path"])
                paths.update((directory / "plugin.toml", directory / "kernel.py"))
                if "parameters_csv" in entry:
                    paths.add(project.path(entry["parameters_csv"]))
                for value in entry.get("parameters", {}).values():
                    if isinstance(value, str) and ":" in value:
                        paths.add(project.path(value.rsplit(":", 1)[0]))
    for name in literal(project.get("pes", "data_files").strip() or "[]"):
        path = project.path(str(name))
        if not path.is_file():
            raise ValueError(f"Declared PES data file does not exist: {path}")
        paths.add(path)
    paths.update(Path(pyticc.__file__).parent.rglob("*.py"))
    for path in sorted(paths):
        digest.update(str(path.resolve()).encode())
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()
