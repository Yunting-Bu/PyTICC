"""Versioned, immutable NumPy potential-grid caches."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .config import Project, literal, write_json


def basis_key(project: Project) -> str:
    """Identify the configured channel basis independently of energies and propagation."""
    values = {name: section for name, section in project.sections.items() if name in ("pes", "channels", "monomer_X", "monomer_Y")}
    return hashlib.sha256(json.dumps({"system": project.system, **values}, sort_keys=True).encode()).hexdigest()


def fingerprint(project: Project, monomers: dict[str, Any] | None = None) -> str:
    """Hash all grid inputs, selected PES files, constants and current core sources."""
    import pyticc

    digest = hashlib.sha256()
    values = {name: section for name, section in project.sections.items() if name not in ("energy", "propagation", "output")}
    values["grid"] = {key: project.get("grid", key) for key in ("boundaries", "half_steps")}
    digest.update(json.dumps({"version": 1, "system": project.system, **values}, sort_keys=True).encode())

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
        for key in ("constants", "hfs_constants", "response"):
            if key in section and not section[key].lstrip().startswith("{") and project.path(section[key]).is_file():
                paths.add(project.path(section[key]))
        potential = section.get("potential", "")
        if ":" in potential:
            path = project.path(potential.rpartition(":")[0])
            if path.is_file():
                paths.add(path)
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


def save_grid(grid: Any, directory: Path, key: str) -> Path:
    """Save every array to a new immutable cache generation without pickle."""
    from pyticc.matrix.interaction.diabatic_atom_diatom import DiabaticVGridBF

    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / key
    if (destination / "manifest.json").is_file():
        return destination
    staging = directory / f".{key}.{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    metadata: dict[str, Any] = {
        "version": 1,
        "fingerprint": key,
        "system": grid.scattering_type.value,
        "boundaries": list(grid.boundaries),
        "half_steps": list(grid.half_steps),
        "coordinates": [],
        "weights": [],
        "arrays": {},
    }

    def save(name: str, values: Any) -> str:
        array = np.asarray(values)
        if array.dtype.kind == "O":
            raise ValueError("Object arrays are not supported in potential caches")
        np.save(staging / f"{name}.npy", array, allow_pickle=False)
        metadata["arrays"][name] = {"shape": list(array.shape), "dtype": array.dtype.str}
        return name

    try:
        save("radial_points", grid.radial_points)
        for category in ("coordinates", "weights"):
            for index, (name, values) in enumerate(getattr(grid, category)):
                metadata[category].append([name, save(f"{category}_{index}", values)])
        if isinstance(grid.values, DiabaticVGridBF):
            metadata["representation"] = "diabatic"
            metadata["diagonal"] = [save(f"diagonal_{index}", values) for index, values in enumerate(grid.values.diagonal)]
            metadata["coupling"] = save("coupling", grid.values.coupling)
        else:
            metadata["representation"] = "array"
            save("values", grid.values)
        write_json(staging / "manifest.json", metadata)
        try:
            staging.replace(destination)
        except OSError:
            if not (destination / "manifest.json").is_file():
                raise
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_grid(directory: Path, key: str) -> Any:
    """Read and validate a scalar, complex or diabatic raw potential grid."""
    from pyticc.matrix.interaction.diabatic_atom_diatom import DiabaticVGridBF
    from pyticc.propagation.grid import build_radial_sectors
    from pyticc.scattering import PotentialGrid
    from pyticc.system import ScatteringType

    if not (directory / "manifest.json").is_file():
        directory = directory / key
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise ValueError("No compatible potential grid found; generate it or select a matching cache directory")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata.get("version") != 1 or metadata.get("fingerprint") != key:
        raise ValueError("Potential-grid cache is incompatible with the current PES, monomers, channels or quadrature")

    def load(name: str) -> np.ndarray:
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("Invalid array name in potential-grid manifest")
        array = np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        expected = metadata["arrays"][name]
        if list(array.shape) != expected["shape"] or array.dtype.str != expected["dtype"]:
            raise ValueError(f"Potential-grid array {name} has an incompatible shape or dtype")
        return array

    boundaries, steps = tuple(metadata["boundaries"]), tuple(metadata["half_steps"])
    sectors = build_radial_sectors(boundaries, steps)
    radial = load("radial_points")
    expected_points = np.asarray([sectors[0].radial_start, *[point for sector in sectors for point in (sector.radial_mid, sector.radial_end)]])
    if not np.array_equal(radial, expected_points):
        raise ValueError("Cached radial points do not match the saved sectors")
    values = (
        DiabaticVGridBF(tuple(load(name) for name in metadata["diagonal"]), load(metadata["coupling"]))
        if metadata["representation"] == "diabatic"
        else load("values")
    )
    return PotentialGrid(
        boundaries,
        steps,
        sectors,
        radial,
        ScatteringType(metadata["system"]),
        tuple((name, load(array)) for name, array in metadata["coordinates"]),
        tuple((name, load(array)) for name, array in metadata["weights"]),
        values,
    )
