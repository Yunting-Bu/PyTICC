"""Atomic .ptg writes and metadata encoding for streamed and resident grids."""

from __future__ import annotations

import io
import os
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from pyticc.scattering.potential import CompressionMode, PotentialArray, PotentialGrid


def _component_names(kind: str, count: int) -> tuple[str, ...]:
    """Return archive component names from representation metadata."""
    if kind == "array" and count == 1:
        return ("values",)
    if kind == "diabatic" and count >= 2:
        return tuple(f"diagonal_{index}" for index in range(count - 1)) + ("coupling",)
    raise ValueError(f"Unsupported potential archive representation {kind!r} with {count} components")


_ARCHIVE_VERSION = 1


def _zip_settings(compression: CompressionMode) -> tuple[int, int | None]:
    """Map public compression modes to deterministic ZIP settings."""
    if compression == "none":
        return zipfile.ZIP_STORED, None
    if compression == "fast":
        return zipfile.ZIP_DEFLATED, 1
    if compression == "small":
        return zipfile.ZIP_DEFLATED, 6
    raise ValueError(f"compression must be 'none', 'fast', or 'small', but got {compression!r}")


def _write_npy(archive: zipfile.ZipFile, member: str, values: object) -> None:
    """Write one numeric array member without pickle metadata."""
    payload = io.BytesIO()
    np.save(payload, np.asarray(values), allow_pickle=False)
    archive.writestr(member, payload.getbuffer())


def _write_value(archive: zipfile.ZipFile, name: str, chunk_index: int, values: object, *, byte_shuffle: bool) -> None:
    """Write one exact value chunk with optional reversible byte shuffling."""
    array = np.ascontiguousarray(values)
    if not byte_shuffle:
        _write_npy(archive, f"values/{name}/{chunk_index:06d}.npy", array)
        return
    shuffled = array.view(np.uint8).reshape(-1, array.dtype.itemsize).T.copy()
    archive.writestr(f"values/{name}/{chunk_index:06d}.bin", shuffled.tobytes())


def _toml_array(values: Sequence[float | int]) -> str:
    """Format one finite numeric TOML array."""
    return "[" + ", ".join(repr(value) for value in values) + "]"


def _metadata_toml(
    grid: PotentialGrid,
    kind: str,
    components: Sequence[PotentialArray],
    radial_chunk: int,
    byte_shuffle: bool,
) -> str:
    """Build archive metadata using TOML only."""
    lines = [
        f"version = {_ARCHIVE_VERSION}",
        f'scattering_type = "{grid.scattering_type.value}"',
        f'value_kind = "{kind}"',
        f"radial_chunk = {radial_chunk}",
        f"byte_shuffle = {str(byte_shuffle).lower()}",
        f"boundaries = {_toml_array(grid.boundaries)}",
        f"half_steps = {_toml_array(grid.half_steps)}",
        'radial_points = "grid/radial_points.npy"',
    ]
    for index, (name, _) in enumerate(grid.coordinates):
        lines.extend(("", "[[coordinate]]", f'name = "{name}"', f'member = "grid/coordinate_{index:03d}.npy"'))
    for index, (name, _) in enumerate(grid.weights):
        lines.extend(("", "[[weight]]", f'name = "{name}"', f'member = "grid/weight_{index:03d}.npy"'))
    names = _component_names(kind, len(components))
    for name, values in zip(names, components, strict=True):
        lines.extend(
            (
                "",
                "[[value]]",
                f'name = "{name}"',
                f'dtype = "{np.dtype(values.dtype).str}"',
                f"shape = {_toml_array(values.shape)}",
            )
        )
    return "\n".join(lines) + "\n"


def _read_npy_member(archive: zipfile.ZipFile, member: str) -> NDArray[np.float64]:
    """Read one small coordinate or weight array from an archive."""
    try:
        values = np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
    except KeyError as error:
        raise ValueError(f"Potential archive is missing {member}") from error
    if values.dtype.kind not in "fiu":
        raise ValueError(f"Potential archive member {member} must be numeric")
    values.flags.writeable = False
    return np.asarray(values)


def write_archive(
    grid: PotentialGrid,
    destination: Path,
    compression: CompressionMode,
    chunk_size: int,
    kind: str,
    components: Sequence[PotentialArray],
    get_chunk: Callable[[int], Sequence[PotentialArray]],
) -> None:
    """Publish a complete archive only after all radial chunks have been validated."""

    zip_compression, compresslevel = _zip_settings(compression)
    byte_shuffle = compression != "none"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".writing", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        options = {"compression": zip_compression, "allowZip64": True}
        if compresslevel is not None:
            options["compresslevel"] = compresslevel
        with zipfile.ZipFile(temporary, mode="w", **options) as archive:
            _write_npy(archive, "grid/radial_points.npy", grid.radial_points)
            for index, (_, values) in enumerate(grid.coordinates):
                _write_npy(archive, f"grid/coordinate_{index:03d}.npy", values)
            for index, (_, values) in enumerate(grid.weights):
                _write_npy(archive, f"grid/weight_{index:03d}.npy", values)
            names = _component_names(kind, len(components))
            for chunk_index, start in enumerate(range(0, grid.radial_points.size, chunk_size)):
                parts = get_chunk(start)
                for name, sample, values in zip(names, components, parts, strict=True):
                    if values.shape != (min(chunk_size, grid.radial_points.size - start), *sample.shape[1:]) or values.dtype != sample.dtype:
                        raise ValueError("Potential evaluator changed shape or dtype between radial batches")
                    _write_value(archive, name, chunk_index, values, byte_shuffle=byte_shuffle)
                del parts, values
            archive.writestr("metadata.toml", _metadata_toml(grid, kind, components, chunk_size, byte_shuffle))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
