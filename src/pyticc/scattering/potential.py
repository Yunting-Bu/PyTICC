from __future__ import annotations

import io
import os
import tomllib
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, TypeAlias, cast

import jax
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.matrix.interaction.diabatic_atom_diatom import DiabaticVGridBF
from pyticc.propagation.grid import RadialSector, build_radial_sectors
from pyticc.scattering.archive import _ARCHIVE_VERSION, _component_names, _read_npy_member, write_archive

if TYPE_CHECKING:
    from pyticc.system import ScatteringType, ScattSystem

CompressionMode: TypeAlias = Literal["none", "fast", "small"]
StoragePath: TypeAlias = str | os.PathLike[str] | None
NamedGridArrays: TypeAlias = tuple[tuple[str, NDArray[np.float64]], ...]

_DEFAULT_PREPARATION_MEMORY_MB = 512.0
_ARCHIVE_CHUNK_MEMORY_MB = 64.0


@dataclass(frozen=True, slots=True)
class ArchivedArray:
    """Read-only radial chunks stored in one PyTICC potential-grid archive.

    Members:
        path: Path - ``.ptg`` ZIP container containing TOML metadata and chunks
        name: str - internal value-component name
        shape: tuple[int,...] - complete logical array shape, led by radial R
        dtype: np.dtype - exact on-disk and returned numerical dtype
        radial_chunk: int - maximum number of radial planes per compressed member
        byte_shuffle: bool - whether value bytes were reversibly transposed
    """

    path: Path
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype
    radial_chunk: int
    byte_shuffle: bool = False

    @property
    def ndim(self) -> int:
        """Return the logical number of dimensions."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """Return the logical number of elements."""
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def nbytes(self) -> int:
        """Return the uncompressed logical byte count."""
        return self.size * self.dtype.itemsize

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> NDArray[np.generic]:
        """Materialize the complete array only when NumPy explicitly requests it."""
        values = self[:]
        if dtype is not None:
            values = values.astype(dtype, copy=False)
        if copy:
            values = values.copy()
        return values

    def __getitem__(self, selection: object) -> NDArray[np.generic]:
        """Load only archive chunks intersecting a first-axis selection."""
        trailing: tuple[object, ...] = ()
        radial_selection = selection
        if isinstance(selection, tuple):
            if not selection:
                return self[:]
            radial_selection, trailing = selection[0], selection[1:]
        positions, scalar = _radial_positions(radial_selection, self.shape[0])
        result = np.empty((positions.size, *self.shape[1:]), dtype=self.dtype)
        if positions.size:
            chunk_ids = positions // self.radial_chunk
            for chunk_id in np.unique(chunk_ids):
                output = np.flatnonzero(chunk_ids == chunk_id)
                block = self._read_chunk(int(chunk_id))
                result[output] = block[positions[output] - int(chunk_id) * self.radial_chunk]
        selected: NDArray[np.generic] = result[0] if scalar else result
        return selected[(..., *trailing)] if trailing else selected

    def _read_chunk(self, index: int) -> NDArray[np.generic]:
        """Read and validate one compressed radial member."""
        suffix = "bin" if self.byte_shuffle else "npy"
        member = f"values/{self.name}/{index:06d}.{suffix}"
        with zipfile.ZipFile(self.path) as archive:
            try:
                payload = archive.read(member)
            except KeyError as error:
                raise ValueError(f"Potential archive {self.path} is missing {member}") from error
        expected_start = index * self.radial_chunk
        expected = (min(self.radial_chunk, self.shape[0] - expected_start), *self.shape[1:])
        if self.byte_shuffle:
            element_count = int(np.prod(expected, dtype=np.int64))
            shuffled = np.frombuffer(payload, dtype=np.uint8)
            if shuffled.size != element_count * self.dtype.itemsize:
                raise ValueError(f"Potential archive member {member} has an invalid byte count")
            raw = shuffled.reshape(self.dtype.itemsize, element_count).T.copy().reshape(-1)
            values = raw.view(self.dtype).reshape(expected)
        else:
            values = np.load(io.BytesIO(payload), allow_pickle=False)
        if values.shape != expected or values.dtype != self.dtype:
            raise ValueError(f"Potential archive member {member} has shape/dtype {values.shape}/{values.dtype}, expected {expected}/{self.dtype}")
        values.flags.writeable = False
        return values


PotentialArray: TypeAlias = NDArray[np.float64] | NDArray[np.complex128] | ArchivedArray
PotentialValues: TypeAlias = PotentialArray | DiabaticVGridBF
DevicePotentialValues: TypeAlias = jax.Array | DiabaticVGridBF


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PotentialGrid:
    """Raw interaction-potential values on one complete propagation grid.

    Members:
        boundaries: tuple[float,...] - radial interval boundaries in bohr
        half_steps: tuple[float,...] - nominal propagation half-steps in bohr
        sectors: tuple[RadialSector,...] - sectors generated by
            ``build_radial_sectors(boundaries,half_steps)``
        radial_points: NDArray[np.float64] - ordered sector endpoints and
            midpoints, shape ``(2*n_sector+1,)``
        scattering_type: ScatteringType - geometry and potential representation
        coordinates: NamedGridArrays - named internal-coordinate nodes
        weights: NamedGridArrays - named quadrature weights
        values: PotentialValues - in-memory or archive-backed PES components;
            archive-backed values decompress only requested radial chunks
    """

    boundaries: tuple[float, ...]
    half_steps: tuple[float, ...]
    sectors: tuple[RadialSector, ...]
    radial_points: NDArray[np.float64]
    scattering_type: ScatteringType
    coordinates: NamedGridArrays
    weights: NamedGridArrays
    values: PotentialValues

    @property
    def Rmatch(self) -> float:
        """Return the final radial matching point in bohr."""
        return self.sectors[-1].radial_end

    def require_axis(self, name: str, expected: NDArray, *, weight: bool = False) -> None:
        """Validate a requested node or weight vector against the stored rule."""
        actual = self.weight(name) if weight else self.coordinate(name)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0.0, atol=1e-14):
            axis = name.removeprefix("cos_")
            raise ValueError(f"Potential grid does not match requested {axis} quadrature or coordinates")

    def coordinate(self, name: str) -> NDArray[np.float64]:
        """Return one named internal-coordinate array."""
        return self._named_array(self.coordinates, name, "coordinate")

    def weight(self, name: str) -> NDArray[np.float64]:
        """Return one named quadrature-weight array."""
        return self._named_array(self.weights, name, "weight")

    def take(self, radial_points: float | Sequence[float] | NDArray[np.float64]) -> PotentialValues:
        """Return cached raw PES values at the requested radial points.

        Inputs:
            radial_points: float | Sequence[float] | NDArray[np.float64] - one
                radial point or an ordered one-dimensional radial batch in bohr

        Returns:
            values: PotentialValues - cached raw values with scalar or radial-
                batch shape matching ``radial_points``
        """
        selection = self._selection(radial_points)
        if isinstance(self.values, DiabaticVGridBF):
            return DiabaticVGridBF(
                diagonal=tuple(values[selection] for values in self.values.diagonal),
                coupling=self.values.coupling[selection],
            )
        return self.values[selection]

    def take_device(
        self,
        radial_points: float | Sequence[float] | NDArray[np.float64],
        device: JaxDevice,
    ) -> DevicePotentialValues:
        """Transfer only requested raw PES radial planes to one JAX device.

        Inputs:
            radial_points: float | Sequence[float] | NDArray[np.float64] - one
                radial point or ordered one-dimensional radial batch in bohr
            device: JaxDevice - destination contraction device

        Returns:
            values: DevicePotentialValues - device-resident raw PES slice
        """
        values = self.take(radial_points)
        if isinstance(values, DiabaticVGridBF):
            return DiabaticVGridBF(
                diagonal=tuple(jax.device_put(array, device) for array in values.diagonal),
                coupling=jax.device_put(values.coupling, device),
            )
        return jax.device_put(values, device)

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        compression: CompressionMode = "fast",
        radial_chunk: int | None = None,
        overwrite: bool = False,
    ) -> PotentialGrid:
        """Save the grid atomically in one chunked ``.ptg`` file and reopen it.

        Inputs:
            path: path-like - destination archive
            compression: {"none","fast","small"} - ZIP storage, level-1
                deflate, or level-6 deflate
            radial_chunk: int | None - radial planes per independently readable
                member; defaults to a memory-bounded automatic size
            overwrite: bool - replace an existing archive atomically

        Returns:
            grid: PotentialGrid - read-only archive-backed grid
        """
        save_potential_grid(self, path, compression=compression, radial_chunk=radial_chunk, overwrite=overwrite)
        return load_potential_grid(path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> PotentialGrid:
        """Open a read-only chunked potential-grid archive."""
        return load_potential_grid(path)

    def _selection(
        self,
        radial_points: float | Sequence[float] | NDArray[np.float64],
    ) -> int | NDArray[np.int64]:
        """Return complete-grid indices for requested radial points."""
        requested = np.asarray(radial_points, dtype=np.float64)
        if requested.ndim > 1:
            message = f"radial_points must be scalar or one-dimensional, but got shape {requested.shape}"
            logger.error(message)
            raise ValueError(message)

        flattened = requested.reshape(-1)
        positions = np.searchsorted(self.radial_points, flattened)
        inside = positions < self.radial_points.size
        matched = np.zeros(flattened.size, dtype=bool)
        matched[inside] = np.isclose(self.radial_points[positions[inside]], flattened[inside], rtol=0.0, atol=1.0e-12)
        if not np.all(matched):
            missing = flattened[~matched]
            message = f"Potential grid does not contain radial points {missing.tolist()}"
            logger.error(message)
            raise ValueError(message)
        return int(positions[0]) if requested.ndim == 0 else positions.astype(np.int64)

    def _size_mib(self) -> float:
        """Return the complete raw PES size in MiB."""
        if isinstance(self.values, DiabaticVGridBF):
            size = sum(array.nbytes for array in self.values.diagonal) + self.values.coupling.nbytes
        else:
            size = self.values.nbytes
        return size / 1024**2

    @staticmethod
    def _named_array(arrays: NamedGridArrays, name: str, label: str) -> NDArray[np.float64]:
        """Return one array from a compact named-array tuple."""
        for array_name, values in arrays:
            if array_name == name:
                return values
        message = f"Potential grid has no {label} named {name!r}"
        logger.error(message)
        raise KeyError(message)


# ----------------------------------------------------------------------------------------
def _radial_positions(selection: object, size: int) -> tuple[NDArray[np.int64], bool]:
    """Normalize NumPy-like first-axis indexing without materializing values."""
    if isinstance(selection, slice):
        start, stop, step = selection.indices(size)
        return np.arange(start, stop, step, dtype=np.int64), False
    indices = np.asarray(selection)
    scalar = indices.ndim == 0
    if indices.dtype == np.bool_:
        if indices.ndim != 1 or indices.size != size:
            raise IndexError("Boolean radial selection must match the archive radial size")
        return np.flatnonzero(indices).astype(np.int64), False
    if indices.ndim > 1:
        raise IndexError("Archived potential values support scalar or one-dimensional radial indexing")
    positions = indices.astype(np.int64, copy=False).reshape(-1)
    positions = np.where(positions < 0, positions + size, positions)
    if np.any((positions < 0) | (positions >= size)):
        raise IndexError("Archived potential radial index is out of range")
    return positions, scalar


def _value_components(values: PotentialValues) -> tuple[str, tuple[PotentialArray, ...]]:
    """Return stable component names for scalar/electronic or diabatic values."""
    if isinstance(values, DiabaticVGridBF):
        arrays: tuple[PotentialArray, ...] = (*values.diagonal, values.coupling)
        return "diabatic", tuple(cast(PotentialArray, array) for array in arrays)
    return "array", (values,)


def save_potential_grid(
    grid: PotentialGrid,
    path: str | os.PathLike[str],
    *,
    compression: CompressionMode = "fast",
    radial_chunk: int | None = None,
    overwrite: bool = False,
) -> None:
    """Atomically save any field-free PyTICC raw PES grid in one archive.

    Values are partitioned only along the propagation coordinate R. Each block
    is an independent NumPy payload inside a single ZIP container, so loading a
    propagation window costs O(window size) memory and I/O rather than O(full
    grid size). All stored values retain their original dtype exactly.

    Inputs:
        grid: PotentialGrid - complete in-memory or archive-backed grid
        path: path-like - destination ``.ptg`` file
        compression: {"none","fast","small"} - storage/read-speed tradeoff
        radial_chunk: int | None - radial planes per member
        overwrite: bool - atomically replace an existing file
    """
    destination = Path(path).expanduser().resolve()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Potential archive already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    kind, components = _value_components(grid.values)
    if any(array.shape[0] != grid.radial_points.size for array in components):
        raise ValueError("Every potential value component must use radial_points as its leading axis")
    bytes_per_radial = sum(max(1, array.nbytes // max(1, array.shape[0])) for array in components)
    automatic_chunk = max(1, int((_ARCHIVE_CHUNK_MEMORY_MB * 1024**2) // max(1, 2 * bytes_per_radial)))
    chunk_size = min(grid.radial_points.size, automatic_chunk) if radial_chunk is None else int(radial_chunk)
    if chunk_size < 1:
        raise ValueError("radial_chunk must be a positive integer")

    def get_chunk(start: int) -> tuple[PotentialArray, ...]:
        return tuple(array[start : start + chunk_size] for array in components)

    write_archive(grid, destination, compression, chunk_size, kind, components, get_chunk)
    logger.info(
        f"Potential grid saved: path={destination}, compression={compression}, "
        f"logical={grid._size_mib():.1f} MiB, stored={destination.stat().st_size / 1024**2:.1f} MiB"
    )


def load_potential_grid(path: str | os.PathLike[str]) -> PotentialGrid:
    """Open a chunked ``.ptg`` grid without loading its PES values into RAM.

    Inputs:
        path: path-like - PyTICC potential-grid archive

    Returns:
        grid: PotentialGrid - coordinates in memory and archive-backed values
    """
    from pyticc.system import ScatteringType

    source = Path(path).expanduser().resolve()
    try:
        with zipfile.ZipFile(source) as archive:
            metadata = tomllib.loads(archive.read("metadata.toml").decode("utf-8"))
            if metadata.get("version") != _ARCHIVE_VERSION:
                raise ValueError(f"Unsupported potential archive version in {source}")
            radial_points = _read_npy_member(archive, str(metadata["radial_points"]))
            coordinates = tuple((str(item["name"]), _read_npy_member(archive, str(item["member"]))) for item in metadata.get("coordinate", ()))
            weights = tuple((str(item["name"]), _read_npy_member(archive, str(item["member"]))) for item in metadata.get("weight", ()))
    except (KeyError, tomllib.TOMLDecodeError, zipfile.BadZipFile) as error:
        raise ValueError(f"Invalid PyTICC potential archive: {source}") from error
    boundaries = tuple(float(value) for value in metadata["boundaries"])
    half_steps = tuple(float(value) for value in metadata["half_steps"])
    radial_chunk = int(metadata["radial_chunk"])
    byte_shuffle = bool(metadata.get("byte_shuffle", False))
    component_metadata = metadata.get("value", ())
    components = tuple(
        ArchivedArray(
            source,
            str(item["name"]),
            tuple(int(size) for size in item["shape"]),
            np.dtype(str(item["dtype"])),
            radial_chunk,
            byte_shuffle,
        )
        for item in component_metadata
    )
    if not components or radial_points.ndim != 1 or any(component.shape[0] != radial_points.size for component in components):
        raise ValueError(f"Potential archive {source} has inconsistent radial dimensions")
    kind = str(metadata["value_kind"])
    values: PotentialValues
    if kind == "array":
        if len(components) != 1:
            raise ValueError(f"Potential archive {source} has an invalid scalar component count")
        values = components[0]
    elif kind == "diabatic":
        values = DiabaticVGridBF(diagonal=components[:-1], coupling=components[-1])
    else:
        raise ValueError(f"Potential archive {source} uses unknown representation {kind!r}")
    scattering_type = ScatteringType(str(metadata["scattering_type"]))
    grid = PotentialGrid(
        boundaries=boundaries,
        half_steps=half_steps,
        sectors=build_radial_sectors(boundaries, half_steps),
        radial_points=radial_points,
        scattering_type=scattering_type,
        coordinates=coordinates,
        weights=weights,
        values=values,
    )
    logger.info(f"Potential grid opened: path={source}, logical={grid._size_mib():.1f} MiB, resident_values=0 MiB")
    return grid


# ----------------------------------------------------------------------------------------
def _allocate_values(kind: str, arrays: Sequence[PotentialArray], radial_size: int) -> PotentialValues:
    """Allocate complete host values from one radial probe."""
    allocated = tuple(np.empty((radial_size, *array.shape[1:]), dtype=array.dtype) for array in arrays)
    if kind == "array":
        return allocated[0]
    return DiabaticVGridBF(diagonal=allocated[:-1], coupling=allocated[-1])


def _assign_values(target: PotentialValues, start: int, values: PotentialValues) -> None:
    """Assign one radial batch into scalar/electronic or diabatic storage."""
    _, targets = _value_components(target)
    _, sources = _value_components(values)
    if len(targets) != len(sources):
        raise ValueError("Potential evaluator changed its component count between radial batches")
    stop = start + sources[0].shape[0]
    for destination, source in zip(targets, sources, strict=True):
        if destination.shape[1:] != source.shape[1:] or destination.dtype != source.dtype:
            raise ValueError("Potential evaluator changed shape or dtype between radial batches")
        destination[start:stop] = source


def _join_values(first: PotentialValues, rest: PotentialValues) -> PotentialValues:
    """Join a one-point probe to the remainder of its first radial chunk."""
    kind, head = _value_components(first)
    rest_kind, tail = _value_components(rest)
    if rest_kind != kind or len(head) != len(tail):
        raise ValueError("Potential evaluator changed representation between radial batches")
    joined = tuple(np.concatenate((left, right), axis=0) for left, right in zip(head, tail, strict=True))
    if kind == "array":
        return joined[0]
    return DiabaticVGridBF(diagonal=joined[:-1], coupling=joined[-1])


def _archive_descriptors(
    destination: Path,
    kind: str,
    probe: Sequence[PotentialArray],
    radial_size: int,
    radial_chunk: int,
    byte_shuffle: bool,
) -> PotentialValues:
    """Build lazy component descriptors before publishing an archive."""
    names = _component_names(kind, len(probe))
    arrays = tuple(
        ArchivedArray(destination, name, (radial_size, *sample.shape[1:]), np.dtype(sample.dtype), radial_chunk, byte_shuffle)
        for name, sample in zip(names, probe, strict=True)
    )
    if kind == "array":
        return arrays[0]
    return DiabaticVGridBF(diagonal=arrays[:-1], coupling=arrays[-1])


def build_potential_grid(
    boundaries: tuple[float, ...],
    half_steps: tuple[float, ...],
    sectors: tuple[RadialSector, ...],
    radial_points: NDArray[np.float64],
    scattering_type: ScatteringType,
    coordinates: NamedGridArrays,
    weights: NamedGridArrays,
    evaluator: Callable[[NDArray[np.float64]], PotentialValues],
    *,
    storage: StoragePath = None,
    memory_mb: float = _DEFAULT_PREPARATION_MEMORY_MB,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
) -> PotentialGrid:
    """Evaluate a raw PES in bounded radial batches and optionally archive it.

    The evaluator is called with contiguous one-dimensional R batches. At most
    one evaluated batch, one output batch and the caller's PES workspace need
    coexist. When ``storage`` is supplied, complete PES values never reside in
    host RAM and the returned grid reads directly from the resulting archive.

    Inputs:
        boundaries, half_steps: tuple[float,...] - propagation grid definition
        sectors: tuple[RadialSector,...] - radial propagation sectors
        radial_points: NDArray[np.float64] - unique endpoints and midpoints
        scattering_type: ScatteringType - geometry/representation identifier
        coordinates, weights: NamedGridArrays - internal quadrature definition
        evaluator: callable - maps R batch to raw values led by that batch axis
        storage: path-like | None - optional output ``.ptg`` archive
        memory_mb: float - upper target for two raw radial batches
        compression: {"none","fast","small"} - archive compression mode
        overwrite: bool - replace an existing archive atomically

    Returns:
        grid: PotentialGrid - in-memory values or archive-backed values
    """
    if not np.isfinite(memory_mb) or memory_mb <= 0.0:
        raise ValueError("memory_mb must be positive and finite")
    if radial_points.ndim != 1 or radial_points.size == 0:
        raise ValueError("radial_points must be a non-empty one-dimensional array")
    destination = None if storage is None else Path(storage).expanduser().resolve()
    if destination is not None and destination.exists() and not overwrite:
        raise FileExistsError(f"Potential archive already exists: {destination}")

    probe_values = evaluator(radial_points[:1])
    kind, probe = _value_components(probe_values)
    if any(array.ndim < 1 or array.shape[0] != 1 for array in probe):
        raise ValueError("Potential evaluator must return arrays led by the requested radial axis")
    bytes_per_radial = sum(array.nbytes for array in probe)
    batch_memory_mb = memory_mb if destination is None else min(memory_mb, _ARCHIVE_CHUNK_MEMORY_MB)
    chunk_size = max(1, min(radial_points.size, int(batch_memory_mb * 1024**2 // max(1, 2 * bytes_per_radial))))
    first_values = probe_values if chunk_size == 1 else _join_values(probe_values, evaluator(radial_points[1:chunk_size]))

    byte_shuffle = destination is not None and compression != "none"
    prototype_values = _archive_descriptors(destination or Path("."), kind, probe, radial_points.size, chunk_size, byte_shuffle)
    prototype = PotentialGrid(boundaries, half_steps, sectors, radial_points, scattering_type, coordinates, weights, prototype_values)
    if destination is None:
        complete = _allocate_values(kind, probe, radial_points.size)
        _assign_values(complete, 0, first_values)
        for start in range(chunk_size, radial_points.size, chunk_size):
            _assign_values(complete, start, evaluator(radial_points[start : start + chunk_size]))
        logger.info(f"Potential grid resident on host: size={prototype._size_mib():.1f} MiB, radial_chunk={chunk_size}")
        return PotentialGrid(boundaries, half_steps, sectors, radial_points, scattering_type, coordinates, weights, complete)

    destination.parent.mkdir(parents=True, exist_ok=True)

    def get_chunk(start: int) -> tuple[PotentialArray, ...]:
        batch = first_values if start == 0 else evaluator(radial_points[start : start + chunk_size])
        batch_kind, arrays = _value_components(batch)
        if batch_kind != kind or len(arrays) != len(probe):
            raise ValueError("Potential evaluator changed representation between radial batches")
        return arrays

    _, components = _value_components(prototype_values)
    write_archive(prototype, destination, compression, chunk_size, kind, components, get_chunk)
    logger.info(
        f"Potential grid streamed to disk: path={destination}, radial_chunk={chunk_size}, "
        f"logical={prototype._size_mib():.1f} MiB, stored={destination.stat().st_size / 1024**2:.1f} MiB"
    )
    return load_potential_grid(destination)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _require_type(potential_grid: PotentialGrid, scattering_type: ScatteringType) -> None:
    """Require one geometry-specific potential-grid representation."""
    if potential_grid.scattering_type is not scattering_type:
        message = f"Expected a {scattering_type.value} potential grid, but got {potential_grid.scattering_type.value}"
        logger.error(message)
        raise TypeError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def prepare_potential(
    system: ScattSystem,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    *,
    processes: int = 1,
    storage: StoragePath = None,
    memory_mb: float = _DEFAULT_PREPARATION_MEMORY_MB,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
    reuse: bool = True,
    **quadrature: int | bool | None,
) -> PotentialGrid:
    """Prepare the geometry-specific raw PES grid for one scattering system.

    Inputs:
        system: ScattSystem - prepared fixed-arrangement scattering system
        boundaries: Sequence[float] - radial interval boundaries in bohr
        half_steps: Sequence[float] - propagation half-step in each interval
        processes: int - worker processes used for the radial PES batch
        storage: path-like | None - optional chunked ``.ptg`` destination
        memory_mb: float - raw-PES preparation batch-memory target
        compression: {"none","fast","small"} - archive compression mode
        overwrite: bool - replace an existing storage archive atomically
        reuse: bool - open a matching existing archive without PES evaluation
        quadrature: int | bool | None - geometry-specific quadrature options

    Returns:
        potential_grid: PotentialGrid - raw PES values on all propagation points
    """
    from pyticc.scattering.model import get_scattering_model
    from pyticc.system import ScatteringType, ScattSystem

    if not isinstance(system, ScattSystem):
        message = "prepare_potential requires a ScattSystem"
        logger.error(message)
        raise TypeError(message)

    if system.scattering_type is None:
        message = "prepare_potential requires a system built by build_ScattSystem"
        logger.error(message)
        raise TypeError(message)
    if storage is not None and Path(storage).expanduser().exists() and reuse and not overwrite:
        cached = load_potential_grid(storage)
        expected_boundaries = tuple(float(value) for value in boundaries)
        expected_steps = tuple(float(value) for value in half_steps)
        if cached.scattering_type is not system.scattering_type or cached.boundaries != expected_boundaries or cached.half_steps != expected_steps:
            raise ValueError("Existing potential archive does not match the requested scattering type or radial grid")
        if system.scattering_type in (ScatteringType.ATOM_DIATOM_ELECTRIC, ScatteringType.DIATOM_DIATOM_ELECTRIC):
            from pyticc.scattering.energy_transfer.electric_bf import validate_cached_grid

            validate_cached_grid(system, cached, **quadrature)
        elif system.scattering_type in (ScatteringType.ATOM_DIATOM_MAGNETIC, ScatteringType.DIATOM_DIATOM_MAGNETIC):
            from pyticc.scattering.energy_transfer.magnetic_bf import validate_cached_grid

            validate_cached_grid(system, cached, **quadrature)
        logger.info(f"Potential preparation reused archive: {Path(storage).expanduser().resolve()}")
        return cached
    n_radial_points = 2 * len(build_radial_sectors(boundaries, half_steps)) + 1
    started = perf_counter()
    logger.info(f"Potential preparation started: type={system.scattering_type.value}, radial_points={n_radial_points}, processes={processes}")
    model = get_scattering_model(system.scattering_type)
    potential_grid = model.prepare_potential(
        system,
        boundaries,
        half_steps,
        processes=processes,
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
        **quadrature,
    )
    logger.info(
        f"Potential preparation complete: type={system.scattering_type.value}, radial_points={n_radial_points}, wall={perf_counter() - started:.3f} s"
    )
    return potential_grid


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _potential_radial_grid(
    boundaries: Sequence[float],
    half_steps: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[RadialSector, ...], NDArray[np.float64]]:
    """Build sectors and their ordered unique endpoint/midpoint support."""
    boundary_values = tuple(float(value) for value in boundaries)
    half_step_values = tuple(float(value) for value in half_steps)
    sectors = build_radial_sectors(boundary_values, half_step_values)
    radial_points = np.empty(2 * len(sectors) + 1, dtype=np.float64)
    radial_points[0] = sectors[0].radial_start
    for index, sector in enumerate(sectors):
        radial_points[2 * index + 1] = sector.radial_mid
        radial_points[2 * index + 2] = sector.radial_end
    return boundary_values, half_step_values, sectors, radial_points


# ----------------------------------------------------------------------------------------
