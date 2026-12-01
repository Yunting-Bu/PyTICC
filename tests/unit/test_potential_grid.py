from pathlib import Path

import jax
import numpy as np

from pyticc.input.common import potential_storage_settings
from pyticc.matrix.interaction.diabatic_atom_diatom import DiabaticVGridBF
from pyticc.propagation.grid import build_radial_sectors
from pyticc.scattering.potential import ArchivedArray, PotentialGrid, build_potential_grid, load_potential_grid
from pyticc.system import ScatteringType


def _grid(values: np.ndarray | DiabaticVGridBF) -> PotentialGrid:
    radial = np.array([3.0, 3.1, 3.2, 3.3, 3.4])
    return PotentialGrid(
        boundaries=(3.0, 3.4),
        half_steps=(0.1,),
        sectors=build_radial_sectors((3.0, 3.4), (0.1,)),
        radial_points=radial,
        scattering_type=ScatteringType.ATOM_DIATOM,
        coordinates=(("x", np.linspace(-1.0, 1.0, 2)),),
        weights=(("x", np.ones(2)),),
        values=values,
    )


def test_potential_grid_transfers_only_requested_values_to_device() -> None:
    device = jax.devices("cpu")[0]
    values = np.arange(10.0).reshape(5, 2)
    potential_grid = _grid(values)

    first = potential_grid.take_device(np.array([3.0, 3.2]), device)
    second = potential_grid.take_device(np.array([3.3, 3.4]), device)

    assert isinstance(first, jax.Array)
    assert isinstance(second, jax.Array)
    assert first.devices() == {device}
    assert not hasattr(potential_grid, "_device_cache")
    np.testing.assert_array_equal(first, values[[0, 2]])
    np.testing.assert_array_equal(second, values[[3, 4]])


def test_single_file_archive_is_exact_and_loads_radial_chunks(tmp_path: Path) -> None:
    radial = np.linspace(0.0, 1.0, 5)[:, None, None]
    values = np.sin(radial) * np.linspace(1.0, 2.0, 600)[None, :, None] * np.linspace(0.5, 1.5, 20)[None, None, :]
    source = _grid(values)
    path = tmp_path / "potential.ptg"

    archived = source.save(path, compression="fast", radial_chunk=2)

    assert path.is_file()
    assert list(tmp_path.iterdir()) == [path]
    assert isinstance(archived.values, ArchivedArray)
    assert archived.values.radial_chunk == 2
    assert path.stat().st_size < values.nbytes
    np.testing.assert_array_equal(archived.take([3.4, 3.0, 3.2]), values[[4, 0, 2]])
    np.testing.assert_array_equal(load_potential_grid(path).take(3.1), values[1])


def test_streamed_preparation_never_builds_complete_values(tmp_path: Path) -> None:
    radial = np.linspace(3.0, 3.8, 9)
    calls: list[int] = []

    def evaluate(points: np.ndarray) -> np.ndarray:
        calls.append(points.size)
        return points[:, None, None] + np.arange(2000.0)[None, :, None] + np.arange(8.0)[None, None, :]

    path = tmp_path / "streamed.ptg"
    grid = build_potential_grid(
        (3.0, 3.8),
        (0.05,),
        build_radial_sectors((3.0, 3.8), (0.05,)),
        radial,
        ScatteringType.ATOM_DIATOM,
        (),
        (),
        evaluate,
        storage=path,
        memory_mb=0.3,
    )

    assert isinstance(grid.values, ArchivedArray)
    assert max(calls) < radial.size
    expected = evaluate(radial[[1, 7]])
    np.testing.assert_array_equal(grid.take(radial[[1, 7]]), expected)


def test_diabatic_archive_preserves_unequal_component_shapes(tmp_path: Path) -> None:
    diagonal = (np.arange(30.0).reshape(5, 3, 2), np.arange(40.0).reshape(5, 4, 2))
    coupling = np.arange(180.0).reshape(5, 3, 2, 3, 2)
    source = _grid(DiabaticVGridBF(diagonal=diagonal, coupling=coupling))

    archived = source.save(tmp_path / "diabatic.ptg", compression="small", radial_chunk=2)
    selected = archived.take(np.array([3.1, 3.4]))

    assert isinstance(selected, DiabaticVGridBF)
    for actual, expected in zip(selected.diagonal, diagonal, strict=True):
        np.testing.assert_array_equal(actual, expected[[1, 4]])
    np.testing.assert_array_equal(selected.coupling, coupling[[1, 4]])


def test_toml_storage_settings_use_input_directory(tmp_path: Path) -> None:
    settings = potential_storage_settings(
        {
            "potential_grid": {
                "file": "cache/potential.ptg",
                "memory_limit_mb": 128.0,
                "compression": "small",
                "reuse": False,
                "overwrite": True,
            }
        },
        tmp_path,
    )

    assert settings == {
        "storage": (tmp_path / "cache/potential.ptg").resolve(),
        "memory_mb": 128.0,
        "compression": "small",
        "reuse": False,
        "overwrite": True,
    }
