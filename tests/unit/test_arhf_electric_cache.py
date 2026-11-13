import importlib.util
from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc
from pyticc.scattering import atom_diatom


@pytest.fixture
def cache_example(tmp_path: Path):
    path = Path(__file__).parents[2] / "example/ArHF_electric/python_run.py"
    spec = importlib.util.spec_from_file_location("arhf_electric_cached_example", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pes_dir = tmp_path / "pes"
    pes_dir.mkdir()
    for name in module.PES_FILES:
        (pes_dir / name).write_text("reference PES input\n", encoding="utf-8")
    zeros = np.zeros(2)
    response = ticc.ElectricResponseTable(r=np.array([0.5, 3.5]), mu_z=zeros, alpha_xx=zeros, alpha_zz=zeros, beta_zzz=zeros, beta_xxz=zeros)

    def monomer(r):
        return 0.03 * (r - 1.8) ** 2

    basis = ticc.prepare_DiatomElectric(monomer, response, r=(0.8, 3.2), n_dvr=20, n_podvr=2, electric_strength=0.0, jmax=1, M=0, lmax=1, mass=1000.0)
    system = ticc.build_ScattSystem(
        ticc.AtomSpec(),
        basis,
        M=0,
        lmax=1,
        reduced_mass=2000.0,
        potential=ticc.PESWrapper(interaction=lambda R, q: R + q[0] + np.cos(q[1]), monomer_Y=monomer),
    )
    return module, system, pes_dir, tmp_path / "cache"


def test_cache_roundtrip_reuses_values_and_preserves_contracted_matrix(cache_example, monkeypatch: pytest.MonkeyPatch) -> None:
    module, system, pes_dir, root = cache_example
    original_prepare = ticc.prepare_potential
    prepared = []

    def track(*args, **kwargs):
        grid = original_prepare(*args, **kwargs)
        prepared.append(grid)
        return grid

    monkeypatch.setattr(ticc, "prepare_potential", track)
    first = module._cached_potential(system, pes_dir, root, (3.0, 3.2), (0.1,), n_theta_r=3, n_theta_R=3, n_delta=4)
    second = module._cached_potential(system, pes_dir, root, (3.0, 3.2), (0.1,), n_theta_r=3, n_theta_R=3, n_delta=4, processes=2)
    assert len(prepared) == 1
    assert isinstance(second.values, np.memmap)
    assert not second.values.flags.writeable
    np.testing.assert_array_equal(first.values, prepared[0].values)
    np.testing.assert_array_equal(second.values, prepared[0].values)
    np.testing.assert_array_equal(second.radial_points, prepared[0].radial_points)
    assert second.sectors == prepared[0].sectors
    for category in ("coordinates", "weights"):
        for (name, values), (expected_name, expected) in zip(getattr(second, category), getattr(prepared[0], category), strict=True):
            assert name == expected_name
            np.testing.assert_array_equal(values, expected)
    before = atom_diatom.build_hamiltonian_electric_sf(system, potential_grid=prepared[0])
    after = atom_diatom.build_hamiltonian_electric_sf(system, potential_grid=second)
    np.testing.assert_array_equal(before.V(second.radial_points), after.V(second.radial_points))
    assert {file.suffix for file in root.rglob("*") if file.is_file()} == {".npy", ".npz", ".toml"}


def test_cache_fingerprint_tracks_geometry_and_pes_without_overwriting_old_values(cache_example) -> None:
    module, system, pes_dir, root = cache_example
    first = module._cached_potential(system, pes_dir, root, (3.0, 3.2), (0.1,), n_theta_r=3, n_theta_R=3, n_delta=4)
    snapshot = first.values.copy()
    module._cached_potential(system, pes_dir, root, (3.0, 3.2), (0.1,), n_theta_r=4, n_theta_R=3, n_delta=4)
    (pes_dir / "weights.txt-23").write_text("updated PES weights\n", encoding="utf-8")
    module._cached_potential(system, pes_dir, root, (3.0, 3.2), (0.1,), n_theta_r=3, n_theta_R=3, n_delta=4)
    assert len(list(root.iterdir())) == 3
    np.testing.assert_array_equal(first.values, snapshot)


def test_failed_save_does_not_publish_an_incomplete_cache(cache_example, monkeypatch: pytest.MonkeyPatch) -> None:
    module, system, pes_dir, root = cache_example

    def fail(*args, **kwargs):
        raise OSError("simulated full disk")

    with monkeypatch.context() as patch:
        patch.setattr(np, "save", fail)
        with pytest.raises(OSError, match="full disk"):
            module._cached_potential(system, pes_dir, root, (3.0, 3.2), (0.1,), n_theta_r=3, n_theta_R=3, n_delta=4)
    assert list(root.iterdir()) == []
    grid = module._cached_potential(system, pes_dir, root, (3.0, 3.2), (0.1,), n_theta_r=3, n_theta_R=3, n_delta=4)
    assert grid.values.shape == (3, 2, 3, 3, 4)
