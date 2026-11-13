"""Opt-in checks against the user's downloaded full NO-H2 B/F PES files."""

import importlib.util
import os
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.basis.podvr import VibPODVR
from pyticc.constants import AU2CM, energy_to_au
from pyticc.fine_structure import FSConstants, build_fs_diatom_diatom_channels, build_fs_monomer_basis
from pyticc.hyperfine_structure import HFSConstants, NuclearSpinSpec, build_hfs_diatom_diatom_channels, build_hfs_monomer_basis
from pyticc.matrix.interaction import hfs_diatom_diatom as hfs
from pyticc.pes import get_spin_resolved_grid_diatom_diatom, load_pi_sigma_pes
from pyticc.pes.pi_sigma import _read_expansion
from tests.hyperfine_models import h2_monomer, no_monomer
from tests.pi_sigma_reference import bf_term_matrix

FILES = ("pot_noh2_ccsdtf12_avtzbf.dat", "pot_noh2_mrci_extrap_cc.dat")


@pytest.fixture(scope="module")
def pes_directory() -> Path:
    configured = os.environ.get("PYTICC_NOH2_PES_DIR")
    if configured is None:
        pytest.skip("Set PYTICC_NOH2_PES_DIR to the downloaded NOH2 PES directory")
    directory = Path(configured)
    for name in (*FILES, "pot_noh2.py"):
        assert (directory / name).is_file(), f"Missing requested local PES file: {directory / name}"
    return directory


def _quadrature(nx=8, ny=6, nphi=28) -> tuple[np.ndarray, ...]:
    x, wx = gauss_legendre_dvr(-1, 1, nx)
    y, wy = gauss_legendre_dvr(-1, 1, ny)
    phi, wp = gauss_legendre_dvr(0, np.pi, nphi)
    return np.arccos(x), wx, np.arccos(y), wy, phi, wp


def _basis(two_J=1, P=1):
    return build_hfs_diatom_diatom_channels(no_monomer(), h2_monomer(), two_J, P, E_X_cut=energy_to_au(8, "cm-1"), E_Y_cut=energy_to_au(400, "cm-1"))


def _grid(pes, basis, radial, quadrature):
    return get_spin_resolved_grid_diatom_diatom(
        pes, radial, basis.monomer_X.vib.grids, basis.monomer_Y.vib.grids, quadrature[0], quadrature[2], quadrature[4]
    )


def _supplier(directory: Path, name: str):
    spec = importlib.util.spec_from_file_location("noh2_supplier_reference", directory / "pot_noh2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Pot2Pi1Sg(directory / name)


@pytest.mark.parametrize("name", FILES)
def test_loaded_coefficients_match_unmodified_supplier_cubic_interpolation(pes_directory: Path, name: str) -> None:
    radii, terms, coefficients = _read_expansion(pes_directory / name)
    supplier = _supplier(pes_directory, name)
    assert len(terms) == len(supplier.funcs) == 53 and radii.size == 72
    np.testing.assert_array_equal(radii, supplier.rs)
    for index, (label, callback) in enumerate(supplier.funcs):
        lx, ly, ell, diagonal = terms[index]
        assert label == f"{'B' if diagonal else 'F'} ({lx}, {ly}, {ell})"
        np.testing.assert_allclose(coefficients[index], callback(radii), rtol=5e-15, atol=2e-13)
    pes = load_pi_sigma_pes(pes_directory / name)
    geometry = np.array([[2.175], [1.4], [0.0], [0.0], [0.3]])
    # At aligned axes only diagonal l_X=l_Y=l=0/allowed m=0 terms survive;
    # the full geometry matrix is checked independently below.
    values = pes.interaction_many(np.array([4.5, 6.5, 10.0, 20.0, 40.0]), geometry)
    assert np.all(np.isfinite(values))
    np.testing.assert_array_equal(values, values.conj().swapaxes(-1, -2))


@pytest.mark.parametrize("name", FILES)
def test_full_downloaded_pes_in_zero_I_hfs_basis_matches_analytic_3j_reference(pes_directory: Path, name: str, record_property) -> None:
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    no = build_fs_monomer_basis(vib, (1, 3), 2, 1, FSConstants(A=0.01, B=0.001))
    h2 = build_fs_monomer_basis(vib, (2,), 0, 0, FSConstants(B=0.002))
    fs = build_fs_diatom_diatom_channels(no, h2, 1, 1)
    basis = build_hfs_diatom_diatom_channels(
        build_hfs_monomer_basis(no, NuclearSpinSpec((0, 0)), HFSConstants()),
        build_hfs_monomer_basis(h2, NuclearSpinSpec((0, 0)), HFSConstants()),
        1,
        1,
    )
    pes = load_pi_sigma_pes(pes_directory / name)
    quadrature = _quadrature()
    prepared = hfs.prepare(basis, *quadrature, two_total_spins=pes.two_total_spins, orbital_states=pes.orbital_states)
    radial = np.array([4.625, 6.625, 10.25, 21.0])
    actual = hfs.contract(prepared, _grid(pes, basis, radial, quadrature))
    _, terms, _ = _read_expansion(pes_directory / name)
    reference = np.zeros_like(actual)
    supplier = _supplier(pes_directory, name)
    for term, (_, callback) in zip(terms, supplier.funcs, strict=True):
        if term[0] > 3 or term[1] > 2:
            continue
        reference += (callback(radial) / AU2CM)[:, None, None] * bf_term_matrix(fs, *term)[None]
    lookup = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_j12, c.two_K): i for i, c in enumerate(fs)}
    indices = [lookup[(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_f12, c.two_K)] for c in basis]
    reference = reference[:, indices][:, :, indices]
    error = float(np.max(np.abs(actual - reference)))
    record_property("analytic_max_error_cm-1", error * AU2CM)
    np.testing.assert_allclose(actual, reference, atol=3e-13, rtol=3e-13)


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("P", [-1, 1])
@pytest.mark.parametrize("two_J", [1, 3])
def test_full_noh2_pes_conserves_h2_nuclear_I_and_total_K(pes_directory: Path, name: str, P: int, two_J: int, record_property) -> None:
    pes, basis, quadrature = load_pi_sigma_pes(pes_directory / name), _basis(two_J, P), _quadrature()
    prepared = hfs.prepare(basis, *quadrature, two_total_spins=pes.two_total_spins, orbital_states=pes.orbital_states)
    radial = np.array([4.5, 6.5, 10.0, 20.0, 40.0])
    matrix = hfs.contract(prepared, _grid(pes, basis, radial, quadrature))
    spins = []
    for channel in basis:
        values = {state.two_I for state in basis.monomer_Y.blocks[channel.block_Y].coupled_states}
        assert len(values) == 1
        spins.append(values.pop())
    spins = np.asarray(spins)
    K = np.asarray([channel.two_K for channel in basis])
    cross_I, cross_K = spins[:, None] != spins[None], K[:, None] != K[None]
    assert set(spins) == {0, 2}
    assert np.count_nonzero(matrix[:, cross_I]) == 0
    assert np.count_nonzero(matrix[:, cross_K]) == 0
    assert np.max(np.abs(matrix)) > 1e-4
    np.testing.assert_array_equal(matrix, matrix.conj().swapaxes(-1, -2))
    record_property("n_channels", len(basis))
    record_property("para_ortho_max_au", float(np.max(np.abs(matrix[:, cross_I]))))
    record_property("max_imaginary_au", float(np.max(np.abs(matrix.imag))))
    record_property("max_interaction_cm-1", float(np.max(np.abs(matrix))) * AU2CM)


def test_noh2_quadrature_convergence_and_off_diagonal_orbital_contribution(pes_directory: Path, record_property) -> None:
    pes, basis = load_pi_sigma_pes(pes_directory / FILES[0]), _basis()
    matrices = []
    radial = np.array([4.5, 6.5, 20.0])
    for quadrature in (_quadrature(), _quadrature(10, 8, 36)):
        prepared = hfs.prepare(basis, *quadrature, two_total_spins=pes.two_total_spins, orbital_states=pes.orbital_states)
        grid = _grid(pes, basis, radial, quadrature)
        matrices.append(hfs.contract(prepared, grid))
    error = float(np.max(np.abs(matrices[0] - matrices[1])))
    record_property("quadrature_max_error_cm-1", error * AU2CM)
    np.testing.assert_allclose(matrices[0], matrices[1], atol=3e-13, rtol=3e-13)
    grid[..., 0, 0, 0] = grid[..., 0, 1, 1] = 0
    off_diagonal = hfs.contract(prepared, grid)
    contribution = float(np.max(np.abs(off_diagonal)))
    record_property("orbital_off_diagonal_max_cm-1", contribution * AU2CM)
    assert contribution > 1e-7


@pytest.mark.parametrize("name", FILES)
def test_downloaded_pes_couples_both_no_spin_orbit_manifolds(pes_directory: Path, name: str, record_property) -> None:
    no = no_monomer()
    no = replace(no, blocks=tuple(block for block in no.blocks if block.two_f == 3))
    basis = build_hfs_diatom_diatom_channels(no, h2_monomer(), 1, 1, E_Y_cut=energy_to_au(200, "cm-1"))
    pes, quadrature = load_pi_sigma_pes(pes_directory / name), _quadrature()
    prepared = hfs.prepare(basis, *quadrature, two_total_spins=pes.two_total_spins, orbital_states=pes.orbital_states)
    grid = _grid(pes, basis, 6.5, quadrature)
    grid[..., 0, 0, 0] = grid[..., 0, 1, 1] = 0
    matrix = hfs.contract(prepared, grid)
    upper = np.asarray(
        [((no.blocks[c.block_X].reference_energy - no.energy_zero) + no.blocks[c.block_X].relative_energies[c.tau_X]) * AU2CM > 100 for c in basis]
    )
    assert np.any(upper) and np.any(~upper)
    coupling = float(np.max(np.abs(matrix[upper][:, ~upper])))
    record_property("spin_orbit_n_channels", len(basis))
    record_property("spin_orbit_off_diagonal_coupling_cm-1", coupling * AU2CM)
    assert coupling > 1e-8


def test_real_noh2_pes_device_contraction_matches_host_for_nuclear_channels(pes_directory: Path) -> None:
    pes, basis, quadrature = load_pi_sigma_pes(pes_directory / FILES[0]), _basis(), _quadrature(6, 4, 16)
    prepared = hfs.prepare(basis, *quadrature, two_total_spins=pes.two_total_spins, orbital_states=pes.orbital_states)
    grid = _grid(pes, basis, np.array([6.5, 10.0]), quadrature)
    selected = tuple(np.linspace(0, len(basis) - 1, 8, dtype=int))
    expected = hfs.contract(prepared, grid, selected)
    device = jax.devices("cpu")[0]
    actual = hfs.contract_device(prepared, hfs.device_basis(prepared, device), grid, device, selected)
    np.testing.assert_allclose(np.asarray(actual), expected, atol=2e-17, rtol=3e-13)
