"""Tests for field-strength scans with shared field-free and BF data."""

from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.spin_resolved import SpinResolvedPES, allowed_total_spins, orbital_product_states
from pyticc.spin import FSConstants, build_diatom_fs_basis, build_spin_monomer
from tests.unit.test_fs_electric_monomer import _response, _single_grid_sigma_monomer


def _monomer_potential(r: np.ndarray) -> np.ndarray:
    return 0.1 * (r - 1.4) ** 2


def test_field_scan_projection_and_batching() -> None:
    _check_scan_matches_per_field_runs_and_reuses_bf_contractions()
    _check_scan_field_batches_respect_workspace_target_and_reject_invalid_channels()
    _check_scan_symmetry_multiwindow_collision_and_device_matrix_pes()


def _check_scan_matches_per_field_runs_and_reuses_bf_contractions() -> None:
    """Scan results match per-field solves and BF contractions do not grow with the field count."""
    mass = 1000.0
    grid = 2.0
    monomer = _single_grid_sigma_monomer(grid, mass, jmax=1)
    response = _response(grid, mu=0.3)

    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        envelope = 1.0e-4 * np.exp(-(((R - 5.0) / 1.2) ** 2))
        return envelope * (1.0 + 0.4 * np.cos(coordinates[2]) * np.cos(coordinates[3]) + 0.2 * np.cos(coordinates[4]))

    pes = PESWrapper(interaction=interaction)
    strengths = (0.0, 1.0e-6, 1.0e-5)
    energies = np.array([8.0e-4, 2.0e-3])
    reference_dressed = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=0.0)
    monomer_levels = np.sort(reference_dressed.relative_energies(0))
    cutoff = float(monomer_levels[-1])
    channel_spec = ticc.ChannelSpec(E_X_cut=cutoff, E_Y_cut=cutoff)
    scan = ticc.scan_fields(
        monomer,
        monomer,
        response,
        response,
        strengths,
        energies,
        two_M=0,
        lmax=1,
        potential=pes,
        reduced_mass=2000.0,
        channel=channel_spec,
        boundaries=(4.0, 8.0),
        half_steps=(0.2,),
        n_theta_X=8,
        n_theta_Y=8,
        n_phi=10,
        propagation=ticc.Propagation(device="cpu"),
    )
    assert isinstance(scan, ticc.FieldScanResult)
    assert scan.strengths_au == strengths
    assert scan.bf_contractions > 0
    assert scan.potential_grid_size > 0
    np.testing.assert_allclose(scan.energies, energies)

    # A one-strength scan using the same grid/settings must need the same number of BF contractions.
    single = ticc.scan_fields(
        monomer,
        monomer,
        response,
        response,
        (1.0e-6,),
        energies,
        two_M=0,
        lmax=1,
        potential=pes,
        reduced_mass=2000.0,
        channel=channel_spec,
        boundaries=(4.0, 8.0),
        half_steps=(0.2,),
        n_theta_X=8,
        n_theta_Y=8,
        n_phi=10,
        propagation=ticc.Propagation(device="cpu"),
    )
    assert single.bf_contractions == scan.bf_contractions

    shared_grid = None
    for index, strength in enumerate(strengths):
        dressed = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=strength)
        system = ticc.build_ScattSystem(dressed, dressed, two_M=0, lmax=1, potential=pes, reduced_mass=2000.0, channel=channel_spec)
        if shared_grid is None:
            shared_grid = ticc.prepare_potential(system, (4.0, 8.0), (0.2,), n_theta_X=8, n_theta_Y=8, n_phi=10)
        reference = ticc.solve(system, energies, shared_grid, ticc.Propagation(device="cpu"))
        assert isinstance(reference, ticc.ScatteringResult)
        for energy_index in range(energies.size):
            np.testing.assert_allclose(scan[index].result.Smat[energy_index], reference.Smat[energy_index], atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(scan[index].result.basis.E_int, system.basis.E_int, atol=0.0, rtol=0.0)
        assert scan[index].energy_zero == system.basis.energy_zero
        assert scan[index].result.basis.n_channel == system.basis.n_channel


def test_toml_scan_au_and_kv_cm_are_equivalent(tmp_path: Path) -> None:
    """TOML strength lists in au and kV/cm produce identical results in input order."""
    response = tmp_path / "response.csv"
    response.write_text("r,mu_z,alpha_xx,alpha_zz,beta_zzz,beta_xxz\n0.4,0.3,0,0,0,0\n3.5,0.3,0,0,0,0\n")

    _check_atom_scan(tmp_path)

    def template(strength_key: str, values: str) -> str:
        return f"""
type = "AB+CD_electric"
diatom_X = ["H", "H"]
diatom_Y = ["H", "H"]
two_M = 0
lmax = 1
energies_cm = [100.0]

[basis_X]
r = [0.4, 3.5]
n_dvr = 20
n_podvr = 2
vmax = 0

[basis_Y]
r = [0.4, 3.5]
n_dvr = 20
n_podvr = 2
vmax = 0

[spin.diatom_X]
two_lambda_abs = 0
two_S = 0
two_jmax = 2
constants = {{ unit = "cm-1", B = 60.853 }}

[spin.diatom_Y]
two_lambda_abs = 0
two_S = 0
two_jmax = 2
constants = {{ unit = "cm-1", B = 60.853 }}

[electric]
{strength_key} = {values}
response_X_csv = "response.csv"
response_Y_csv = "response.csv"

[quadrature]
n_theta_X = 4
n_theta_Y = 4
n_phi = 4

[channels]
E_X_cut_cm = 1000.0
E_Y_cut_cm = 1000.0

[potential_grid]
radial_boundaries = [4.0, 8.0]
radial_half_steps = [0.2]
processes = 1

[propagation]
mode = "inelastic"
device = "cpu"
"""

    au_input = tmp_path / "au.toml"
    au_input.write_text(template("strengths_au", "[0.0, 1.0e-6]"))
    kv_input = tmp_path / "kv.toml"
    kv_input.write_text(template("strengths_kv_cm", f"[0.0, {1.0e-6 * ticc.AU2KVCM}]"))
    pes = PESWrapper(
        interaction=lambda R, coordinates: np.zeros(coordinates.shape[1]),
        monomer_X=_monomer_potential,
        monomer_Y=_monomer_potential,
    )
    au_scan = ticc.run(au_input, pes=pes)
    kv_scan = ticc.run(kv_input, pes=pes)
    assert isinstance(au_scan, ticc.FieldScanResult) and isinstance(kv_scan, ticc.FieldScanResult)
    assert au_scan.strengths_au == kv_scan.strengths_au
    for left, right in zip(au_scan, kv_scan, strict=True):
        assert left.result.basis.n_channel == right.result.basis.n_channel
        for lmat, rmat in zip(left.result.Smat, right.result.Smat, strict=True):
            np.testing.assert_allclose(lmat, rmat, atol=1e-14, rtol=0.0)

    # Report helpers work directly on FieldScanResult.
    summary = ticc.report.field_scan(au_scan)
    s_report = ticc.report.smatrix(au_scan)
    assert "FieldScanResult: strengths=2" in summary
    assert "Field [0]" in s_report and "Field [1]" in s_report
    with pytest.raises(ValueError, match="Filters l do not apply"):
        ticc.report.smatrix(au_scan, l=999)

    # TOML scan with molecule_exchange, reflection_symmetry, collision_energies_cm, and .ptg storage reuse.
    ptg_path = tmp_path / "scan_cache.ptg"
    sym_toml = tmp_path / "sym_scan.toml"
    sym_toml.write_text(
        template("strengths_au", "[0.0, 1.0e-5]")
        .replace("lmax = 1", "lmax = 1\nmolecule_exchange = 1\nreflection_symmetry = 1")
        .replace("energies_cm = [100.0]", "collision_energies_cm = [100.0]\nincident_channel = 0")
        .replace("processes = 1", f'processes = 1\nfile = "{ptg_path.name}"\noverwrite = true')
    )
    sym_scan = ticc.run(sym_toml, pes=pes)
    assert isinstance(sym_scan, ticc.FieldScanResult)
    assert sym_scan.energy_mode == "collision"
    assert ptg_path.exists()
    for point in sym_scan:
        assert point.incident_channel == 0
        assert point.incident_threshold is not None
        np.testing.assert_allclose(point.energies, point.incident_threshold + sym_scan.energies, atol=1e-15, rtol=0.0)

    # Re-run with reuse=true and a PES that raises if evaluated, proving the .ptg archive is reused.
    sym_toml.write_text(sym_toml.read_text().replace("overwrite = true", "overwrite = false\nreuse = true"))
    reused_pes = PESWrapper(
        interaction=lambda R, coords: (_ for _ in ()).throw(AssertionError("PES should not be re-evaluated")),
        monomer_X=_monomer_potential,
        monomer_Y=_monomer_potential,
    )
    sym_scan_reused = ticc.run(sym_toml, pes=reused_pes)
    assert isinstance(sym_scan_reused, ticc.FieldScanResult)
    for left, right in zip(sym_scan, sym_scan_reused, strict=True):
        np.testing.assert_allclose(left.result.Smat[0], right.result.Smat[0], atol=1e-14, rtol=0.0)

    sym_toml.write_text(sym_toml.read_text().replace("n_phi = 4", "n_phi = 6"))
    with pytest.raises(ValueError, match="requested phi quadrature"):
        ticc.run(sym_toml, pes=reused_pes)


def _check_scan_field_batches_respect_workspace_target_and_reject_invalid_channels() -> None:
    """Limit simultaneous field state storage and validate supplied grids and collision energies."""
    monomer = _single_grid_sigma_monomer(2.0, 1000.0, jmax=1)
    response = _response(2.0, mu=0.3)
    pes = PESWrapper(interaction=lambda R, c: 1e-4 * np.cos(c[2]) * np.cos(c[3]))
    options = dict(two_M=0, lmax=1, potential=pes, reduced_mass=2000.0, boundaries=(4.0, 4.8), half_steps=(0.1,))
    radial = (options["boundaries"], options["half_steps"])
    strengths = tuple(index * 1e-6 for index in range(24))
    energies = (8e-4, 2e-3)
    args = (monomer, monomer, response, response)
    quadrature = dict(n_theta_X=4, n_theta_Y=4, n_phi=4)
    dressed = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=0.0)
    system = ticc.build_ScattSystem(dressed, dressed, two_M=0, lmax=1, potential=pes, reduced_mass=2000.0)
    grid = ticc.prepare_potential(system, *radial, **quadrature)
    reference = ticc.scan_fields(*args, strengths, energies, **options, potential_grid=grid, propagation=ticc.Propagation(device="cpu"))
    target_mb = 0.025
    scan = ticc.scan_fields(
        *args, strengths, energies, **options, potential_grid=grid, propagation=ticc.Propagation(device="cpu", memory_mb=target_mb)
    )
    assert scan.strengths_au == reference.strengths_au
    assert scan.bf_contractions > reference.bf_contractions
    assert sum(point.result.Y_propagated.nbytes for point in scan) > target_mb * 1024**2
    assert scan.peak_memory_mb <= target_mb
    for point, expected in zip(scan, reference, strict=True):
        for actual_S, expected_S in zip(point.result.Smat, expected.result.Smat, strict=True):
            np.testing.assert_allclose(actual_S, expected_S, atol=1e-13, rtol=0.0)

    with pytest.raises(ValueError, match="radial boundaries or half-steps"):
        ticc.scan_fields(*args, strengths[:1], energies, **(options | {"boundaries": (4.0, 5.0)}), potential_grid=grid)
    with pytest.raises(ValueError, match="requested phi quadrature"):
        ticc.scan_fields(*args, strengths[:1], energies, **options, potential_grid=grid, n_phi=6)
    with pytest.raises(ValueError, match="at least one retained channel"):
        ticc.scan_fields(*args, strengths[:1], energies, **(options | {"two_M": 8}))
    with pytest.raises(ValueError, match="strictly positive"):
        ticc.scan_fields(*args, strengths[:1], [0.0, -1e-5], **options, incident_channel=0)
    empty = options | {"lmax": 0, "channel": ticc.ChannelSpec(E_X_cut=0.0, E_Y_cut=0.0), "molecule_exchange": -1}
    with pytest.raises(ValueError, match="No incident channel"):
        ticc.scan_fields(*args, strengths[:1], energies, **empty, incident_channel=0)
    empty_scan = ticc.scan_fields(*args, strengths[:1], energies, **empty)
    assert empty_scan[0].result.Smat[0].shape == (0, 0)

    op = ticc.prepare_dipole_operator(monomer, response)
    with pytest.raises(ValueError, match="at most one of response, unit_dipoles, and dipole_operator"):
        ticc.build_DiatomFSElectricBasis(monomer, _response(2.0, mu=0.6), electric_strength=1e-4, dipole_operator=op)
    with pytest.raises(ValueError, match="at most one of response, unit_dipoles, and dipole_operator"):
        ticc.build_DiatomFSElectricBasis(monomer, electric_strength=1e-4, unit_dipoles=op.unit_dipoles, dipole_operator=op)


def _check_scan_symmetry_multiwindow_collision_and_device_matrix_pes() -> None:
    """Verify symmetry blocking, multi-window invariance, collision energies, and GPU/matrix-PES parity."""
    mass = 1000.0
    grid = 2.0
    monomer = _single_grid_sigma_monomer(grid, mass, jmax=1)
    response = _response(grid, mu=0.3, alpha_zz=6, beta_zzz=9)
    other_response = _response(grid, mu=0.3, alpha_zz=6)

    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        envelope = 1.0e-4 * np.exp(-(((R - 5.0) / 1.2) ** 2))
        return envelope * (1.0 + 0.4 * np.cos(coordinates[2]) * np.cos(coordinates[3]) + 0.2 * np.cos(coordinates[4]))

    pes = PESWrapper(interaction=interaction)
    strengths = (0.0, 1.0e-6, 1.0e-5)
    energies = np.array([8.0e-4, 2.0e-3])

    # 1. molecule_exchange must reject mismatched responses.
    with pytest.raises(ValueError, match="identical electric response"):
        ticc.scan_fields(
            monomer,
            monomer,
            response,
            other_response,
            strengths,
            energies,
            two_M=0,
            lmax=1,
            potential=pes,
            reduced_mass=2000.0,
            boundaries=(4.0, 8.0),
            half_steps=(0.2,),
            n_theta_X=8,
            n_theta_Y=8,
            n_phi=10,
            molecule_exchange=1,
            propagation=ticc.Propagation(device="cpu"),
        )

    # 2. molecule_exchange=+1/-1 and reflection_symmetry=+1/-1 match per-field solve exactly.
    for ex, ref in ((1, 0), (-1, 0), (0, 1), (1, 1), (-1, -1)):
        scan = ticc.scan_fields(
            monomer,
            monomer,
            response,
            response,
            strengths,
            energies,
            two_M=0,
            lmax=1,
            potential=pes,
            reduced_mass=2000.0,
            boundaries=(4.0, 8.0),
            half_steps=(0.2,),
            n_theta_X=8,
            n_theta_Y=8,
            n_phi=10,
            molecule_exchange=ex,
            reflection_symmetry=ref,
            propagation=ticc.Propagation(device="cpu"),
        )
        shared_grid = None
        for idx, strength in enumerate(strengths):
            dressed = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=strength)
            system = ticc.build_ScattSystem(
                dressed,
                dressed,
                two_M=0,
                lmax=1,
                potential=pes,
                reduced_mass=2000.0,
                molecule_exchange=ex,
                reflection_symmetry=ref,
            )
            if shared_grid is None:
                shared_grid = ticc.prepare_potential(system, (4.0, 8.0), (0.2,), n_theta_X=8, n_theta_Y=8, n_phi=10)
            ref_res = ticc.solve(system, energies, shared_grid, ticc.Propagation(device="cpu"))
            assert isinstance(ref_res, ticc.ScatteringResult)
            for e_idx in range(energies.size):
                np.testing.assert_allclose(scan[idx].result.Smat[e_idx], ref_res.Smat[e_idx], atol=1e-13, rtol=0.0)

    # 3. Multi-window tight memory_mb with varying n_channel keeps bf_contractions strictly invariant.
    ref0 = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=0.0)
    cutoff = float(np.sort(ref0.relative_energies(0))[-1])
    cs = ticc.ChannelSpec(E_X_cut=cutoff, E_Y_cut=cutoff)
    tight_prop = ticc.Propagation(device="cpu", memory_mb=0.5)
    single_mw = ticc.scan_fields(
        monomer,
        monomer,
        response,
        response,
        (0.0,),
        np.array([2.0e-3]),
        two_M=0,
        lmax=1,
        potential=pes,
        reduced_mass=2000.0,
        channel=cs,
        boundaries=(4.0, 14.0),
        half_steps=(0.05,),
        n_theta_X=8,
        n_theta_Y=8,
        n_phi=10,
        propagation=tight_prop,
    )
    multi_mw = ticc.scan_fields(
        monomer,
        monomer,
        response,
        response,
        (0.0, 1.0e-6, 1.0e-5),
        np.array([2.0e-3]),
        two_M=0,
        lmax=1,
        potential=pes,
        reduced_mass=2000.0,
        channel=cs,
        boundaries=(4.0, 14.0),
        half_steps=(0.05,),
        n_theta_X=8,
        n_theta_Y=8,
        n_phi=10,
        propagation=tight_prop,
    )
    assert single_mw.bf_contractions > 1
    assert multi_mw.bf_contractions == single_mw.bf_contractions
    assert multi_mw.peak_memory_mb > 0.0

    # 4. Collision-energy scan with callable incident_channel matches per-field solve at threshold + E_coll.
    coll_energies = np.array([5.0e-4, 1.5e-3])
    coll_scan = ticc.scan_fields(
        monomer,
        monomer,
        response,
        response,
        (0.0, 2.0e-5),
        coll_energies,
        two_M=0,
        lmax=1,
        potential=pes,
        reduced_mass=2000.0,
        boundaries=(4.0, 8.0),
        half_steps=(0.2,),
        n_theta_X=8,
        n_theta_Y=8,
        n_phi=10,
        incident_channel=lambda basis: basis.n_channel - 1,
        propagation=ticc.Propagation(device="cpu"),
    )
    assert coll_scan.energy_mode == "collision"
    for point in coll_scan:
        ch_idx = point.result.basis.n_channel - 1
        assert point.incident_channel == ch_idx
        expected_tot = point.result.basis.E_int[ch_idx] + coll_energies
        np.testing.assert_allclose(point.energies, expected_tot, atol=1e-15, rtol=0.0)
        dressed = ticc.build_DiatomFSElectricBasis(monomer, response, electric_strength=point.strength_au)
        system = ticc.build_ScattSystem(dressed, dressed, two_M=0, lmax=1, potential=pes, reduced_mass=2000.0)
        grid_ref = ticc.prepare_potential(system, (4.0, 8.0), (0.2,), n_theta_X=8, n_theta_Y=8, n_phi=10)
        ref_res = ticc.solve(system, expected_tot, grid_ref, ticc.Propagation(device="cpu"))
        assert isinstance(ref_res, ticc.ScatteringResult)
        for e_idx in range(coll_energies.size):
            np.testing.assert_allclose(point.result.Smat[e_idx], ref_res.Smat[e_idx], atol=1e-13, rtol=0.0)

    # 5. Open-shell 2Pi + 2Pi 4x4 matrix PES on CPU and JAX device kernels + weak complex PES preservation.
    vib_pi = VibPODVR(np.array([grid]), np.array([0.0]), np.ones((1, 1)))
    pi_const = FSConstants(A=0.01, B=1.0 / (2.0 * mass * grid**2), gamma=0.0005, P=0.0002, Q=0.0001)
    pi_mon = build_spin_monomer(build_diatom_fs_basis(vib_pi, (1,), 2, 1, pi_const))
    pi_resp = _response(grid, mu=0.6)
    spins = allowed_total_spins(pi_mon.two_S, pi_mon.two_S)
    orbitals = orbital_product_states(pi_mon, pi_mon)

    def eval_pi_real(R: float, coords: np.ndarray) -> np.ndarray:
        n_pts = coords.shape[1]
        env = 2.0e-4 * np.exp(-(((R - 6.0) / 1.5) ** 2))
        c1, c2, cphi = np.cos(coords[2]), np.cos(coords[3]), np.cos(coords[4])
        out = np.zeros((n_pts, len(spins), 4, 4), dtype=np.float64)
        for s_idx, scale in enumerate((1.0, 0.7)):
            v0 = env * scale * (1.0 + 0.3 * c1 * c2)
            v_off = 0.15 * env * scale * np.sin(coords[2]) * np.sin(coords[3]) * cphi
            for o in range(4):
                out[:, s_idx, o, o] = v0
            out[:, s_idx, 0, 3] = out[:, s_idx, 3, 0] = v_off
            out[:, s_idx, 1, 2] = out[:, s_idx, 2, 1] = v_off
        return out

    pi_pes = SpinResolvedPES(eval_pi_real, spins, orbitals)
    pi_strengths = (0.0, 1.0e-5)
    pi_energies = np.array([1.0e-3])
    pi_cpu = ticc.scan_fields(
        pi_mon,
        pi_mon,
        pi_resp,
        pi_resp,
        pi_strengths,
        pi_energies,
        two_M=0,
        lmax=1,
        potential=pi_pes,
        reduced_mass=2000.0,
        boundaries=(4.5, 8.5),
        half_steps=(0.25,),
        n_theta_X=6,
        n_theta_Y=6,
        n_phi=6,
        molecule_exchange=1,
        reflection_symmetry=1,
        propagation=ticc.Propagation(device="cpu", memory_mb=0.5),
    )
    pi_dev = ticc.scan_fields(
        pi_mon,
        pi_mon,
        pi_resp,
        pi_resp,
        pi_strengths,
        pi_energies,
        two_M=0,
        lmax=1,
        potential=pi_pes,
        reduced_mass=2000.0,
        boundaries=(4.5, 8.5),
        half_steps=(0.25,),
        n_theta_X=6,
        n_theta_Y=6,
        n_phi=6,
        molecule_exchange=1,
        reflection_symmetry=1,
        propagation=ticc.Propagation(device="cpu", memory_mb=0.5),
        _use_device_kernels=True,
    )
    assert pi_cpu.bf_contractions == pi_dev.bf_contractions
    for idx, strength in enumerate(pi_strengths):
        assert pi_cpu[idx].result.Y_propagated.dtype == np.complex128
        assert pi_dev[idx].result.Y_propagated.dtype == np.complex128
        np.testing.assert_allclose(pi_dev[idx].result.Smat[0], pi_cpu[idx].result.Smat[0], atol=1e-12, rtol=0.0)
        dressed = ticc.build_DiatomFSElectricBasis(pi_mon, pi_resp, electric_strength=strength)
        sys_pi = ticc.build_ScattSystem(
            dressed,
            dressed,
            two_M=0,
            lmax=1,
            potential=pi_pes,
            reduced_mass=2000.0,
            molecule_exchange=1,
            reflection_symmetry=1,
        )
        grid_pi = ticc.prepare_potential(sys_pi, (4.5, 8.5), (0.25,), n_theta_X=6, n_theta_Y=6, n_phi=6)
        ref_pi = ticc.solve(sys_pi, pi_energies, grid_pi, ticc.Propagation(device="cpu"))
        assert isinstance(ref_pi, ticc.ScatteringResult)
        np.testing.assert_allclose(pi_cpu[idx].result.Smat[0], ref_pi.Smat[0], atol=1e-12, rtol=0.0)

    # 6. Weak genuinely complex matrix PES (|V| ~ 1e-13) must stay complex128 without false downcast.
    def eval_pi_weak_complex(R: float, coords: np.ndarray) -> np.ndarray:
        n_pts = coords.shape[1]
        env = 1.0e-13 * np.exp(-(((R - 6.0) / 1.5) ** 2))
        out = np.zeros((n_pts, len(spins), 4, 4), dtype=np.complex128)
        for s_idx in range(len(spins)):
            for o in range(4):
                out[:, s_idx, o, o] = env
            out[:, s_idx, 0, 3] = 0.5j * env * np.sin(coords[2]) * np.sin(coords[3])
            out[:, s_idx, 3, 0] = -0.5j * env * np.sin(coords[2]) * np.sin(coords[3])
        return out

    weak_pes = SpinResolvedPES(eval_pi_weak_complex, spins, orbitals)
    weak_cpu = ticc.scan_fields(
        pi_mon,
        pi_mon,
        pi_resp,
        pi_resp,
        (1.0e-5,),
        pi_energies,
        two_M=0,
        lmax=1,
        potential=weak_pes,
        reduced_mass=2000.0,
        boundaries=(5.0, 7.0),
        half_steps=(0.5,),
        n_theta_X=6,
        n_theta_Y=6,
        n_phi=6,
        propagation=ticc.Propagation(device="cpu"),
    )
    weak_dev = ticc.scan_fields(
        pi_mon,
        pi_mon,
        pi_resp,
        pi_resp,
        (1.0e-5,),
        pi_energies,
        two_M=0,
        lmax=1,
        potential=weak_pes,
        reduced_mass=2000.0,
        boundaries=(5.0, 7.0),
        half_steps=(0.5,),
        n_theta_X=6,
        n_theta_Y=6,
        n_phi=6,
        propagation=ticc.Propagation(device="cpu"),
        _use_device_kernels=True,
    )
    assert weak_cpu[0].result.Y_propagated.dtype == np.complex128
    assert weak_dev[0].result.Y_propagated.dtype == np.complex128
    np.testing.assert_allclose(weak_dev[0].result.Smat[0], weak_cpu[0].result.Smat[0], atol=1e-13, rtol=0.0)


def _check_atom_scan(tmp_path: Path) -> None:
    """Compare atom-diatom TOML scans with independently constructed single-field runs."""
    pes = PESWrapper(monomer_Y=_monomer_potential, interaction=lambda r, q: 1e-4 * np.exp(-((r - 5) ** 2)) * (1 + np.cos(q[1])))
    path = tmp_path / "atom.toml"
    template = """
atom = "Ar"
diatom = ["H", "F"]
two_M = 0
lmax = 1
energies_cm = [10.0, 100.0]
[basis]
r = [0.4,3.5]
n_dvr = 20
n_podvr = 2
vmax = 0
[spin.diatom]
two_lambda_abs = 0
two_S = 0
two_jmax = 2
constants = { B = 20.559 }
[electric]
strengths_kv_cm = [0.0, 50.0]
response_csv = "response.csv"
[quadrature]
n_theta = 6
[channels]
E_Y_cut_cm = 200.0
[potential_grid]
radial_boundaries = [4.0,8.0]
radial_half_steps = [0.1]
[propagation]
device = "cpu"
mode = "inelastic"
"""
    path.write_text(template)
    scan = ticc.run(path, pes=pes)
    assert len(scan) == 2
    for point, strength in zip(scan, (0.0, 50.0), strict=True):
        path.write_text(template.replace("strengths_kv_cm = [0.0, 50.0]", f"strength_au = {strength * ticc.KVCM2AU}"))
        ref = ticc.run(path, pes=pes)
        np.testing.assert_array_equal(ref.basis.E_int, point.result.basis.E_int)
        for i in range(2):
            np.testing.assert_array_equal(ref.open_channel_indices[i], point.result.open_channel_indices[i])
            np.testing.assert_allclose(ref.Smat[i], point.result.Smat[i], atol=1e-11, rtol=0)
    path.write_text(template.replace("energies_cm =", "incident_channel = 0\ncollision_energies_cm ="))
    collision = ticc.run(path, pes=pes)
    for point in collision:
        np.testing.assert_allclose(point.result.Etot, point.result.basis.E_int[0] + np.array([10.0, 100.0]) * ticc.CM2AU)

    # A cutoff at the first rotational threshold retains the full zero-field
    # multiplet, while the finite-field Stark shifts move levels across it.
    path.write_text(template.replace("200.0", "41.12"))
    truncated = ticc.run(path, pes=pes)
    assert truncated[0].result.basis.n_channel != truncated[1].result.basis.n_channel
    for point, strength in zip(truncated, (0.0, 50.0), strict=True):
        path.write_text(template.replace("200.0", "41.12").replace("strengths_kv_cm = [0.0, 50.0]", f"strength_kv_cm = {strength}"))
        ref = ticc.run(path, pes=pes)
        for actual, expected in zip(point.result.Smat, ref.Smat, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
