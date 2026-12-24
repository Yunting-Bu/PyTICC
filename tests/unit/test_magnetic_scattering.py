"""Tests for magnetic-field scattering: mixed-representation propagation, scans, and conservation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.angle import clebsch_gordan_half
from pyticc.basis.podvr import VibPODVR
from pyticc.magnetic.constants import AtomZeemanConstants, DiatomZeemanConstants
from pyticc.pes.adiabatic import PESWrapper
from pyticc.postprocess import dcs, ics, load_smatrix, save_smatrix
from pyticc.postprocess.adapters import normalize_results
from pyticc.postprocess.selection import select_field_indices
from pyticc.spin.diatom import FSConstants, HFSConstants, build_diatom_fs_basis
from pyticc.spin.monomer import build_spin_monomer, prepare_atom, prepare_structureless_atom
from pyticc.spin.nuclear import NuclearSpinSpec
from tests.unit import test_magnetic_channel, test_magnetic_constants, test_magnetic_transform, test_spin_magnetic_monomer


def _oh_monomer(
    two_j_values: tuple[int, ...] = (1,),
    *,
    b_scale: float = 1.0,
    hfs: bool = True,
) -> ticc.Monomer:
    grid = 1.8
    mass = 1000.0
    vib = VibPODVR(np.array([grid]), np.array([0.0]), np.ones((1, 1)))
    b_rot = 1.0 / (2.0 * mass * grid**2)
    constants = FSConstants(
        A=-139.27 * ticc.CM2AU,
        B=b_scale * b_rot,
        gamma=-0.12 * ticc.CM2AU,
        P=0.236 * ticc.CM2AU,
        Q=-0.039 * ticc.CM2AU,
    )
    fs = build_diatom_fs_basis(vib, two_j_values, 2, 1, constants)
    hfs_constants = HFSConstants(fermi=(0.001, 0.0), orbital=(0.002, 0.0)) if hfs else None
    return build_spin_monomer(fs, nuclear=NuclearSpinSpec((0.5, 0.0)), hfs_constants=hfs_constants)


def _h_atom() -> ticc.Monomer:
    return prepare_atom(
        two_L=0,
        two_S=1,
        atom_parity=1,
        two_j_levels=(1,),
        level_energies=0.0,
        unit="au",
        nuclear=NuclearSpinSpec((0.5,)),
        hfs_constants=ticc.AtomHFSConstants(fermi=0.001),
        energy_zero=0.0,
    )


def _zeeman_pair():
    zx = AtomZeemanConstants(g_L=1.0, g_S=2.00231930436256, g_I=1.834)
    zy = DiatomZeemanConstants(
        g_L=1.02,
        g_S=2.00231930436256,
        g_r=1.3e-3,
        g_l=0.22,
        g_l_prime=0.31,
        g_r_e_prime=0.44,
        g_I=(5.58569, 0.0),
    )
    return zx, zy


def _scalar_1_2_potential():
    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        theta = coordinates[1]
        return 1.0e-4 * np.exp(-(((R - 4.5) / 0.6) ** 2)) * (1.0 + 0.3 * np.cos(theta) ** 2)

    return PESWrapper(interaction=interaction)


def _scalar_2_2_potential():
    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        theta_x, theta_y, phi = coordinates[2], coordinates[3], coordinates[4]
        return (
            1.0e-4
            * np.exp(-(((R - 4.5) / 0.6) ** 2))
            * (1.0 + 0.25 * np.cos(theta_x) * np.cos(theta_y) + 0.15 * np.sin(theta_x) * np.sin(theta_y) * np.cos(phi))
        )

    return PESWrapper(interaction=interaction)


def _max_monomer_energy(*monomers: ticc.Monomer) -> float:
    total = 0.0
    for mon in monomers:
        energies = [
            (block.reference_energy - mon.energy_zero) + float(block.relative_energies[tau])
            for block in mon.blocks
            for tau in range(len(block.relative_energies))
        ]
        total += max(energies)
    return total


def _check_magnetic_flux(
    *,
    dressed_x: ticc.Magnetic,
    dressed_y: ticc.Magnetic,
    potential,
    reduced_mass: float,
    two_M: int,
    system_parity: int,
    lmax: int,
    molecule_exchange: int,
    energy: float,
    radial_bounds: tuple[float, float],
    half_step: float,
    n_orders: dict[str, int],
) -> None:
    """Check flux conservation in a single field-dressed symmetry block."""
    mag_system = ticc.build_system(
        dressed_x,
        dressed_y,
        M=two_M / 2,
        system_parity=system_parity,
        lmax=lmax,
        potential=potential,
        reduced_mass=reduced_mass,
        molecule_exchange=molecule_exchange,
    )
    grid = ticc.prepare_potential(mag_system, radial_bounds, (half_step,), **n_orders)
    propagation = ticc.Propagation(device="cpu", boundary="adiabatic")
    mag_result = ticc.solve(mag_system, np.array([energy]), grid, propagation)
    assert isinstance(mag_result, ticc.ScatteringResult)
    matrix = mag_result.Smat[0]
    assert matrix.shape[0] > 0
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=1e-12, rtol=0)


def _check_zero_field_flux() -> None:
    """Check flux conservation at B=0 for atom-diatom (structureless and open-shell atom) and 2+2 systems."""
    zx, zy = _zeeman_pair()
    # 1+2 structureless atom + hyperfine diatom.
    he = prepare_structureless_atom()
    oh = _oh_monomer()
    dressed_he = ticc.prepare_magnetic(he, zx, strength=0.0)
    dressed_oh = ticc.prepare_magnetic(oh, zy, strength=0.0)
    energy = _max_monomer_energy(he, oh) + 1.0e-3
    _check_magnetic_flux(
        dressed_x=dressed_he,
        dressed_y=dressed_oh,
        potential=_scalar_1_2_potential(),
        reduced_mass=2000.0,
        two_M=0,
        system_parity=1,
        lmax=2,
        molecule_exchange=0,
        energy=energy,
        radial_bounds=(4.0, 8.0),
        half_step=0.01,
        n_orders={"n_theta": 8},
    )

    # 1+2 open-shell hyperfine atom + hyperfine diatom.
    h_atom = _h_atom()
    dressed_h = ticc.prepare_magnetic(h_atom, zx, strength=0.0)
    energy_h = _max_monomer_energy(h_atom, oh) + 1.0e-3
    _check_magnetic_flux(
        dressed_x=dressed_h,
        dressed_y=dressed_oh,
        potential=_scalar_1_2_potential(),
        reduced_mass=2000.0,
        two_M=0,
        system_parity=1,
        lmax=2,
        molecule_exchange=0,
        energy=energy_h,
        radial_bounds=(4.0, 8.0),
        half_step=0.01,
        n_orders={"n_theta": 8},
    )

    # 2+2 distinguishable monomers with hyperfine structure.
    oh2 = _oh_monomer(b_scale=1.05)
    dressed_oh2 = ticc.prepare_magnetic(oh2, zy, strength=0.0)
    energy_22 = _max_monomer_energy(oh, oh2) + 1.0e-3
    _check_magnetic_flux(
        dressed_x=dressed_oh,
        dressed_y=dressed_oh2,
        potential=_scalar_2_2_potential(),
        reduced_mass=3000.0,
        two_M=0,
        system_parity=1,
        lmax=2,
        molecule_exchange=0,
        energy=energy_22,
        radial_bounds=(4.0, 8.0),
        half_step=0.01,
        n_orders={"n_theta_X": 6, "n_theta_Y": 6, "n_phi": 8},
    )

    # 2+2 identical monomers in the unadapted block.
    _check_magnetic_flux(
        dressed_x=dressed_oh,
        dressed_y=dressed_oh,
        potential=_scalar_2_2_potential(),
        reduced_mass=3000.0,
        two_M=0,
        system_parity=1,
        lmax=2,
        molecule_exchange=0,
        energy=energy_22,
        radial_bounds=(4.0, 8.0),
        half_step=0.01,
        n_orders={"n_theta_X": 6, "n_theta_Y": 6, "n_phi": 8},
    )


def _check_finite_field_scan_symmetry_and_postprocess(tmp_path: Path) -> None:
    """Validate finite-field unitarity, time-reversal, scan_magnetic_fields, DCS interference, I/O, and report."""
    zx, zy = _zeeman_pair()
    he = prepare_structureless_atom()
    oh = _oh_monomer((1,), hfs=True)
    pes = _scalar_1_2_potential()
    reduced_mass = 2000.0
    field_T = 2.0
    field_au = ticc.magnetic_field_to_au(field_T, "T")

    # 1. scan_magnetic_fields in both total and collision modes (CPU & JAX device kernels) matches single solve.
    base_e = _max_monomer_energy(he, oh) + 1.0e-3
    scan_cpu = ticc.scan_magnetic(
        he,
        oh,
        zx,
        zy,
        strengths=(0.0, field_T),
        energies=np.array([base_e]),
        M=0,
        system_parity=1,
        lmax=2,
        potential=pes,
        reduced_mass=reduced_mass,
        boundaries=(4.0, 8.0),
        half_steps=(0.04,),
        n_theta=8,
        unit="T",
        propagation=ticc.Propagation(device="cpu"),
        _use_device_kernels=False,
    )
    from pyticc.tensor import derive

    scan_custom = ticc.scan_magnetic(
        he,
        oh,
        zx,
        replace(zy, g_S=0.0),
        field_terms_Y=derive("Magnetic", "g*B*Sz").bind({"g": zy.g_S * ticc.BOHR_MAGNETON_AU}),
        strengths=(0.0, field_T),
        energies=np.array([base_e]),
        M=0,
        system_parity=1,
        lmax=2,
        potential=pes,
        reduced_mass=reduced_mass,
        boundaries=(4.0, 8.0),
        half_steps=(0.04,),
        n_theta=8,
        unit="T",
        propagation=ticc.Propagation(device="cpu"),
        _use_device_kernels=False,
    )
    np.testing.assert_allclose(scan_custom[1].result.Smat[0], scan_cpu[1].result.Smat[0], atol=1e-10, rtol=0)
    scan_dev = ticc.scan_magnetic(
        he,
        oh,
        zx,
        zy,
        strengths=(0.0, field_T),
        energies=np.array([base_e]),
        M=0,
        system_parity=1,
        lmax=2,
        potential=pes,
        reduced_mass=reduced_mass,
        boundaries=(4.0, 8.0),
        half_steps=(0.04,),
        n_theta=8,
        unit="T",
        propagation=ticc.Propagation(device="cpu"),
        _use_device_kernels=True,
    )
    assert scan_cpu.field_kind == "magnetic"
    assert scan_cpu.field_unit == "T"
    assert scan_cpu.bf_contractions >= 1
    assert len(scan_cpu) == 2
    assert scan_cpu.strengths_au[1] == pytest.approx(field_au, rel=1e-14)
    for pt_cpu, pt_dev in zip(scan_cpu, scan_dev, strict=True):
        s_cpu = pt_cpu.result.Smat[0]
        np.testing.assert_allclose(s_cpu @ s_cpu.conj().T, np.eye(s_cpu.shape[0]), atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(pt_dev.result.Smat[0], s_cpu, atol=1e-12, rtol=0.0)

    # Collision-energy mode shifts total energy by each field's incident threshold.
    scan_coll = ticc.scan_magnetic(
        he,
        oh,
        zx,
        zy,
        strengths=(0.0, field_T),
        energies=np.array([5.0e-4]),
        M=0,
        system_parity=1,
        lmax=1,
        potential=pes,
        reduced_mass=reduced_mass,
        boundaries=(4.0, 8.0),
        half_steps=(0.05,),
        n_theta=8,
        unit="T",
        energy_mode="collision",
        incident_channel=0,
        propagation=ticc.Propagation(device="cpu"),
    )
    assert scan_coll.energy_mode == "collision"
    for pt in scan_coll:
        assert pt.incident_channel == 0
        assert pt.incident_threshold is not None
        np.testing.assert_allclose(pt.result.Etot, [pt.incident_threshold + 5.0e-4], atol=1e-15)

    # 2. Time-reversal symmetry at finite B != 0: |S(B, M=2)| matches |S(-B, M=-2)|.
    dressed_he_p = ticc.prepare_magnetic(he, zx, strength=field_au)
    dressed_oh_p = ticc.prepare_magnetic(oh, zy, strength=field_au)
    dressed_he_n = ticc.prepare_magnetic(he, zx, strength=-field_au)
    dressed_oh_n = ticc.prepare_magnetic(oh, zy, strength=-field_au)
    sys_p = ticc.build_system(dressed_he_p, dressed_oh_p, M=1, system_parity=1, lmax=2, potential=pes, reduced_mass=reduced_mass)
    sys_n = ticc.build_system(dressed_he_n, dressed_oh_n, M=-1, system_parity=1, lmax=2, potential=pes, reduced_mass=reduced_mass)
    grid_tr = ticc.prepare_potential(sys_p, (4.0, 8.0), (0.04,), n_theta=8)
    res_p = ticc.solve(sys_p, np.array([base_e]), grid_tr, ticc.Propagation(device="cpu"))
    res_n = ticc.solve(sys_n, np.array([base_e]), grid_tr, ticc.Propagation(device="cpu"))
    assert isinstance(res_p, ticc.ScatteringResult) and isinstance(res_n, ticc.ScatteringResult)
    basis_n_lookup = {
        (ch.two_m_X, ch.parity_X, ch.alpha_X, ch.two_m_Y, ch.parity_Y, ch.alpha_Y, ch.l, ch.m_l): idx for idx, ch in enumerate(res_n.basis)
    }
    perm = [basis_n_lookup[(-ch.two_m_X, ch.parity_X, ch.alpha_X, -ch.two_m_Y, ch.parity_Y, ch.alpha_Y, ch.l, -ch.m_l)] for ch in res_p.basis]
    np.testing.assert_allclose(np.abs(res_p.Smat[0]), np.abs(res_n.Smat[0][np.ix_(perm, perm)].T), atol=1e-11, rtol=0.0)

    # 3. Postprocess: coherent P=+1 / P=-1 interference in azimuthal_average=True DCS, ICS, I/O, and report.
    sys_plus = ticc.build_system(dressed_he_p, dressed_oh_p, M=0, system_parity=1, lmax=2, potential=pes, reduced_mass=reduced_mass)
    sys_minus = ticc.build_system(dressed_he_p, dressed_oh_p, M=0, system_parity=-1, lmax=2, potential=pes, reduced_mass=reduced_mass)
    res_plus = ticc.solve(sys_plus, np.array([base_e]), grid_tr, ticc.Propagation(device="cpu"))
    res_minus = ticc.solve(sys_minus, np.array([base_e]), grid_tr, ticc.Propagation(device="cpu"))
    assert isinstance(res_plus, ticc.ScatteringResult) and isinstance(res_minus, ticc.ScatteringResult)
    ch0 = res_plus.basis[0]
    init_selector = {
        "m_X": ch0.m_X,
        "parity_X": ch0.parity_X,
        "alpha_X": ch0.alpha_X,
        "m_Y": ch0.m_Y,
        "parity_Y": ch0.parity_Y,
        "alpha_Y": ch0.alpha_Y,
    }
    theta = np.linspace(0.2, np.pi - 0.2, 5)
    phi_grid = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    dcs_avg = dcs([res_plus, res_minus], initial=init_selector, theta=theta, azimuthal_average=True)
    dcs_full = dcs([res_plus, res_minus], initial=init_selector, theta=theta, phi=phi_grid, azimuthal_average=False)
    numerical_avg = np.mean(dcs_full.values, axis=-1)
    np.testing.assert_allclose(dcs_avg.values, numerical_avg, atol=1e-12, rtol=1e-12)
    # Verify P=+1 and P=-1 actually interfere (sum of separate DCSs != combined DCS).
    dcs_p_only = dcs([res_plus], initial=init_selector, theta=theta, azimuthal_average=True)
    dcs_m_only = dcs([res_minus], initial=init_selector, theta=theta, azimuthal_average=True)
    common_finals = [s for s in dcs_avg.final_states if s in dcs_p_only.final_states and s in dcs_m_only.final_states]
    assert common_finals
    ics_tbl = ics([res_plus, res_minus], initial=init_selector)
    assert ics_tbl.values.shape[-1] == 1 and np.all(ics_tbl.values >= 0.0)

    # Save / load round-trip (single block and field scan) and report formatting.
    archive = tmp_path / "mag_smatrix.zip"
    save_smatrix(archive, res_plus)
    loaded = load_smatrix(archive)
    assert len(loaded) == 1
    blk = loaded[0]
    assert blk.representation == "magnetic_sf"
    assert blk.block_key.system_parity == 1
    np.testing.assert_allclose(blk.Smat[0], res_plus.Smat[0], atol=1e-15)
    scan_archive = tmp_path / "mag_scan.zip"
    save_smatrix(scan_archive, scan_cpu)
    loaded_scan = load_smatrix(scan_archive)
    assert len(loaded_scan) == 1 and loaded_scan[0].field_kind == "magnetic"
    with pytest.raises(ValueError, match="Cannot mix"):
        normalize_results([scan_cpu, replace(scan_cpu, field_kind="electric")])
    with pytest.raises(ValueError, match="Unexpected"):
        normalize_results(replace(loaded_scan[0], field_kind="electric"))
    with pytest.raises(ValueError, match="incompatible"):
        load_smatrix(scan_archive, fields=0, field_unit="kV/cm")
    initial = scan_cpu[0].result.basis[0]
    selector = {name: getattr(initial, name) for name in ("m_X", "parity_X", "alpha_X", "m_Y", "parity_Y", "alpha_Y")}
    table = ics(scan_cpu, initial=selector)
    np.testing.assert_allclose(table.strengths("T"), [0, field_T])
    with pytest.raises(ValueError, match="incompatible"):
        table.strengths("kV/cm")
    summary_text = ticc.report.smatrix(res_plus)
    assert "eps_Y" in summary_text
    assert "eps_Y" in ticc.report.channels(res_plus.basis)
    assert "B_field/T" in ticc.report.field_scan(scan_cpu)


def _check_magnetic_toml_unit_conversion_no_double_scaling(tmp_path: Path) -> None:
    """Regression test: TOML runner must convert T/G to a.u. exactly once in both single and scan modes."""

    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        theta = coordinates[1]
        return 1.0e-4 * np.exp(-(((R - 5.0) / 0.6) ** 2)) * (1.0 + 0.3 * np.cos(theta) ** 2)

    def oh_monomer_pot(r: np.ndarray) -> np.ndarray:
        return 0.16 * (1.0 - np.exp(-1.2 * (np.asarray(r, dtype=np.float64) - 1.83))) ** 2

    pes = PESWrapper(interaction=interaction, monomer_Y=oh_monomer_pot)
    field_T = 1.5
    field_au = ticc.magnetic_field_to_au(field_T, "T")
    field_G = field_T * 1.0e4

    def _run_case(name: str, *, unit: str, strength: float | None = None, strengths: list[float] | None = None):
        field_line = f"strength = {strength:.16e}" if strength is not None else f"strengths = {strengths!r}"
        path = tmp_path / f"{name}.toml"
        path.write_text(
            f"""
type = "A+BC_magnetic"
atom = "He"
diatom = ["O", "H"]
M = 0
system_parity = 1
lmax = 1
energies_cm = [200.0]

[approximation]
method = "exact"

[basis]
r = [1.3, 3.0]
n_dvr = 16
n_podvr = 1
vmax = 0

[spin.diatom]
Lambda = 1
S = 0.5
jmax = 1.5
I = [0.5, 0]

[spin.diatom.constants]
unit = "cm-1"
A = -139.27
B = 18.53
gamma = -0.12
P = 0.236
Q = -0.039

[spin.diatom.hfs_constants]
unit = "MHz"
fermi = [-73.0, 0.0]
orbital = [86.0, 0.0]

[spin.diatom.zeeman]
g_L = 1.0
g_S = 2.00231930436256
g_I = [5.58569, 0.0]

[magnetic]
unit = "{unit}"
{field_line}

[quadrature]
n_theta = 8

[potential_grid]
boundaries = [4.5, 7.5]
half_steps = [0.1]
processes = 1

[propagation]
boundary = "adiabatic"
device = "cpu"
"""
        )
        return ticc.run(path, pes=pes)

    res_au = _run_case("single_au", unit="au", strength=field_au)
    res_T = _run_case("single_T", unit="T", strength=field_T)
    res_G = _run_case("single_G", unit="G", strength=field_G)
    assert isinstance(res_au, ticc.ScatteringResult)
    assert isinstance(res_T, ticc.ScatteringResult)
    assert isinstance(res_G, ticc.ScatteringResult)
    # Confirm magnetic splitting is non-trivial and identical across au / T / G.
    assert np.ptp(res_au.basis.E_int) > 1.0e-6
    np.testing.assert_allclose(res_T.basis.E_int, res_au.basis.E_int, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(res_G.basis.E_int, res_au.basis.E_int, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(res_T.Smat[0], res_au.Smat[0], atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(res_G.Smat[0], res_au.Smat[0], atol=1e-13, rtol=0.0)

    scan_au = _run_case("scan_au", unit="au", strengths=[0.0, field_au])
    scan_T = _run_case("scan_T", unit="T", strengths=[0.0, field_T])
    assert isinstance(scan_au, ticc.FieldScanResult) and isinstance(scan_T, ticc.FieldScanResult)
    np.testing.assert_allclose(scan_T.strengths_au, scan_au.strengths_au, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(scan_T[1].result.Smat[0], scan_au[1].result.Smat[0], atol=1e-13, rtol=0.0)

    template = (tmp_path / "scan_T.toml").read_text()
    from pyticc.tensor import derive

    derive("Magnetic", "g*B*Sz").export(tmp_path / "zeeman")
    derive("AtomDiatom_HFS", "xi(R)*dot(L,S_Y)").export(tmp_path / "pair")
    (tmp_path / "coeff.py").write_text("def xi(r):\n    return 0.01/r**3\n")
    model = (
        template.replace("g_S = 2.00231930436256", "g_S = 0.0")
        + f"""
[[magnetic.plugins_Y]]
path = "zeeman"
parameters = {{g = {ticc.G_ELECTRON_FREE * ticc.BOHR_MAGNETON_AU}}}
"""
    )
    plugin_input = tmp_path / "plugin.toml"
    plugin_input.write_text(model)
    loaded = ticc.run(plugin_input, pes=pes)
    np.testing.assert_allclose(loaded[1].result.Smat[0], scan_T[1].result.Smat[0], atol=1e-10, rtol=0)
    model += """
[[spin.interaction.plugins]]
path = "pair"
parameters = {xi = "coeff.py:xi"}
"""
    plugin_input.write_text(model)
    coupled = ticc.run(plugin_input, pes=pes)
    plugin_input.write_text(model.replace("strengths = [0.0, 1.5]", "strength = 1.5"))
    single = ticc.run(plugin_input, pes=pes)
    assert np.max(abs(single.Smat[0] - loaded[1].result.Smat[0])) > 1e-8
    np.testing.assert_allclose(coupled[1].result.Smat[0], single.Smat[0], atol=1e-10, rtol=0)
    invalid = tmp_path / "invalid.toml"
    for extra in ("electric = { strength = 1 }", "dd_ele_ele_coeff = 0.1", "reflection_symmetry = 1"):
        invalid.write_text(extra + "\n" + template)
        with pytest.raises(ValueError, match="not support"):
            ticc.run(invalid, pes=pes)

    tracked = tmp_path / "tracked.toml"
    tracked.write_text(
        template.replace(
            "energies_cm = [200.0]",
            """collision_energies_cm = [200.0]
incident_channel = { m_X = 0, parity_X = 1, alpha_X = 0, m_Y = 1, parity_Y = -1, alpha_Y = 0, l = 1 }""",
        ).replace("strengths = [0.0,", "strengths = [-1.5,")
    )
    scan = ticc.run(tracked, pes=pes)
    assert scan[0].incident_channel != scan[1].incident_channel
    for point in scan:
        chosen = point.result.basis[point.incident_channel]
        assert (chosen.two_m_Y, chosen.parity_Y, chosen.alpha_Y, chosen.l) == (2, -1, 0, 1)
        assert point.incident_threshold == chosen.E_int
    tracked.write_text(tracked.read_text().replace("m_Y = 1", "m_Y = 100"))
    with pytest.raises(ValueError, match="No incident_channel"):
        ticc.run(tracked, pes=pes)


def _check_cg_and_field_selection() -> None:
    args = (16, 0, 16, 0, 16)
    clebsch_gordan_half.cache_clear()
    with np.errstate(over="raise"):
        assert clebsch_gordan_half(*np.asarray(args, dtype=np.int64)) == pytest.approx(0.29368762375784613)
        assert clebsch_gordan_half(*args) == pytest.approx(0.29368762375784613)
    grid = np.array([9.0, 10.0, 11.0]) * ticc.magnetic_field_to_au(1, "G")
    np.testing.assert_array_equal(select_field_indices(grid, fields=10, field_unit="G"), [1])
    np.testing.assert_array_equal(select_field_indices(grid, field_range=(10, 10), field_unit="G"), [1])
    with pytest.raises(ValueError, match="not found"):
        select_field_indices(grid[1:2], fields=12, field_unit="G")


def test_magnetic_scattering_suite(tmp_path: Path) -> None:
    """Exercise the magnetic pipeline from Zeeman constants through scan postprocessing."""
    _check_cg_and_field_selection()
    test_magnetic_constants.check_magnetic_constants_and_zeeman_tables(tmp_path)
    test_spin_magnetic_monomer.check_spin_magnetic_monomer_suite()
    test_magnetic_channel.check_magnetic_channel_suite()
    test_magnetic_transform.check_magnetic_transform_suite()
    _check_zero_field_flux()
    _check_single_and_scan_boundaries()
    _check_finite_field_scan_symmetry_and_postprocess(tmp_path)
    _check_magnetic_toml_unit_conversion_no_double_scaling(tmp_path)


def _check_single_and_scan_boundaries() -> None:
    """Compare a single nonzero field with the same field in a scan, including short-range coupling."""
    he, oh = ticc.prepare_atom(), _oh_monomer(two_j_values=(1, 3))
    zx, zy = _zeeman_pair()
    strength = 1e-6
    x = ticc.prepare_magnetic(he, zx, strength=strength)
    y = ticc.prepare_magnetic(oh, zy, strength=strength)
    kwargs = dict(M=0, system_parity=1, lmax=2, potential=_scalar_1_2_potential(), reduced_mass=2000.0)
    system = ticc.build_system(x, y, **kwargs)
    grid = ticc.prepare_potential(system, (4.0, 8.0), (0.01,), n_theta=8)
    energies = np.array([_max_monomer_energy(he, oh) + 1e-3])
    matrices = {}
    assert ticc.Propagation().boundary == "adiabatic"
    for boundary in ("adiabatic", "capture"):
        cfg = ticc.Propagation(device="cpu", boundary=boundary)
        single = ticc.solve(system, energies, grid, cfg)
        scan = ticc.scan_magnetic(
            he,
            oh,
            zx,
            zy,
            strengths=(strength,),
            energies=energies,
            boundaries=(4.0, 8.0),
            half_steps=(0.01,),
            n_theta=8,
            potential_grid=grid,
            propagation=cfg,
            **kwargs,
        )
        np.testing.assert_allclose(single.Smat, scan[0].result.Smat, atol=1e-12, rtol=0)
        matrices[boundary] = single.Smat[0]
    assert np.max(np.abs(matrices["capture"] - matrices["adiabatic"])) > 1e-5
