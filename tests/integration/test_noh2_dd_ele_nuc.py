"""Opt-in ordinary NOH2 PES plus analytic ele/nuc DD in the same exact CC."""

import os
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.magnetic import PROTON_G
from pyticc.pes import load_pi_sigma_pes
from tests.hyperfine_models import h2_monomer, no_monomer

FILES = ("pot_noh2_ccsdtf12_avtzbf.dat", "pot_noh2_mrci_extrap_cc.dat")


@pytest.fixture(scope="module")
def pes_directory():
    configured = os.environ.get("PYTICC_NOH2_PES_DIR")
    if configured is None:
        pytest.skip("Set PYTICC_NOH2_PES_DIR to downloaded NOH2 PES files")
    directory = Path(configured)
    for name in FILES:
        assert (directory / name).is_file(), f"Missing requested local PES: {directory / name}"
    return directory


@cache
def monomers():
    no, h2 = no_monomer(), h2_monomer()
    no = replace(no, blocks=tuple(b for b in no.blocks if b.two_f == 3))
    for old, r in ((no, 2.180284), (h2, 1.448736)):
        vib = VibPODVR(np.array([r]), np.array([0.0]), np.ones((1, 1)))
        new = replace(old, fine_structure=replace(old.fine_structure, vib=vib))
        if old is no:
            no = new
        else:
            h2 = new
    return no, h2


def system(directory, name, P, scale):
    no, h2 = monomers()
    mN, mO, mH = ticc.element_masses_au("N", "O", "H")
    # H2 has zero electronic moment, hence the reverse DD direction vanishes
    # regardless of nitrogen's nuclear g. Only proton moments are needed here.
    interaction = ticc.EleNucDD(ticc.DDMonomer((mN, mO), (0.0, 0.0)), ticc.DDMonomer((mH, mH), (PROTON_G, PROTON_G)), scale=scale)
    return ticc.build_ScattSystem(
        no,
        h2,
        two_J=1,
        system_parity=P,
        potential=load_pi_sigma_pes(directory / name),
        reduced_mass=ticc.reduced_mass(mN + mO, 2 * mH),
        channel=ticc.ChannelSpec(E_X_cut=200.0 / ticc.AU2CM, E_Y_cut=200.0 / ticc.AU2CM),
        dd_ele_nuc=interaction,
    )


@cache
def raw_grid(directory, name, step_factor):
    problem = system(directory, name, 1, 0.0)
    return ticc.prepare_potential(problem, (4.5, 10.0, 40.0), (0.025 * step_factor, 0.075 * step_factor), n_theta_X=8, n_theta_Y=6, n_phi=28)


@cache
def run_case(directory, name, P, scale, step_factor=1.0):
    problem = system(directory, name, P, scale)
    grid = raw_grid(directory, name, step_factor)
    return ticc.solve(problem, np.array([50.0, 300.0]) / ticc.AU2CM, grid, ticc.Propagation(device="cpu", memory_mb=64))


def conversion(result):
    basis = result.basis
    spins = np.array([basis.monomer_Y.blocks[c.block_Y].coupled_states[0].two_I for c in basis])
    S = result.Smat[1]
    indices = result.open_channel_indices[1]
    nuc = spins[indices]
    mask = nuc[:, None] != nuc[None]
    return S[mask]


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("P", [-1, 1])
def test_full_cc_noh2_dd_drives_conversion_with_both_no_spin_orbit_manifolds(pes_directory, name, P, record_property):
    result = run_case(pes_directory, name, P, 1.0)
    assert result.basis.n_channel == 90
    assert len(result.Smat[0]) < len(result.Smat[1]) == 90
    for S in result.Smat:
        np.testing.assert_allclose(S.conj().T @ S, np.eye(len(S)), atol=2e-11, rtol=0)
        np.testing.assert_allclose(S, S.T, atol=2e-11, rtol=0)
    amplitude = conversion(result)
    assert np.max(abs(amplitude)) > 1e-12
    record_property("n_channel", result.basis.n_channel)
    record_property("open_channels", [len(s) for s in result.Smat])
    record_property("max_para_ortho_S", float(np.max(abs(amplitude))))
    record_property("conversion_probability_sum", float(np.sum(abs(amplitude) ** 2)))
    record_property("max_unitarity_error", max(float(np.max(abs(S.conj().T @ S - np.eye(len(S))))) for S in result.Smat))
    record_property("max_reciprocity_error", max(float(np.max(abs(S - S.T))) for S in result.Smat))
    record_property("solver_wall_seconds", result.timing.wall_seconds)


def test_real_noh2_dd_zero_limit_and_weak_strength_scaling(pes_directory, record_property):
    zero = run_case(pes_directory, FILES[0], 1, 0.0)
    one = run_case(pes_directory, FILES[0], 1, 1.0)
    two = run_case(pes_directory, FILES[0], 1, 2.0)
    assert np.count_nonzero(conversion(zero)) == 0
    probability1 = float(np.sum(abs(conversion(one)) ** 2))
    probability2 = float(np.sum(abs(conversion(two)) ** 2))
    np.testing.assert_allclose(probability2 / probability1, 4.0, rtol=1e-3)
    record_property("zero_dd_conversion_amplitude", 0.0)
    record_property("double_strength_probability_ratio", probability2 / probability1)


def test_real_noh2_dd_amplitude_converges_with_radial_step(pes_directory, record_property):
    base = run_case(pes_directory, FILES[0], 1, 1.0)
    fine = run_case(pes_directory, FILES[0], 1, 1.0, 0.5)
    amplitude, reference = conversion(base), conversion(fine)
    relative = float(np.max(abs(amplitude - reference)) / np.max(abs(reference)))
    assert relative < 1e-4
    record_property("relative_conversion_S_step_error", relative)
    record_property("max_full_S_step_error", float(np.max(abs(base.Smat[1] - fine.Smat[1]))))
