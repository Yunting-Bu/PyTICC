"""Opt-in full-CC NOH2 propagation using the downloaded ordinary B/F PES."""

import os
from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc
from pyticc.pes import load_pi_sigma_pes
from tests.hyperfine_models import h2_monomer, no_monomer

FILES = ("pot_noh2_ccsdtf12_avtzbf.dat", "pot_noh2_mrci_extrap_cc.dat")


@pytest.fixture(scope="module")
def pes_directory():
    configured = os.environ.get("PYTICC_NOH2_PES_DIR")
    if configured is None:
        pytest.skip("Set PYTICC_NOH2_PES_DIR to the downloaded NOH2 PES directory")
    directory = Path(configured)
    for name in FILES:
        assert (directory / name).is_file(), f"Missing requested PES file {directory / name}"
    return directory


def _system(directory, name, P):
    masses = ticc.element_masses_au("N", "O", "H", "H")
    return ticc.build_ScattSystem(
        no_monomer(),
        h2_monomer(),
        two_J=1,
        system_parity=P,
        potential=load_pi_sigma_pes(directory / name),
        reduced_mass=ticc.reduced_mass(sum(masses[:2]), sum(masses[2:])),
        channel=ticc.ChannelSpec(E_X_cut=ticc.energy_to_au(8.0, "cm-1"), E_Y_cut=ticc.energy_to_au(400.0, "cm-1")),
    )


def _solve(system, half_steps=(0.025, 0.075)):
    grid = ticc.prepare_potential(system, (4.5, 10.0, 40.0), half_steps, n_theta_X=8, n_theta_Y=6, n_phi=28)
    return ticc.solve(system, np.array([10.0, 130.0]) / ticc.AU2CM, grid, ticc.Propagation(device="cpu", memory_mb=64))


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("P", [-1, 1])
def test_downloaded_noh2_full_cc_scattering_is_unitary_reciprocal_and_conserves_I(pes_directory, name, P, record_property):
    system = _system(pes_directory, name, P)
    result = _solve(system)
    assert result.basis.n_channel == 114
    spins = []
    for channel in result.basis:
        nuclear = {state.two_I for state in result.basis.monomer_Y.blocks[channel.block_Y].coupled_states}
        assert len(nuclear) == 1
        spins.append(nuclear.pop())
    unitarity, reciprocity, forbidden = [], [], []
    for energy_index, S in enumerate(result.Smat):
        indices = result.open_channel_indices[energy_index]
        assert len(S) < result.basis.n_channel
        unitarity.append(float(np.max(np.abs(S.conj().T @ S - np.eye(len(S))))))
        reciprocity.append(float(np.max(np.abs(S - S.T))))
        nuclear_I = np.asarray(spins)[indices]
        if len(set(nuclear_I)) > 1:
            forbidden.append(float(np.max(np.abs(S[nuclear_I[:, None] != nuclear_I[None]]))))
        np.testing.assert_allclose(S.conj().T @ S, np.eye(len(S)), atol=2e-9, rtol=0)
        np.testing.assert_allclose(S, S.T, atol=2e-9, rtol=0)
    assert max(forbidden) == 0.0
    assert len(result.Smat[0]) < len(result.Smat[1])
    text = ticc.report.smatrix(result, energy_indices=0)
    assert "f_X" in text and "tau_X" in text and "epsilon_X" in text and "L" in text
    record_property("n_channels", result.basis.n_channel)
    record_property("open_channels", [len(S) for S in result.Smat])
    record_property("max_unitarity_error", max(unitarity))
    record_property("max_reciprocity_error", max(reciprocity))
    record_property("max_para_ortho_S", max(forbidden))
    record_property("solver_wall_seconds", result.timing.wall_seconds)


def test_downloaded_noh2_radial_step_refinement(pes_directory, record_property):
    system = _system(pes_directory, FILES[0], 1)
    baseline = _solve(system)
    finer = _solve(system, (0.0125, 0.0375))
    error = max(float(np.max(np.abs(a - b))) for a, b in zip(baseline.Smat, finer.Smat, strict=True))
    record_property("radial_refinement_max_S_error", error)
    assert error < 2e-5
