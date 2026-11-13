from dataclasses import replace

import jax
import numpy as np
import pytest

import pyticc as ticc
from pyticc.magnetic import DDMonomer, EleNucDD
from pyticc.matrix.interaction import fs_diatom_diatom_spin as old_dd
from pyticc.matrix.interaction.dd_ele_nuc import prepare
from pyticc.scattering.energy_transfer import hyperfine_diatom_diatom as model
from tests.hyperfine_models import h2_monomer
from tests.unit.test_dd_ele_nuc import config, open_monomer, sigma_monomer


def system(scale=None):
    return ticc.build_ScattSystem(
        sigma_monomer(),
        h2_monomer(),
        two_J=1,
        system_parity=1,
        potential=ticc.PESWrapper(interaction=lambda R, q: np.zeros(q.shape[1])),
        reduced_mass=3000.0,
        dd_ele_nuc=None if scale is None else replace(config(), scale=scale),
    )


def test_canonical_ele_ele_coefficient_and_legacy_alias_are_equivalent():
    monomer = sigma_monomer().fine_structure
    pes = ticc.PESWrapper(interaction=lambda R, q: np.zeros(q.shape[1]))
    old = ticc.build_ScattSystem(monomer, monomer, two_J=0, system_parity=1, potential=pes, reduced_mass=2.0, magnetic_dipole_coefficient=0.001)
    new = ticc.build_ScattSystem(monomer, monomer, two_J=0, system_parity=1, potential=pes, reduced_mass=2.0, dd_ele_ele_coeff=0.001)
    assert old.dd_ele_ele_coeff == new.dd_ele_ele_coeff == old.magnetic_dipole_coefficient == new.magnetic_dipole_coefficient == 0.001
    from pyticc.scattering.energy_transfer.fine_structure_diatom_diatom import build_hamiltonian

    np.testing.assert_array_equal(
        build_hamiltonian(old, n_theta_X=3, n_theta_Y=3, n_phi=4).V(5.0), build_hamiltonian(new, n_theta_X=3, n_theta_Y=3, n_phi=4).V(5.0)
    )
    assert old_dd.magnetic_dipole_matrix is old_dd.dd_ele_ele_matrix
    with pytest.raises(ValueError, match="Conflicting"):
        ticc.build_ScattSystem(
            monomer, monomer, two_J=0, system_parity=1, potential=pes, reduced_mass=2.0, dd_ele_ele_coeff=0.002, magnetic_dipole_coefficient=0.001
        )
    with pytest.raises(ValueError, match="HFS"):
        ticc.build_ScattSystem(monomer, monomer, two_J=0, system_parity=1, potential=pes, reduced_mass=2.0, dd_ele_nuc=config())


def test_dd_is_added_to_host_and_device_hamiltonians_independently_of_pes_grid():
    enabled = system(1.0)
    disabled = replace(enabled, dd_ele_nuc=None)
    kwargs = dict(n_theta_X=3, n_theta_Y=3, n_phi=4)
    raw = ticc.prepare_potential(enabled, (4.5, 5.0), (0.05,), **kwargs)
    ham = model.build_hamiltonian(enabled, potential_grid=raw)
    base = model.build_hamiltonian(disabled, potential_grid=raw)
    radial = raw.radial_points[:3]
    dd = prepare(enabled.basis, enabled.dd_ele_nuc)
    np.testing.assert_allclose(ham.V(radial) - base.V(radial), dd.evaluate(radial), atol=2e-25, rtol=2e-14)
    indices = ((len(enabled.basis) - 1, 0, 2),)
    expected = ham.V(radial)[:, indices[0]][:, :, indices[0]]
    np.testing.assert_allclose(ham.block_interaction(radial, indices)[0], expected, atol=2e-25, rtol=2e-14)
    np.testing.assert_allclose(ham.device_block_interaction(radial, indices, jax.devices("cpu")[0])[0], expected, atol=2e-25, rtol=2e-14)
    direct = model.build_hamiltonian(enabled, **kwargs)
    np.testing.assert_allclose(direct.V(radial), ham.V(radial), atol=2e-25, rtol=2e-14)
    bad = replace(enabled, dd_ele_nuc=replace(enabled.dd_ele_nuc, monomer_Y=DDMonomer((1.0, 1.0), (1.0, 1.0))))
    # Still a valid interaction; the raw PES is independent of nuclear moments.
    model.build_hamiltonian(bad, potential_grid=raw)


def test_full_cc_dd_opens_para_ortho_channels_and_has_weak_coupling_square_scaling(record_property):
    results = []
    for scale in (None, 0.0, 1.0, 2.0):
        problem = system(scale)
        raw = ticc.prepare_potential(problem, (1.5, 6.0, 20.0), (0.015, 0.05), n_theta_X=3, n_theta_Y=3, n_phi=4)
        results.append(ticc.solve(problem, np.array([50.0, 300.0]) / ticc.AU2CM, raw, ticc.Propagation(device="cpu", memory_mb=16)))
    for a, b in zip(results[0].Smat, results[1].Smat, strict=True):
        np.testing.assert_array_equal(a, b)
    basis = results[0].basis
    spin = np.array([basis.monomer_Y.blocks[c.block_Y].coupled_states[0].two_I for c in basis])
    probabilities = []
    for k, result in enumerate(results):
        S = result.Smat[1]
        Iopen = spin[result.open_channel_indices[1]]
        cross = Iopen[:, None] != Iopen[None]
        np.testing.assert_allclose(S.conj().T @ S, np.eye(len(S)), atol=2e-12, rtol=0)
        np.testing.assert_allclose(S, S.T, atol=2e-12, rtol=0)
        probability = float(np.sum(abs(S[cross]) ** 2))
        probabilities.append(probability)
        if k < 2:
            assert probability == 0.0
        else:
            assert probability > 1e-20
        assert set(spin[result.open_channel_indices[0]]) == {0}
    np.testing.assert_allclose(probabilities[3] / probabilities[2], 4.0, rtol=2e-4)
    record_property("physical_dd_conversion_probability_sum", probabilities[2])
    record_property("double_strength_probability_ratio", probabilities[3] / probabilities[2])


def test_hamiltonian_rejects_point_geometry_outside_domain_before_propagation():
    problem = system(1.0)
    grid = ticc.prepare_potential(problem, (0.6, 1.0), (0.1,), n_theta_X=3, n_theta_Y=3, n_phi=4)
    with pytest.raises(ValueError, match="R>"):
        model.build_hamiltonian(problem, potential_grid=grid)


@pytest.mark.parametrize("eta", [-1, 1])
def test_dd_exchange_hamiltonian_uses_complete_source_projection(eta):
    monomer = open_monomer()
    magnetic = DDMonomer((1.0, 3.0), (1.7, 0.0))
    problem = ticc.build_ScattSystem(
        monomer,
        monomer,
        two_J=2,
        system_parity=1,
        molecule_exchange=eta,
        potential=ticc.PESWrapper(interaction=lambda R, q: np.zeros(q.shape[1])),
        reduced_mass=2.0,
        dd_ele_nuc=EleNucDD(magnetic, magnetic),
    )
    grid = ticc.prepare_potential(problem, (3.0, 4.0), (0.1,), n_theta_X=3, n_theta_Y=3, n_phi=4)
    ham = model.build_hamiltonian(problem, potential_grid=grid)
    np.testing.assert_allclose(ham.V(3.0), prepare(problem.basis, problem.dd_ele_nuc).evaluate(3.0), atol=2e-25, rtol=2e-14)
    bad = replace(problem, dd_ele_nuc=replace(problem.dd_ele_nuc, monomer_Y=replace(magnetic, ele_g_spin=1.9)))
    with pytest.raises(ValueError, match="identical DDMonomer"):
        model.build_hamiltonian(bad, potential_grid=grid)
