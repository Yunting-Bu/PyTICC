from dataclasses import replace

import jax
import numpy as np
import pytest

from pyticc.basis.podvr import VibPODVR
from pyticc.fine_structure import FSConstants, build_fs_monomer_basis
from pyticc.hyperfine_structure import HFSConstants, NuclearSpinSpec, build_hfs_diatom_diatom_channels, build_hfs_monomer_basis
from pyticc.magnetic import DD_ELE_NUC_COEFF, PROTON_G, DDMonomer, EleNucDD
from pyticc.matrix.interaction.dd_ele_nuc import prepare
from pyticc.matrix.interaction.dd_ele_nuc_angular import MonomerFactors
from tests.dd_reference import direct_matrix
from tests.hyperfine_models import h2_monomer, no_monomer


def sigma_monomer():
    vib = VibPODVR(np.array([1.7]), np.array([0.0]), np.ones((1, 1)))
    fs = build_fs_monomer_basis(vib, (1,), 0, 1, FSConstants(B=0.001))
    fs = replace(fs, blocks=tuple(b for b in fs.blocks if b.parity == 1))
    return build_hfs_monomer_basis(fs, NuclearSpinSpec((0, 0)), HFSConstants())


def config():
    return EleNucDD(DDMonomer((14.0, 16.0), (0.0, 0.0)), DDMonomer((1.0, 1.0), (PROTON_G, PROTON_G)))


def test_source_electronic_moment_is_full_spin_operator_not_diagonal_average():
    monomer = sigma_monomer()
    factor = MonomerFactors(monomer, DDMonomer((1.0, 1.0), (0.0, 0.0), ele_g_spin=2))
    assert len(monomer.blocks) == 1
    np.testing.assert_allclose(factor.ele(0, 0, 1, 0, 0, 1, 0), -1.0, atol=1e-15)
    np.testing.assert_allclose(factor.ele(0, 0, 1, 0, 0, -1, 1), np.sqrt(2), atol=1e-15)


@pytest.mark.parametrize("P", [-1, 1])
def test_analytic_full_channel_matrix_matches_independent_cartesian_integration(P):
    basis = build_hfs_diatom_diatom_channels(sigma_monomer(), h2_monomer(), 1, P)
    interaction = config()
    prepared = prepare(basis, interaction)
    indices = tuple(range(len(basis)))
    expected = direct_matrix(basis, interaction, 4.5, indices)
    actual = prepared.evaluate(4.5)
    np.testing.assert_allclose(actual, expected, atol=2e-23, rtol=2e-11)
    assert np.max(abs(actual)) > 1e-12
    spins = np.array([basis.monomer_Y.blocks[c.block_Y].coupled_states[0].two_I for c in basis])
    assert np.max(abs(actual[spins[:, None] != spins[None]])) > 1e-12
    device = prepared.evaluate_device(np.array([4.5, 10.0]), jax.devices("cpu")[0])
    np.testing.assert_allclose(device, prepared.evaluate(np.array([4.5, 10.0])), atol=2e-25, rtol=2e-15)
    np.testing.assert_allclose(actual, actual.T, atol=0, rtol=0)


def test_no_orbital_and_spin_transition_moments_match_cartesian_reference():
    no = no_monomer(3)
    no = replace(no, blocks=tuple(b for b in no.blocks if b.two_f == 3))
    basis = build_hfs_diatom_diatom_channels(no, h2_monomer(), 1, 1)
    prepared = prepare(basis, config())
    full = prepared.evaluate(6.5)
    upper = np.array([no.blocks[c.block_X].energies[c.tau_X] - no.energy_zero > 0.0004 for c in basis])
    spins = np.array([basis.monomer_Y.blocks[c.block_Y].coupled_states[0].two_I for c in basis])
    conversion = spins[:, None] != spins[None]
    masks = (
        conversion & ~upper[:, None] & ~upper[None],
        conversion & upper[:, None] & upper[None],
        conversion & (upper[:, None] != upper[None]),
    )
    selected = set()
    for mask in masks:
        pair = np.unravel_index(np.argmax(np.where(mask, abs(full), 0.0)), full.shape)
        assert abs(full[pair]) > 1e-15
        selected.update(int(i) for i in pair)
    indices = tuple(sorted(selected))
    actual = prepared.evaluate(6.5, indices)
    expected = direct_matrix(basis, config(), 6.5, indices, ntheta=14, nphi=28)
    np.testing.assert_allclose(actual, expected, atol=4e-24, rtol=5e-11)


def test_conversion_leading_R4_is_exact_and_symmetric_terms_are_retained():
    basis = build_hfs_diatom_diatom_channels(sigma_monomer(), h2_monomer(), 1, 1)
    prepared = prepare(basis, config())
    spins = np.array([basis.monomer_Y.blocks[c.block_Y].coupled_states[0].two_I for c in basis])
    cross = spins[:, None] != spins[None]
    assert np.count_nonzero(prepared.coefficients[0][cross]) == 0
    assert np.max(abs(prepared.coefficients[1][cross])) > 0
    assert np.max(abs(prepared.coefficients[0])) > 0
    R = np.array([1e3, 2e3])
    values = prepared.evaluate(R)
    ratio = values[0][cross] / np.where(values[1][cross] != 0, values[1][cross], 1.0)
    significant = abs(prepared.coefficients[1][cross]) > 1e-15
    np.testing.assert_allclose(ratio[significant], 16.0, rtol=2e-5)


def test_domain_parameters_and_zero_coupling():
    with pytest.raises(ValueError):
        DDMonomer((0.0, 1.0), (1.0, 1.0))
    basis = build_hfs_diatom_diatom_channels(sigma_monomer(), h2_monomer(), 1, 1)
    interaction = config()
    with pytest.raises(ValueError, match="Equivalent nuclei"):
        prepare(basis, replace(interaction, monomer_Y=DDMonomer((1.0, 2.0), (1.0, 1.0))))
    zero = prepare(basis, replace(interaction, scale=0.0))
    np.testing.assert_array_equal(zero.evaluate(5.0), 0.0)
    prepared = prepare(basis, interaction)
    with pytest.raises(ValueError, match="R>"):
        prepared.evaluate(0.7)
    assert 7e-9 < DD_ELE_NUC_COEFF < 8e-9


def open_monomer(nv=1):
    nodes = np.linspace(1.3, 1.8, nv)
    wf = np.ones((1, 1)) if nv == 1 else np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    vib = VibPODVR(nodes, np.arange(nv) * 0.01, wf)
    fs = build_fs_monomer_basis(vib, (1,), 0, 1, FSConstants(B=0.001))
    return build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 0)), HFSConstants())


@pytest.mark.parametrize("P", [-1, 1])
def test_both_directions_and_unequal_site_masses_match_cartesian_integration(P):
    monomer = open_monomer()
    model = DDMonomer((1.0, 3.0), (1.7, 0.0))
    interaction = EleNucDD(model, model)
    basis = build_hfs_diatom_diatom_channels(monomer, monomer, 2, P)
    prepared = prepare(basis, interaction)
    indices = tuple(range(len(basis)))
    expected = direct_matrix(basis, interaction, 4.5, indices)
    np.testing.assert_allclose(prepared.evaluate(4.5), expected, atol=4e-24, rtol=4e-11)


@pytest.mark.parametrize("eta", [-1, 1])
def test_complete_molecule_exchange_matches_projection_of_labeled_dd(eta):
    monomer = open_monomer()
    model = DDMonomer((1.0, 3.0), (1.7, 0.0))
    interaction = EleNucDD(model, model)
    full = build_hfs_diatom_diatom_channels(monomer, monomer, 2, 1)
    basis = build_hfs_diatom_diatom_channels(monomer, monomer, 2, 1, molecule_exchange=eta)
    T = np.zeros((len(full), len(basis)))
    for col, (positions, weights) in enumerate(zip(basis.exchange.source_indices, basis.exchange.coefficients, strict=True)):
        np.add.at(T[:, col], positions, weights)
    expected = T.T @ prepare(full, interaction).evaluate(5.0) @ T
    np.testing.assert_allclose(prepare(basis, interaction).evaluate(5.0), expected, atol=3e-25, rtol=2e-14)
    with pytest.raises(ValueError, match="identical DDMonomer"):
        prepare(basis, replace(interaction, monomer_Y=replace(model, ele_g_spin=1.9)))


def test_full_podvr_vibrational_matrix_is_retained_in_dd():
    monomer = open_monomer(2)
    model = DDMonomer((1.0, 3.0), (1.7, 0.0))
    interaction = EleNucDD(model, model)
    basis = build_hfs_diatom_diatom_channels(monomer, monomer, 0, 1)
    prepared = prepare(basis, interaction)
    # A nonzero vibrational off-diagonal matrix needs a nonconstant site geometry.
    different = []
    for i, bra in enumerate(basis):
        for j, ket in enumerate(basis):
            bvp = (monomer.blocks[bra.block_X].v, monomer.blocks[bra.block_Y].v)
            bvk = (monomer.blocks[ket.block_X].v, monomer.blocks[ket.block_Y].v)
            if bvp != bvk and abs(prepared.evaluate(5.0)[i, j]) > 1e-15:
                different = [i, j]
                break
        if different:
            break
    assert different
    expected = direct_matrix(basis, interaction, 5.0, tuple(different))
    np.testing.assert_allclose(prepared.evaluate(5.0, different), expected, atol=3e-24, rtol=4e-11)
