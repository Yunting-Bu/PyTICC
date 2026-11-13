from dataclasses import replace

import numpy as np
import pytest

from pyticc.basis.podvr import VibPODVR
from pyticc.fine_structure import FSConstants, build_fs_monomer_basis
from pyticc.hyperfine_structure import (
    HFSConstants,
    HFSMonomerBasis,
    NuclearSpinSpec,
    adapt_hfs_molecule_exchange,
    build_hfs_diatom_diatom_channels,
    build_hfs_monomer_basis,
)


def _monomer(two_f: int) -> HFSMonomerBasis:
    vib = VibPODVR(np.array([1.4, 1.6]), np.array([0.0, 0.01]), np.eye(2))
    fs = build_fs_monomer_basis(vib, (0,), 0, 0, FSConstants())
    return build_hfs_monomer_basis(fs, NuclearSpinSpec((two_f, 0)), HFSConstants())


@pytest.mark.parametrize(("two_f", "two_J"), [(1, 0), (1, 2), (2, 0), (2, 4)])
@pytest.mark.parametrize("P", [-1, 1])
def test_exchange_adaptation_matches_independent_sf_phase_and_orthogonal_projectors(two_f: int, two_J: int, P: int) -> None:
    monomer = _monomer(two_f)
    full = build_hfs_diatom_diatom_channels(monomer, monomer, two_J, P)
    lookup = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_f12, c.two_K): i for i, c in enumerate(full)}
    permutation = np.zeros((len(full), len(full)))
    for column, channel in enumerate(full):
        partner = lookup[(channel.block_Y, channel.tau_Y, channel.block_X, channel.tau_X, channel.two_f12, channel.two_K)]
        possible = [ell for ell in range(abs(two_J - channel.two_f12) // 2, (two_J + channel.two_f12) // 2 + 1) if (-1) ** ell == P]
        phases = {(-1) ** ((2 * two_f - channel.two_f12) // 2 + ell) for ell in possible}
        assert len(phases) == 1
        permutation[partner, column] = phases.pop()
    np.testing.assert_array_equal(permutation @ permutation, np.eye(len(full)))
    projectors = []
    for eta in (-1, 1):
        adapted = build_hfs_diatom_diatom_channels(monomer, monomer, two_J, P, molecule_exchange=eta)
        assert adapted.exchange is not None and adapted.molecule_exchange == eta
        T = np.zeros((len(full), len(adapted)))
        for column, (positions, coefficients) in enumerate(zip(adapted.exchange.source_indices, adapted.exchange.coefficients, strict=True)):
            for index, coefficient in zip(positions, coefficients, strict=True):
                T[index, column] += coefficient
        np.testing.assert_allclose(T.T @ T, np.eye(len(adapted)), atol=2e-15)
        np.testing.assert_allclose(permutation @ T, eta * T, atol=2e-15)
        projectors.append(T @ T.T)
        for c in adapted:
            assert (c.block_X, c.tau_X) <= (c.block_Y, c.tau_Y)
        for array in (adapted.exchange.source_indices, adapted.exchange.coefficients, adapted.exchange.permutation, adapted.exchange.phases):
            assert not array.flags.writeable
    np.testing.assert_allclose(sum(projectors), np.eye(len(full)), atol=2e-15)
    np.testing.assert_allclose(projectors[0] @ projectors[1], 0.0, atol=2e-15)


def test_exactly_degenerate_hyperfine_levels_remain_distinct_exchange_states() -> None:
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    fs = build_fs_monomer_basis(vib, (1,), 0, 1, FSConstants())
    monomer = build_hfs_monomer_basis(fs, NuclearSpinSpec((1, 1)), HFSConstants(), two_f_values=(1,))
    monomer = replace(monomer, blocks=tuple(block for block in monomer.blocks if block.parity == 1))
    assert len(monomer.blocks) == 1 and len(monomer.blocks[0].energies) == 2
    np.testing.assert_array_equal(monomer.blocks[0].energies, 0.0)
    basis = build_hfs_diatom_diatom_channels(monomer, monomer, 0, 1, molecule_exchange=-1)
    assert len(basis) == 3
    assert {(c.tau_X, c.tau_Y) for c in basis} == {(0, 0), (0, 1), (1, 1)}


def test_exchange_rejects_nonidentical_monomers_and_nonclosed_selections() -> None:
    monomer = _monomer(1)
    with pytest.raises(ValueError, match="same HFS monomer"):
        build_hfs_diatom_diatom_channels(monomer, _monomer(1), 0, 1, molecule_exchange=-1)
    with pytest.raises(ValueError, match="exchange-closed"):
        build_hfs_diatom_diatom_channels(monomer, monomer, 0, 1, E_X_cut=0.0, E_Y_cut=np.inf, molecule_exchange=-1)
    full = build_hfs_diatom_diatom_channels(monomer, monomer, 0, 1)
    source = tuple(c for c in full if (c.block_X, c.tau_X) <= (c.block_Y, c.tau_Y))
    with pytest.raises(ValueError, match="closed under"):
        adapt_hfs_molecule_exchange(replace(full, channels=source), -1)
    with pytest.raises(ValueError, match="unique"):
        adapt_hfs_molecule_exchange(replace(full, channels=full.channels + full.channels[:1]), -1)
    adapted = adapt_hfs_molecule_exchange(full, -1)
    with pytest.raises(ValueError, match="already"):
        adapt_hfs_molecule_exchange(adapted, -1)


def test_exchange_can_produce_empty_blocks_without_singular_normalization() -> None:
    single = _monomer(1)
    single = replace(single, blocks=single.blocks[:1])
    forbidden = build_hfs_diatom_diatom_channels(single, single, 0, 1, molecule_exchange=1)
    assert len(forbidden) == 0 and forbidden.exchange is not None
    assert forbidden.exchange.source_indices.shape == forbidden.exchange.coefficients.shape == (0, 2)
