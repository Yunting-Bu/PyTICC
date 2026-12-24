"""Tests for fixed-(M, P, eta_ex) magnetic-field hyperfine SF channels."""

from math import inf

import numpy as np
import pytest

import pyticc as ticc
from pyticc.basis.podvr import VibPODVR
from pyticc.spin.diatom import FSConstants, build_diatom_fs_basis
from pyticc.spin.monomer import build_spin_monomer, prepare_atom, prepare_structureless_atom
from pyticc.spin.nuclear import NuclearSpinSpec


def _oh_spin_monomer(two_j_values: tuple[int, ...] = (1, 3, 5, 7)) -> ticc.Monomer:
    grid = 1.8
    mass = 1000.0
    vib = VibPODVR(np.array([grid]), np.array([0.0]), np.ones((1, 1)))
    b_rot = 1.0 / (2.0 * mass * grid**2)
    constants = FSConstants(
        A=-139.27 * ticc.CM2AU,
        B=b_rot,
        gamma=-0.12 * ticc.CM2AU,
        P=0.236 * ticc.CM2AU,
        Q=-0.039 * ticc.CM2AU,
    )
    fs = build_diatom_fs_basis(vib, two_j_values, 2, 1, constants)
    return build_spin_monomer(fs, nuclear=NuclearSpinSpec((0.5, 0.0)), hfs_constants=None)


def _dressed(monomer: ticc.Monomer, constants, strength: float) -> ticc.Magnetic:
    return ticc.prepare_magnetic(monomer, constants, strength=strength)


def _he_oh_basis(lmax: int) -> ticc.MagneticChannelBasis:
    mon = _oh_spin_monomer()
    he = prepare_structureless_atom()
    dressed_he = _dressed(he, ticc.AtomZeemanConstants(), 1.0e-4)
    dressed_oh = _dressed(mon, ticc.DiatomZeemanConstants(), 1.0e-4)
    return ticc.spin.build_magnetic_channels(dressed_he, dressed_oh, two_M=0, system_parity=1, lmax=lmax)


def _check_exact_he_oh_channel_counts_match_benchmark_table() -> None:
    basis = _he_oh_basis(10)
    assert type(basis.monomer_X) is type(basis.monomer_Y) is ticc.Magnetic
    assert basis.monomer_X.is_atom and basis.monomer_Y.is_diatom
    assert type(basis) is ticc.MagneticChannelBasis
    assert type(basis[0]) is ticc.MagneticChannel
    assert basis.n_channel == 718
    per_l = [sum(1 for ch in basis if ch.l == ell) for ell in range(11)]
    assert per_l == [14, 40, 60, 72, 76, 76, 76, 76, 76, 76, 76]
    assert basis.is_atom_diatom
    assert basis.two_M == 0 and basis.system_parity == 1
    assert basis.molecule_exchange == 0
    for channel in basis:
        assert channel.two_m_X + channel.two_m_Y + 2 * channel.m_l == basis.two_M
        assert channel.parity_X * channel.parity_Y * (-1) ** channel.l == basis.system_parity
        assert abs(channel.m_l) <= channel.l <= basis.lmax
    assert np.all(np.diff(basis.E_int) >= -1.0e-15)


def _check_exact_oh_oh_exchange_channel_count_matches_benchmark_table() -> None:
    mon = _oh_spin_monomer((1, 3))
    assert sum(len(block.energies) for block in mon.blocks) == 12
    constants = ticc.DiatomZeemanConstants()
    dressed = _dressed(mon, constants, 1.0e-4)
    unadapted = ticc.spin.build_magnetic_channels(dressed, dressed, two_M=0, system_parity=1, lmax=4)
    assert unadapted.n_channel == 2984
    adapted = ticc.spin.build_magnetic_channels(dressed, dressed, two_M=0, system_parity=1, lmax=4, molecule_exchange=1)
    assert adapted.n_channel == 1534
    per_l = [sum(1 for ch in adapted if ch.l == ell) for ell in range(5)]
    assert per_l == [100, 254, 368, 392, 420]
    assert adapted.molecule_exchange == 1
    matrix = adapted.adaptation_matrix()
    assert matrix is not None
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(adapted.n_channel), atol=1e-14, rtol=0.0)
    assert adapted.exchange is not None
    row_squares = np.sum(matrix**2, axis=0)
    np.testing.assert_allclose(row_squares, np.ones(adapted.n_channel), atol=1e-14, rtol=0.0)
    for eta in (-1, 1):
        exchange_basis = ticc.spin.build_magnetic_channels(dressed, dressed, two_M=0, system_parity=1, lmax=2, molecule_exchange=eta)
        q = exchange_basis.adaptation_matrix()
        assert q is not None
        np.testing.assert_allclose(q.T @ q, np.eye(exchange_basis.n_channel), atol=1e-14, rtol=0.0)
        for channel in exchange_basis:
            assert channel.parity_X * channel.parity_Y * (-1) ** channel.l == 1


def _check_rb_oh_and_heteronuclear_oh_oh_channels_and_cutoffs() -> None:
    oh = _oh_spin_monomer((1, 3))
    rb = prepare_atom(
        two_L=0,
        two_S=1,
        atom_parity=1,
        two_j_levels=(1,),
        level_energies=0.0,
        unit="au",
        nuclear=NuclearSpinSpec((1.5,)),
        hfs_constants=ticc.AtomHFSConstants(fermi=0.01),
        energy_zero=0.0,
    )
    rb_dressed = _dressed(rb, ticc.AtomZeemanConstants(g_I=1.834), 1.0e-4)
    oh_dressed = _dressed(oh, ticc.DiatomZeemanConstants(), 1.0e-4)
    rb_oh = ticc.spin.build_magnetic_channels(rb_dressed, oh_dressed, two_M=0, system_parity=1, lmax=1)
    assert rb_oh.n_channel > 0
    assert all(ch.parity_X * ch.parity_Y * (-1) ** ch.l == 1 for ch in rb_oh)

    # Heteronuclear 2+2 channels and cutoff ordering.
    other = _oh_spin_monomer((1, 3))
    # Shift monomer energy zero to create distinguishable prep.
    dressed_other = ticc.prepare_magnetic(other, ticc.DiatomZeemanConstants(), strength=1.0e-4)
    hetero = ticc.spin.build_magnetic_channels(oh_dressed, dressed_other, two_M=0, system_parity=1, lmax=1)
    assert hetero.n_channel > 0
    with pytest.raises(ValueError, match="same field-dressed monomer"):
        ticc.spin.build_magnetic_channels(oh_dressed, dressed_other, two_M=0, system_parity=1, lmax=1, molecule_exchange=1)
    with pytest.raises(ValueError):
        ticc.spin.build_magnetic_channels(rb_dressed, oh_dressed, two_M=0, system_parity=1, lmax=1, molecule_exchange=1)
    with pytest.raises(ValueError):
        ticc.spin.build_magnetic_channels(oh_dressed, oh_dressed, two_M=0, system_parity=0, lmax=1)

    thresholds = np.sort(oh_dressed.relative_energies(0, 1))
    cutoff = float(thresholds[1])
    cut = ticc.spin.build_magnetic_channels(oh_dressed, dressed_other, two_M=0, system_parity=1, lmax=1, E_X_cut=cutoff)
    assert cut.n_channel < hetero.n_channel
    assert np.all(np.diff(cut.E_int) >= -1.0e-15)
    empty = ticc.spin.build_magnetic_channels(oh_dressed, dressed_other, two_M=0, system_parity=1, lmax=1, E_X_cut=-inf, E_Y_cut=-inf)
    assert empty.n_channel == 0
    assert empty.E_int.shape == (0,)
    assert empty.open_closed(np.array([0.0])).n_open.shape == (1,)

    # Empty exchange block remains a valid orthonormal zero-column basis.
    empty_exchange = ticc.spin.build_magnetic_channels(
        oh_dressed, oh_dressed, two_M=0, system_parity=1, lmax=1, E_X_cut=-inf, E_Y_cut=-inf, molecule_exchange=1
    )
    assert empty_exchange.n_channel == 0
    q = empty_exchange.adaptation_matrix()
    assert q is not None and q.shape == (0, 0)


def check_magnetic_channel_suite() -> None:
    _check_exact_he_oh_channel_counts_match_benchmark_table()
    _check_exact_oh_oh_exchange_channel_count_matches_benchmark_table()
    _check_rb_oh_and_heteronuclear_oh_oh_channels_and_cutoffs()
