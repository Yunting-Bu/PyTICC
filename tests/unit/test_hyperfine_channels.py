from collections import defaultdict
from functools import cache
from math import sqrt

import numpy as np
import pytest
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

from pyticc import report
from pyticc.basis.podvr import VibPODVR
from pyticc.constants import AU2KHZ
from pyticc.fine_structure import FSConstants, build_fs_diatom_diatom_channels, build_fs_monomer_basis
from pyticc.hyperfine_structure import HFSConstants, HFSMonomerBasis, NuclearSpinSpec, build_hfs_diatom_diatom_channels, build_hfs_monomer_basis
from tests.hyperfine_models import h2_monomer, no_monomer


def _one_f(two_f: int, parity: int = 1, energies: tuple[float, ...] = (0.0,), zero: float | None = None) -> HFSMonomerBasis:
    n = len(energies)
    vib = VibPODVR(np.linspace(1.4, 1.8, n), np.array(energies), np.eye(n))
    fs = build_fs_monomer_basis(vib, (0,), 0, 0, FSConstants(), reflection_parity=parity, energy_zero=zero)
    return build_hfs_monomer_basis(fs, NuclearSpinSpec((two_f, 0)), HFSConstants())


@cache
def _sf_coefficient(two_J: int, two_f12: int, two_K: int, ell: int) -> float:
    return sqrt((2 * ell + 1) / (two_J + 1)) * float(
        clebsch_gordan(Rational(two_f12, 2), ell, Rational(two_J, 2), Rational(two_K, 2), 0, Rational(two_K, 2))
    )


@pytest.mark.parametrize(
    ("two_fx", "two_fy", "two_J"),
    [(0, 0, 0), (0, 0, 2), (1, 0, 1), (1, 0, 3), (1, 1, 0), (1, 1, 2), (2, 2, 0), (2, 2, 4), (3, 2, 1), (3, 2, 3), (2, 3, 7), (4, 4, 8)],
)
@pytest.mark.parametrize(("epsilon_x", "epsilon_y"), [(1, 1), (1, -1)])
@pytest.mark.parametrize("P", [-1, 1])
def test_bf_channels_span_exactly_the_independent_sf_parity_space(
    two_fx: int, two_fy: int, two_J: int, epsilon_x: int, epsilon_y: int, P: int
) -> None:
    left, right = _one_f(two_fx, epsilon_x), _one_f(two_fy, epsilon_y)
    basis = build_hfs_diatom_diatom_channels(left, right, two_J, P)
    ladders = defaultdict(list)
    for index, channel in enumerate(basis):
        ladders[channel.two_f12].append(index)
    expected_size = 0
    for two_f12 in range(abs(two_fx - two_fy), two_fx + two_fy + 1, 2):
        if (two_f12 + two_J) % 2:
            assert two_f12 not in ladders
            continue
        all_ell = range(abs(two_J - two_f12) // 2, (two_J + two_f12) // 2 + 1)
        allowed = [ell for ell in all_ell if epsilon_x * epsilon_y * (-1) ** ell == P]
        forbidden = [ell for ell in all_ell if ell not in allowed]
        indices = ladders[two_f12]
        assert len(indices) == len(allowed)
        expected_size += len(allowed)
        transform = np.zeros((len(allowed), len(indices)))
        for column, index in enumerate(indices):
            components = basis.signed_K_components(index)
            assert sum(weight**2 for _, weight in components) == pytest.approx(1.0)
            for row, ell in enumerate(allowed):
                transform[row, column] = sum(weight * _sf_coefficient(two_J, two_f12, two_K, ell) for two_K, weight in components)
            for ell in forbidden:
                assert abs(sum(weight * _sf_coefficient(two_J, two_f12, two_K, ell) for two_K, weight in components)) < 2e-14
        np.testing.assert_allclose(transform.T @ transform, np.eye(len(indices)), atol=2e-14)
        np.testing.assert_allclose(transform @ transform.T, np.eye(len(allowed)), atol=2e-14)
    assert basis.n_channel == expected_size


@pytest.mark.parametrize("P", [-1, 1])
@pytest.mark.parametrize("two_J", [1, 3, 7])
def test_zero_nuclear_spin_limit_recovers_existing_fs_channels(P: int, two_J: int) -> None:
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    fs_x = build_fs_monomer_basis(vib, (1, 3, 5), 2, 1, FSConstants(A=0.01, B=0.001, P=1e-6))
    fs_y = build_fs_monomer_basis(vib, (0, 2, 4), 0, 0, FSConstants(B=0.002))
    left = build_hfs_monomer_basis(fs_x, NuclearSpinSpec((0, 0)), HFSConstants())
    right = build_hfs_monomer_basis(fs_y, NuclearSpinSpec((0, 0)), HFSConstants())
    hfs = build_hfs_diatom_diatom_channels(left, right, two_J, P)
    fs = build_fs_diatom_diatom_channels(fs_x, fs_y, two_J, P)
    old = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_j12, c.two_K): c.E_int for c in fs}
    new = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_f12, c.two_K): c.E_int for c in hfs}
    assert old.keys() == new.keys()
    np.testing.assert_allclose(list(old.values()), [new[key] for key in old], rtol=2e-15, atol=2e-17)


def test_cutoffs_thresholds_and_open_channels_use_one_common_energy_zero() -> None:
    left = _one_f(2, energies=(3.0, 3.125), zero=3.0)
    right = _one_f(0, energies=(10.5,), zero=10.0)
    basis = build_hfs_diatom_diatom_channels(left, right, 2, 1, E_X_cut=0.125, E_Y_cut=0.5)
    assert {channel.E_int for channel in basis} == {0.5, 0.625}
    assert list(basis.E_int) == sorted(basis.E_int)
    assert basis[0] == basis.channels[0] and basis[:] == basis.channels
    assert basis.Jtot == 1.0 and basis.molecule_exchange == 0
    energies = np.array([0.5, np.nextafter(0.5, np.inf), 0.625, np.nextafter(0.625, np.inf)])
    classified = basis.open_closed(energies)
    np.testing.assert_array_equal(classified.open_mask, energies[:, None] > basis.E_int[None])
    np.testing.assert_array_equal(classified.n_open + classified.n_closed, basis.n_channel)
    reduced = build_hfs_diatom_diatom_channels(left, right, 2, 1, E_X_cut=np.nextafter(0.125, -np.inf))
    assert all(channel.block_X == 0 for channel in reduced)


def test_channel_thresholds_preserve_tiny_shifts_on_large_absolute_energies() -> None:
    vib = VibPODVR(np.array([1.4]), np.array([0.0]), np.ones((1, 1)))
    fs = build_fs_monomer_basis(vib, (2,), 0, 0, FSConstants(B=5e6))
    h2 = build_hfs_monomer_basis(
        fs,
        NuclearSpinSpec((1, 1), exchange_parity=-1),
        HFSConstants.from_unit("kHz", spin_rotation=(-113.920, -113.920), spin_spin_dipole=5 * 57.643937891),
    )
    spectator = _one_f(0)
    basis = build_hfs_diatom_diatom_channels(h2, spectator, 4, -1)
    shifts = {h2.blocks[c.block_X].two_f: c.E_int * AU2KHZ for c in basis}
    np.testing.assert_allclose([shifts[f] for f in (0, 2, 4)], [516.059689455, -30.1898447275, -85.0980310545], rtol=0, atol=2e-10)
    assert len({float(b.energies[0]) for b in h2.blocks}) == 1


def test_helicity_cutoffs_and_empty_integer_half_integer_blocks() -> None:
    half, integer = _one_f(3), _one_f(2)
    full = build_hfs_diatom_diatom_channels(half, integer, np.int64(3), np.int64(1))
    cut = build_hfs_diatom_diatom_channels(half, integer, 3, 1, two_K_cut=1)
    assert {(c.two_f12, c.two_K) for c in cut} == {(c.two_f12, c.two_K) for c in full if c.two_K <= 1}
    for basis in (
        build_hfs_diatom_diatom_channels(half, integer, 2, 1),
        build_hfs_diatom_diatom_channels(half, integer, 3, 1, two_K_cut=0),
        build_hfs_diatom_diatom_channels(half, integer, 3, 1, E_X_cut=-np.inf),
    ):
        assert len(basis) == 0 and basis.E_int.shape == (0,)
        result = basis.open_closed(np.array([0.0, 1.0]))
        assert result.open_mask.shape == (2, 0)
        np.testing.assert_array_equal(result.n_open, 0)


def test_report_uses_hyperfine_labels_and_classifies_thresholds() -> None:
    basis = build_hfs_diatom_diatom_channels(_one_f(1), _one_f(0), 1, 1)
    header = report.channels(basis).splitlines()[0].split()
    assert "f_X" in header and "f_Y" in header and "f_12" in header
    assert "j_X" not in header and "j_12" not in header
    lines = report.open_closed(basis, np.array([0.0, 1.0])).splitlines()
    assert lines[-2].split()[-2:] == ["0", "1"]
    assert lines[-1].split()[-2:] == ["1", "0"]


@pytest.mark.parametrize("P", [-1, 1])
def test_noh2_contains_both_h2_spin_sectors_in_one_basis(P: int) -> None:
    from pyticc.constants import energy_to_au

    no, h2 = no_monomer(), h2_monomer()
    basis = build_hfs_diatom_diatom_channels(no, h2, 1, P, E_X_cut=energy_to_au(8.0, "cm-1"), E_Y_cut=energy_to_au(400.0, "cm-1"))
    # The selected NO levels have f multiplicities {1/2:4,3/2:4,5/2:2}.
    # H2 has I=0 with f=0,2 and I=1 with f=0,1,2. At J=1/2 each
    # allowed f12 contributes one K=1/2 channel per parity.
    expected_I0 = 4 * (1 + 2) + 4 * (1 + 4) + 2 * (1 + 5)
    expected_I1 = 4 * (1 + 2 + 2) + 4 * (1 + 3 + 4) + 2 * (1 + 3 + 5)
    sectors = [h2.blocks[c.block_Y].coupled_states[0].two_I // 2 for c in basis]
    assert sectors.count(0) == expected_I0 == 44
    assert sectors.count(1) == expected_I1 == 70
    assert len(basis) == 114 and {c.two_K for c in basis} == {1}


@pytest.mark.parametrize(
    "options",
    [
        {"two_J": -1},
        {"two_J": 1.5},
        {"two_J": True},
        {"system_parity": 0},
        {"system_parity": 1.0},
        {"system_parity": True},
        {"two_K_cut": -1},
        {"two_K_cut": 0.5},
        {"two_K_cut": False},
        {"molecule_exchange": 2},
        {"molecule_exchange": True},
        {"E_X_cut": np.nan},
        {"E_Y_cut": np.nan},
    ],
)
def test_channel_builder_rejects_invalid_quantum_numbers(options: dict) -> None:
    monomer = _one_f(0)
    arguments = {"two_J": 0, "system_parity": 1, **options}
    with pytest.raises(ValueError):
        build_hfs_diatom_diatom_channels(monomer, monomer, **arguments)
    with pytest.raises(TypeError, match="HFSMonomerBasis"):
        build_hfs_diatom_diatom_channels(monomer.fine_structure, monomer, 0, 1)
