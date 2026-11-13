import numpy as np
import pytest
from scipy.special import roots_legendre

import pyticc.basis.monomer.diatom_electric as electric_module
from pyticc.basis.channel import build_ChannelBasisElectricSF
from pyticc.basis.dvr import build_SineDVR
from pyticc.basis.monomer import build_DiatomElectricBasis, diatom_electric_amplitude, prepare_DiatomElectric, required_m_values
from pyticc.basis.podvr import build_RovibPODVR
from pyticc.electric import ElectricResponseTable
from pyticc.system import ChannelSpec


def _zero_response() -> ElectricResponseTable:
    zeros = np.zeros(2)
    return ElectricResponseTable(
        r=np.array([0.7, 3.3]),
        mu_z=zeros,
        alpha_xx=zeros,
        alpha_zz=zeros,
        beta_zzz=zeros,
        beta_xxz=zeros,
    )


def _nonzero_response() -> ElectricResponseTable:
    return ElectricResponseTable(
        r=np.array([0.7, 3.3]),
        mu_z=np.array([0.8, 1.0]),
        alpha_xx=np.array([4.0, 5.0]),
        alpha_zz=np.array([6.0, 7.0]),
        beta_zzz=np.array([2.0, 3.0]),
        beta_xxz=np.array([0.5, 0.8]),
    )


def _potential(r: np.ndarray) -> np.ndarray:
    return 0.03 * (r - 1.8) ** 2


def _dvr():
    return build_SineDVR(0.8, 3.2, 40, 1000.0, _potential)


def test_required_m_values_are_derived_from_M_lmax_and_jmax() -> None:
    assert required_m_values(M=2, lmax=3, jmax=4) == (-1, 0, 1, 2, 3, 4)
    assert required_m_values(M=-3, lmax=1, jmax=5) == (-4, -3, -2)


def test_prepare_electric_diatom_combines_dvr_and_podvr_steps() -> None:
    response = _nonzero_response()
    direct = build_DiatomElectricBasis(
        _dvr(),
        response,
        electric_strength=0.02,
        n_podvr=8,
        jmax=2,
        M=0,
        lmax=1,
        mass=1000.0,
    )
    prepared = prepare_DiatomElectric(
        _potential,
        response,
        r=(0.8, 3.2),
        n_dvr=40,
        n_podvr=8,
        electric_strength=0.02,
        jmax=2,
        M=0,
        lmax=1,
        mass=1000.0,
    )

    np.testing.assert_allclose(prepared.grids, direct.grids, atol=0.0)
    for prepared_block, direct_block in zip(prepared.blocks, direct.blocks, strict=True):
        np.testing.assert_allclose(prepared_block.energies, direct_block.energies, atol=0.0)
        np.testing.assert_allclose(prepared_block.coefficients, direct_block.coefficients, atol=0.0)


def test_prepare_electric_diatom_reports_missing_monomer_potential() -> None:
    with pytest.raises(ValueError, match="requires a monomer potential"):
        prepare_DiatomElectric(
            None,
            _zero_response(),
            r=(0.8, 3.2),
            n_dvr=40,
            n_podvr=8,
            electric_strength=0.02,
            jmax=2,
            M=0,
            lmax=1,
            mass=1000.0,
        )


def test_zero_field_basis_recovers_field_free_podvr_spectrum() -> None:
    dvr = _dvr()
    n_podvr = 8
    jmax = 3
    basis = build_DiatomElectricBasis(
        dvr,
        _zero_response(),
        electric_strength=0.0,
        n_podvr=n_podvr,
        jmax=jmax,
        M=0,
        lmax=jmax,
        mass=1000.0,
    )
    field_free = build_RovibPODVR(dvr, n_podvr=n_podvr, vmax=n_podvr - 1, jmax=jmax, mass=1000.0)

    for block in basis.blocks:
        expected = np.sort(field_free.E_vj[:, abs(block.m) :].ravel())
        np.testing.assert_allclose(block.energies, expected, atol=2.0e-13)
    assert basis.energy_zero == basis.block(0).energies[0]
    assert not hasattr(basis, "M")
    assert not hasattr(basis, "lmax")


def test_positive_and_negative_m_blocks_have_equal_energies() -> None:
    basis = build_DiatomElectricBasis(
        _dvr(),
        _nonzero_response(),
        electric_strength=0.02,
        n_podvr=8,
        jmax=2,
        M=0,
        lmax=2,
        mass=1000.0,
    )

    np.testing.assert_allclose(basis.block(-1).energies, basis.block(1).energies, atol=2.0e-13)
    np.testing.assert_allclose(basis.block(-2).energies, basis.block(2).energies, atol=2.0e-13)


def test_full_dressed_blocks_resolve_the_primitive_space() -> None:
    basis = build_DiatomElectricBasis(_dvr(), _nonzero_response(), electric_strength=0.02, n_podvr=8, jmax=3, M=0, lmax=3, mass=1000.0)
    for block in basis.blocks:
        dimension = basis.grids.size * (basis.jmax - abs(block.m) + 1)
        assert block.energies.shape == (dimension,)
        coefficients = block.coefficients.reshape(dimension, dimension)
        np.testing.assert_allclose(coefficients.T @ coefficients, np.eye(dimension), atol=3.0e-13)
        np.testing.assert_allclose(coefficients @ coefficients.T, np.eye(dimension), atol=3.0e-13)


def test_zero_field_channel_energy_cutoff_retains_complete_rotational_multiplets() -> None:
    dvr = _dvr()
    basis = build_DiatomElectricBasis(dvr, _zero_response(), electric_strength=0.0, n_podvr=8, jmax=3, M=0, lmax=3, mass=1000.0)
    rovib = build_RovibPODVR(dvr, n_podvr=8, vmax=7, jmax=3, mass=1000.0)
    cutoff = 0.5 * (rovib.E_vj[0, 2] + rovib.E_vj[0, 3]) - basis.energy_zero
    channels = build_ChannelBasisElectricSF(basis, M=0, lmax=3, channel=ChannelSpec(E_Y_cut=cutoff))
    assert channels.n_channel < build_ChannelBasisElectricSF(basis, M=0, lmax=3).n_channel
    for ell in range(4):
        for j in range(3):
            projections = set()
            for channel in channels:
                if channel.l != ell:
                    continue
                block = basis.block(channel.m)
                j_weights = np.sum(block.coefficients[:, :, channel.alpha] ** 2, axis=0)
                if int(block.j_values[np.argmax(j_weights)]) == j:
                    projections.add(channel.m)
            assert projections == set(range(-min(j, ell), min(j, ell) + 1))


def test_positive_and_negative_m_share_one_diagonalization(monkeypatch: pytest.MonkeyPatch) -> None:
    original_solver = electric_module.solve_diatom_electric_block
    solved_m: list[int] = []

    def tracked_solver(*args, **kwargs):
        solved_m.append(kwargs["m"])
        return original_solver(*args, **kwargs)

    monkeypatch.setattr(electric_module, "solve_diatom_electric_block", tracked_solver)
    build_DiatomElectricBasis(
        _dvr(),
        _nonzero_response(),
        electric_strength=0.02,
        n_podvr=8,
        jmax=2,
        M=0,
        lmax=2,
        mass=1000.0,
    )

    assert solved_m == [2, 1, 0]


def test_amplitude_is_orthonormal_on_weighted_angular_grid() -> None:
    basis = build_DiatomElectricBasis(
        _dvr(),
        _nonzero_response(),
        electric_strength=0.02,
        n_podvr=8,
        jmax=3,
        M=0,
        lmax=0,
        mass=1000.0,
    )
    nodes, weights = roots_legendre(20)

    amplitude = diatom_electric_amplitude(basis.block(0), nodes, weights)
    overlap = np.einsum("apq,bpq->ab", amplitude, amplitude, optimize=True)

    np.testing.assert_allclose(overlap, np.eye(basis.block(0).energies.size), atol=3.0e-13)
