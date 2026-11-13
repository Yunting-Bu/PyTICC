import jax
import numpy as np
import pytest

from pyticc.basis.angle import gauss_legendre_dvr, norm_YjK
from pyticc.basis.channel import build_ChannelBasisElectricSF
from pyticc.basis.monomer import DiatomElectricBasis, DiatomElectricBlock, diatom_electric_amplitude
from pyticc.matrix.interaction import atom_diatom
from pyticc.system import ChannelSpec


@pytest.mark.parametrize("half_interval", [False, True])
@pytest.mark.parametrize("M", [-1, 0, 1])
def test_fourier_contraction_matches_original_expanded_quadrature(M: int, half_interval: bool) -> None:
    rng = np.random.default_rng(487)
    blocks = []
    for m in range(-3, 4):
        js = np.arange(abs(m), 4)
        dimension = 2 * len(js)
        coefficients, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
        blocks.append(DiatomElectricBlock(m, js, 0.001 * np.arange(dimension) + 0.002 * abs(m), coefficients.reshape(2, len(js), dimension)))
    monomer = DiatomElectricBasis(np.array([1.7, 2.1]), tuple(blocks), 0.0, 0.01, 3, 1000.0)
    channels = build_ChannelBasisElectricSF(monomer, M=M, lmax=2, channel=ChannelSpec(E_Y_cut=0.0045))
    xr, wr = gauss_legendre_dvr(-1.0, 1.0, 6)
    xR, wR = gauss_legendre_dvr(-1.0, 1.0, 5)
    delta, wd = gauss_legendre_dvr(0.0, 2.0 * np.pi, 12, symmetry=half_interval)
    basis = atom_diatom.build_AtomDiatomVBasisElectricSF(channels, monomer, xr, wr, xR, wR, delta, wd)
    cosine, sine = [], []
    for channel in channels:
        amplitude = diatom_electric_amplitude(monomer.block(channel.m), xr, wr)[channel.alpha]
        angular = norm_YjK(channel.l, channel.m_l, xR) * np.sqrt(wR)
        product = amplitude[:, :, None, None] * angular[None, None, :, None] * np.sqrt(wd / (2.0 * np.pi))
        cosine.append((product * np.cos(channel.m * delta)).ravel())
        sine.append((product * np.sin(channel.m * delta)).ravel())
    cosine, sine = np.asarray(cosine), np.asarray(sine)
    potential = rng.normal(size=(3, *basis.grid_shape))
    reference = np.stack([(cosine * v.ravel()) @ cosine.T + (sine * v.ravel()) @ sine.T for v in potential])
    indices = tuple(range(channels.n_channel - 1, -1, -2))
    expected = reference[:, indices, :][:, :, indices]
    np.testing.assert_allclose(atom_diatom.contract_electric_sf(basis, potential, indices), expected, atol=2.0e-13)
    device = jax.devices()[0]
    actual = atom_diatom.contract_electric_sf_device(basis, atom_diatom.device_basis_electric_sf(basis, device), potential, device, indices)
    np.testing.assert_allclose(actual, expected, atol=2.0e-13)
    scalar = atom_diatom.contract_electric_sf_device(basis, atom_diatom.device_basis_electric_sf(basis, device), potential[0], device)
    np.testing.assert_allclose(scalar, reference[0], atol=2.0e-13)
    assert basis.Q.size == channels.n_channel * np.prod(basis.grid_shape[:-1])
