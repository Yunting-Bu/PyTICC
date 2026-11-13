import numpy as np
import pytest

from pyticc.hyperfine_structure import adapt_hfs_molecule_exchange, build_hfs_diatom_diatom_channels
from pyticc.match import get_Bmat_HFS_DiatomDiatom_BF_to_SF
from pyticc.matrix import get_Umat_HFS_DiatomDiatom_BF
from tests.hyperfine_models import one_f_monomer


def _key(channel) -> tuple[int, int, int, int, int]:
    return channel.block_X, channel.tau_X, channel.block_Y, channel.tau_Y, channel.two_f12


@pytest.mark.parametrize(("two_f", "two_J"), [(1, 0), (1, 4), (2, 2), (2, 4)])
@pytest.mark.parametrize("P", [-1, 1])
@pytest.mark.parametrize("eta", [-1, 1])
def test_exchange_projection_commutes_with_centrifugal_and_bf_sf_transform(two_f: int, two_J: int, P: int, eta: int) -> None:
    monomer = one_f_monomer(two_f, energies=(0.0, 0.0))
    full = build_hfs_diatom_diatom_channels(monomer, monomer, two_J, P)
    adapted = adapt_hfs_molecule_exchange(full, eta)
    assert adapted.exchange is not None
    Ufull = get_Umat_HFS_DiatomDiatom_BF(full)
    Uadapted = get_Umat_HFS_DiatomDiatom_BF(adapted)
    Tbf = np.zeros((len(full), len(adapted)))
    for column, (indices, coefficients) in enumerate(zip(adapted.exchange.source_indices, adapted.exchange.coefficients, strict=True)):
        for row, coefficient in zip(indices, coefficients, strict=True):
            Tbf[row, column] += coefficient
    np.testing.assert_allclose(Uadapted, Tbf.T @ Ufull @ Tbf, atol=2e-14)
    if not adapted:
        assert Uadapted.shape == (0, 0)
        return
    Bfull, ellfull = get_Bmat_HFS_DiatomDiatom_BF_to_SF(full)
    Badapted, elladapted = get_Bmat_HFS_DiatomDiatom_BF_to_SF(adapted)
    lookup = {(_key(channel), int(ellfull[index])): index for index, channel in enumerate(full)}
    Tsf = np.zeros_like(Tbf)
    for column, (indices, coefficients) in enumerate(zip(adapted.exchange.source_indices, adapted.exchange.coefficients, strict=True)):
        for source, coefficient in zip(indices, coefficients, strict=True):
            if coefficient:
                Tsf[lookup[(_key(full[source]), int(elladapted[column]))], column] += coefficient
    np.testing.assert_allclose(Tsf.T @ Tsf, np.eye(len(adapted)), atol=2e-15)
    np.testing.assert_allclose(Bfull @ Tsf, Tbf @ Badapted, atol=2e-14)
    np.testing.assert_allclose(Badapted.T @ Uadapted @ Badapted, np.diag(elladapted * (elladapted + 1)), atol=2e-13)
