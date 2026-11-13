import numpy as np

import pyticc as ticc
from pyticc.basis.channel import ChannelBasisElectricSF


def test_energy_truncated_zero_field_scattering_preserves_total_J() -> None:
    """Use zero initial anisotropy so the diagonal LogD boundary preserves J."""
    zeros = np.zeros(2)
    response = ticc.ElectricResponseTable(r=np.array([0.7, 3.3]), mu_z=zeros, alpha_xx=zeros, alpha_zz=zeros, beta_zzz=zeros, beta_xxz=zeros)

    def monomer(r: np.ndarray) -> np.ndarray:
        return 0.03 * (r - 1.8) ** 2

    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        cosine = np.cos(coordinates[1])
        envelope = (1.0 - np.exp(-((R - 3.0) ** 2))) * np.exp(-(((R - 5.0) / 1.5) ** 2))
        return 0.002 * envelope * (cosine + 0.3 * (3.0 * cosine**2 - 1.0))

    electric = ticc.prepare_DiatomElectric(
        monomer, response, r=(0.8, 3.2), n_dvr=40, n_podvr=2, electric_strength=0.0, jmax=3, M=0, lmax=2, mass=1000.0
    )
    field_free = ticc.prepare_Diatom(monomer, r=(0.8, 3.2), n_dvr=40, n_podvr=2, vmax=0, jmax=3, mass=1000.0)
    cutoff = float(0.5 * (field_free.rovib.E_vj[0, 2] + field_free.rovib.E_vj[0, 3]) - electric.energy_zero)
    system = ticc.build_ScattSystem(
        ticc.AtomSpec(),
        electric,
        M=0,
        lmax=2,
        channel=ticc.ChannelSpec(E_Y_cut=cutoff),
        potential=ticc.PESWrapper(interaction=interaction, monomer_Y=monomer),
        reduced_mass=2000.0,
    )
    leakage = []
    for half_step in (0.02, 0.01):
        grid = ticc.prepare_potential(system, (3.0, 9.0), (half_step,), n_theta_r=8, n_theta_R=8, n_delta=32)
        result = ticc.solve(system, np.array([0.00015]), grid, ticc.Propagation(device="cpu"))
        assert isinstance(result, ticc.ScatteringResult)
        assert isinstance(result.basis, ChannelBasisElectricSF)
        assert result.basis.n_channel == 19
        assert result.open_closed.n_closed[0] > 0
        indices = result.open_channel_indices[0]
        incoming = next(
            i
            for i, index in enumerate(indices)
            if result.basis[int(index)].alpha == 0 and result.basis[int(index)].m == 0 and result.basis[int(index)].l == 0
        )
        outgoing = next(
            i
            for i, index in enumerate(indices)
            if result.basis[int(index)].alpha == 0 and result.basis[int(index)].m == 0 and result.basis[int(index)].l == 2
        )
        leakage.append(abs(result.Smat[0][outgoing, incoming]))
    assert leakage[1] < 1.0e-9
    assert leakage[1] < leakage[0] / 8.0
