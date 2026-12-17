import numpy as np

import pyticc as ticc
from pyticc.spin import FSConstants


def test_energy_truncated_zero_field_scattering_preserves_total_J() -> None:
    """Use zero initial anisotropy so the diagonal LogD boundary preserves J."""
    zeros = np.zeros(2)
    response = ticc.ElectricResponseTable(r=np.array([0.7, 3.3]), mu_z=zeros, alpha_xx=zeros, alpha_zz=zeros, beta_zzz=zeros, beta_xxz=zeros)

    def monomer_pot(r: np.ndarray) -> np.ndarray:
        return 0.03 * (r - 1.8) ** 2

    def interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
        cosine = np.cos(coordinates[1])
        envelope = (1.0 - np.exp(-((R - 3.0) ** 2))) * np.exp(-(((R - 5.0) / 1.5) ** 2))
        return 0.002 * envelope * (cosine + 0.3 * (3.0 * cosine**2 - 1.0))

    B_rot = 1.0 / (2.0 * 1000.0 * 1.8**2)
    diatom_free = ticc.prepare_diatom_monomer(
        monomer_pot,
        r=(0.8, 3.2),
        n_dvr=40,
        n_podvr=2,
        vmax=0,
        mass=1000.0,
        two_jmax=6,
        two_lambda_abs=0,
        two_S=0,
        constants=FSConstants(B=B_rot),
    )
    electric = ticc.build_DiatomFSElectricBasis(diatom_free, response, electric_strength=0.0)
    # Keep v=0, j <= 2 and exclude j = 3 via E_Y_cut.
    energies_m0 = electric.relative_energies(0)
    cutoff = float(0.5 * (energies_m0[2] + energies_m0[3]))
    system = ticc.build_ScattSystem(
        ticc.prepare_structureless_atom(),
        electric,
        two_M=0,
        lmax=2,
        channel=ticc.ChannelSpec(E_Y_cut=cutoff),
        potential=ticc.PESWrapper(interaction=interaction, monomer_Y=monomer_pot),
        reduced_mass=2000.0,
    )
    leakage = []
    for half_step in (0.02, 0.01):
        grid = ticc.prepare_potential(system, (3.0, 9.0), (half_step,), n_theta=8)
        result = ticc.solve(system, np.array([0.00015]), grid, ticc.Propagation(device="cpu"))
        assert isinstance(result, ticc.ScatteringResult)
        assert isinstance(result.basis, ticc.FSElectricChannelBasis)
        assert result.basis.n_channel == 19
        assert result.open_closed.n_closed[0] > 0
        indices = result.open_channel_indices[0]
        incoming = next(
            i
            for i, index in enumerate(indices)
            if result.basis[int(index)].alpha_Y == 0 and result.basis[int(index)].two_m_Y == 0 and result.basis[int(index)].l == 0
        )
        outgoing = next(
            i
            for i, index in enumerate(indices)
            if result.basis[int(index)].alpha_Y == 0 and result.basis[int(index)].two_m_Y == 0 and result.basis[int(index)].l == 2
        )
        leakage.append(abs(result.Smat[0][outgoing, incoming]))
    assert leakage[1] < 1.0e-9
    assert leakage[1] < leakage[0] / 8.0
