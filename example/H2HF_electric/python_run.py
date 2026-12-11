"""Compare H2 + HF in the zero-field SF and field-free BF scattering paths."""

from dataclasses import replace
from pathlib import Path

import numpy as np

import pyticc as ticc
from pyticc.propagation.grid import build_radial_sectors

here = Path(__file__).parent
pes = ticc.load_fortran_pes(
    [here / "../H2HF/pes/pesh2hf.f"],
    here / "../H2HF/pes/pyticc_wrapper.f90",
    workdir=here / "../H2HF/pes",
)
assert pes.monomer_X is not None and pes.monomer_Y is not None

mass_H, mass_F = ticc.element_masses_au("H", "F")
mon_H2 = ticc.prepare_diatom_monomer(
    pes.monomer_X,
    r=(0.4, 3.5),
    n_dvr=99,
    n_podvr=5,
    vmax=0,
    mass=ticc.reduced_mass(mass_H, mass_H),
    two_jmax=2,
    two_lambda_abs=0,
    two_S=0,
    constants=ticc.FSConstants.from_unit("cm-1", B=60.853),
)
mon_HF = ticc.prepare_diatom_monomer(
    pes.monomer_Y,
    r=(0.7, 4.7),
    n_dvr=99,
    n_podvr=3,
    vmax=0,
    mass=ticc.reduced_mass(mass_H, mass_F),
    two_jmax=2,
    two_lambda_abs=0,
    two_S=0,
    constants=ticc.FSConstants.from_unit("cm-1", B=20.559),
)
dressed_H2 = ticc.build_DiatomFSElectricBasis(mon_H2, electric_strength=0.0)
dressed_HF = ticc.build_DiatomFSElectricBasis(mon_HF, electric_strength=0.0)

settings = dict(
    channel=ticc.ChannelSpec(E_X_cut=1000.0 * ticc.CM2AU, E_Y_cut=1000.0 * ticc.CM2AU),
    potential=pes,
    reduced_mass=ticc.reduced_mass(2.0 * mass_H, mass_H + mass_F),
)
# J=0 has L=j_XY. With j_X,j_Y <= 1, lmax=2 includes both complete J=0 parity blocks.
system = ticc.build_ScattSystem(
    dressed_H2,
    dressed_HF,
    two_M=0,
    lmax=2,
    **settings,
)
assert isinstance(system.basis, ticc.FSElectricChannelBasis)
transform = ticc.build_electric_transform(mon_H2, mon_HF, system.basis)
U, Tt = transform.U, transform.Tt
energies = np.array([300.0]) * ticc.CM2AU
propagation = ticc.Propagation(device="cpu", inelastic_boundary="adiabatic")
field_free = {parity: ticc.build_ScattSystem(mon_H2, mon_HF, two_J=0, system_parity=parity, **settings) for parity in (-1, 1)}


def compare_smatrix(grid: ticc.PotentialGrid) -> dict[int, float]:
    """Return the elementwise maximum error for each complete J=0 block."""
    zero = ticc.solve(system, energies, grid, propagation)
    assert isinstance(zero, ticc.ScatteringResult)
    np.testing.assert_array_equal(zero.open_channel_indices[0], np.arange(zero.basis.n_channel))
    S_coupled = U @ zero.Smat[0] @ U.T

    errors = {}
    for parity, reference_system in field_free.items():
        reference = ticc.solve(reference_system, energies, grid, propagation)
        assert isinstance(reference, ticc.ScatteringResult) and isinstance(reference.basis, ticc.SpinChannelBasis)
        np.testing.assert_array_equal(reference.open_channel_indices[0], np.arange(reference.basis.n_channel))
        positions = {(ch.block_X, ch.tau_X, ch.block_Y, ch.tau_Y, ch.two_fXY, ch.two_K): i for i, ch in enumerate(reference.basis)}
        rows = [i for i, state in enumerate(transform.bf) if (state.two_J, state.parity) == (0, parity)]
        cols = [i for i, state in enumerate(transform.coupled) if (state.two_J, state.parity) == (0, parity)]
        order = []
        for row in rows:
            channel = transform.bf[row]
            a = channel.a
            order.append(positions[(a.beta_X.block, a.beta_X.tau, a.beta_Y.block, a.beta_Y.tau, a.two_fXY, channel.two_K)])
        assert len(rows) == len(cols) == reference.basis.n_channel
        to_coupled = Tt[np.ix_(rows, cols)].T @ reference.asymptotic_transform[order]
        expected = to_coupled @ reference.Smat[0] @ to_coupled.T
        errors[parity] = float(np.max(np.abs(S_coupled[np.ix_(cols, cols)] - expected)))
    return errors


boundaries = (4.5, 6.5, 10.5)
fine = ticc.prepare_potential(system, boundaries, (0.0125, 0.025), n_theta_X=4, n_theta_Y=4, n_phi=8)
coarse_steps = (0.025, 0.05)
coarse_sectors = build_radial_sectors(boundaries, coarse_steps)
coarse_points = np.array([coarse_sectors[0].radial_start, *(R for s in coarse_sectors for R in (s.radial_mid, s.radial_end))])
fine_subset = fine.radial_points[::2]
np.testing.assert_allclose(coarse_points, fine_subset, atol=2e-14, rtol=0.0)
coarse = replace(fine, half_steps=coarse_steps, sectors=coarse_sectors, radial_points=coarse_points, values=fine.take(fine_subset))
coarse_errors = compare_smatrix(coarse)
fine_errors = compare_smatrix(fine)
for parity, error in fine_errors.items():
    print(f"J=0, P={parity:+d} | max |ΔS|: {coarse_errors[parity]:.3e} -> {error:.3e}")
    assert error < coarse_errors[parity] and error < 2.0e-7
