"""OH(2Pi) + OH(2Pi) capture in a static electric field with a model matrix PES."""

from pathlib import Path

import numpy as np

import pyticc as ticc

here = Path(__file__).parent


def oh_potential(r: np.ndarray) -> np.ndarray:
    """Return a small Morse potential for isolated OH vibration."""
    return 0.16 * (1.0 - np.exp(-1.1 * (r - 1.83))) ** 2


def ohoh_model_interaction(R: float, coordinates: np.ndarray) -> np.ndarray:
    """Return an exchange- and reflection-symmetric 4x4 OH(2Pi)--OH(2Pi) model matrix PES."""
    r_X, r_Y, theta_X, theta_Y, phi = coordinates
    # The attractive inner potential supports incoming-wave capture at R=7 bohr.
    radial = -1.0e-3 * np.exp(-0.75 * (R - 7.0))
    sym_ang = 1.0 + 0.12 * np.cos(theta_X) * np.cos(theta_Y) + 0.06 * np.sin(theta_X) * np.sin(theta_Y) * np.cos(phi)
    sym_vib = 1.0 + 0.05 * ((r_X - 1.83) + (r_Y - 1.83))
    base = radial * sym_ang * sym_vib
    # Orbital order: (-2,-2), (-2,+2), (+2,-2), (+2,+2); spins: S=0 (two_S=0), S=1 (two_S=2).
    values = np.zeros((r_X.size, 2, 4, 4), dtype=np.complex128)
    for spin_idx, scale in enumerate((1.0, 0.85)):
        for orb in range(4):
            values[:, spin_idx, orb, orb] = scale * base
        # W_{(-2,-2),(+2,+2)}(phi) = c * exp(i*phi) satisfies both reflection and X<->Y exchange symmetry.
        coup = 0.05 * scale * radial * np.sin(theta_X) * np.sin(theta_Y) * np.exp(1.0j * phi)
        values[:, spin_idx, 0, 3] = coup
        values[:, spin_idx, 3, 0] = coup.conj()
    return values


mass_O, mass_H = ticc.element_masses_au("O", "H")
mon_OH = ticc.prepare_diatom_monomer(
    oh_potential,
    r=(1.2, 3.6),
    n_dvr=24,
    n_podvr=2,
    vmax=0,
    mass=ticc.reduced_mass(mass_O, mass_H),
    two_jmax=3,
    two_lambda_abs=2,
    two_S=1,
    constants=ticc.FSConstants.from_unit("cm-1", A=-139.2, B=18.9, P=0.235, Q=-0.039),
)
# Model convention: the +2 and -2 records represent real Pi_x and Pi_y
# responses, respectively, with |±1> = (|Pi_x> ± i|Pi_y>)/sqrt(2).
# The original table does not specify the electronic phase.
data = ticc.load_electronic_response_csv(here / "oh_ele.csv")
x, y = data.table(2), data.table(-2)
np.testing.assert_array_equal(x.r, y.r)
np.testing.assert_allclose(x.mu_z, y.mu_z)
np.testing.assert_allclose(x.alpha_zz, y.alpha_zz)
response = ticc.ElectricResponseTable(
    r=x.r, mu_z=x.mu_z, alpha_zz=x.alpha_zz, alpha_xx=(x.alpha_xx + y.alpha_xx) / 2, alpha_xx_off=(x.alpha_xx - y.alpha_xx) / 2
)
dressed_OH = ticc.build_DiatomFSElectricBasis(mon_OH, response, electric_strength=5.0e-4)
pes = ticc.SpinResolvedPES(
    interaction=ohoh_model_interaction,
    two_total_spins=ticc.allowed_total_spins(mon_OH.two_S, mon_OH.two_S),
    orbital_states=ticc.orbital_product_states(mon_OH, mon_OH),
    monomer_X=oh_potential,
    monomer_Y=oh_potential,
)

system = ticc.build_ScattSystem(
    dressed_OH,
    dressed_OH,
    two_M=0,
    lmax=1,
    molecule_exchange=1,
    reflection_symmetry=1,
    potential=pes,
    reduced_mass=ticc.reduced_mass(mass_O + mass_H, mass_O + mass_H),
)
energies = np.array([50.0, 100.0]) * ticc.CM2AU
propagation = ticc.Propagation(mode="capture", memory_mb=256.0, device="cpu")


def solve_to(boundaries: tuple[float, ...], half_steps: tuple[float, ...]) -> ticc.ScatteringResult:
    """Compute the flux-normalized S matrices up to the specified matching distance."""
    grid = ticc.prepare_potential(system, boundaries, half_steps, n_theta_X=6, n_theta_Y=6, n_phi=8)
    result = ticc.solve(system, energies, grid, propagation)
    assert isinstance(result, ticc.ScatteringResult)
    return result


boundaries = (7.0, 12.0, 20.0, 28.0)
half_steps = (0.025, 0.05, 0.1)
result = solve_to(boundaries, half_steps)
extended = solve_to((*boundaries, 32.0), (*half_steps, half_steps[-1]))
for channels, extended_channels, S, S_extended in zip(
    result.open_channel_indices, extended.open_channel_indices, result.Smat, extended.Smat, strict=True
):
    np.testing.assert_array_equal(channels, extended_channels)
    np.testing.assert_allclose(S, S_extended, atol=1e-5, rtol=0.0)
    singular_values = np.linalg.svd(S, compute_uv=False)
    assert np.all(singular_values <= 1.0 + 1e-10) and np.min(singular_values) < 1.0 - 1e-4
print(ticc.report.channels(result.basis))
print(ticc.report.smatrix(result))
