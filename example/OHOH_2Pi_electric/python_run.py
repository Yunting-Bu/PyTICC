"""OH(2Pi) + OH(2Pi) capture in a static electric field with a model matrix PES."""

from pathlib import Path

import numpy as np

import pyticc as ticc

if __package__:
    from .pes.model import oh_potential, ohoh_model_interaction
else:
    from pes.model import oh_potential, ohoh_model_interaction

here = Path(__file__).parent


def run(extend: bool = False) -> ticc.ScatteringResult:
    # Load atomic masses in atomic units.
    m_O = ticc.element_mass_au(symbol="O")
    m_H = ticc.element_mass_au(symbol="H")

    # Prepare the field-free monomer basis.
    OH = ticc.prepare_diatom_monomer(
        potential=oh_potential,
        r=(1.2, 3.6),
        n_dvr=24,
        n_podvr=2,
        vmax=0,
        mass=ticc.reduced_mass(mass1=m_O, mass2=m_H),
        two_jmax=3,
        two_lambda_abs=2,
        two_S=1,
        constants=ticc.FSConstants.from_unit(unit="cm-1", A=-139.2, B=18.9, P=0.235, Q=-0.039),
    )
    # Model convention: the +2 and -2 records represent real Pi_x and Pi_y
    # responses, respectively, with |±1> = (|Pi_x> ± i|Pi_y>)/sqrt(2).
    # The original table does not specify the electronic phase.
    data = ticc.load_electronic_response_csv(path=here / "parameter/oh_ele.csv")
    x, y = data.table(two_lambda=2), data.table(two_lambda=-2)
    np.testing.assert_array_equal(x.r, y.r)
    np.testing.assert_allclose(x.mu_z, y.mu_z)
    np.testing.assert_allclose(x.alpha_zz, y.alpha_zz)
    response = ticc.ElectricResponseTable(
        r=x.r,
        mu_z=x.mu_z,
        alpha_zz=x.alpha_zz,
        alpha_xx=(x.alpha_xx + y.alpha_xx) / 2,
        alpha_xx_off=(x.alpha_xx - y.alpha_xx) / 2,
    )

    # Dress the monomers in the electric field.
    OH_field = ticc.build_DiatomFSElectricBasis(monomer=OH, response=response, electric_strength=5.0e-4)

    # Set up the spin-resolved interaction.
    pes = ticc.SpinResolvedPES(
        interaction=ohoh_model_interaction,
        two_total_spins=ticc.allowed_total_spins(two_S_X=OH.two_S, two_S_Y=OH.two_S),
        orbital_states=ticc.orbital_product_states(monomer_X=OH, monomer_Y=OH),
        monomer_X=oh_potential,
        monomer_Y=oh_potential,
    )

    # Build the scattering system.
    system = ticc.build_ScattSystem(
        monomer_X=OH_field,
        monomer_Y=OH_field,
        two_M=0,
        lmax=1,
        molecule_exchange=1,
        reflection_symmetry=1,
        potential=pes,
        reduced_mass=ticc.reduced_mass(mass1=m_O + m_H, mass2=m_O + m_H),
    )
    energies = np.array([50.0, 100.0]) * ticc.CM2AU
    propagation = ticc.Propagation(mode="capture", memory_mb=256.0, device="cpu")

    boundaries = (7.0, 12.0, 20.0, 28.0)
    half_steps = (0.025, 0.05, 0.1)
    if extend:
        boundaries = (*boundaries, 32.0)
        half_steps = (*half_steps, half_steps[-1])

    # Evaluate the potential on the propagation grid.
    grid = ticc.prepare_potential(system=system, boundaries=boundaries, half_steps=half_steps, n_theta_X=6, n_theta_Y=6, n_phi=8)

    # Propagate and match the scattering solutions.
    result = ticc.solve(problem=system, Etot=energies, potential_grid=grid, propagation=propagation)
    return result


if __name__ == "__main__":
    pp = ticc.postprocess
    result = run()

    # Inspect the scattering result.
    print(ticc.report.smatrix(result=result))

    # Capture post-processing (reflection_symmetry=+1 block only; add sigma=-1 for complete M=0).
    initial = {"m_X": -1.5, "alpha_X": 0, "m_Y": 1.5, "alpha_Y": 0}
    prob_cap = pp.probability(result, initial=initial, kind="capture")
    ics_cap = pp.ics(result, initial=initial, kind="capture", unit="A2")
    ics_cap_hi = pp.ics(result, initial=initial, kind="capture", energy_range=(80.0, 120.0), energy_unit="cm-1", unit="A2")
    k_cap = pp.collision_rate(ics_cap, unit="cm3/s")

    print("\n--- Capture post-processing (M=0, eta=+1, sigma=+1) ---")
    for e_cm, p_val, sig_val, k_val in zip(ics_cap.energies("cm-1"), prob_cap.values[0], ics_cap.values, k_cap.values, strict=True):
        print(f"  E={e_cm:6.1f} cm^-1: P_cap={p_val:.6f}, ICS_cap={sig_val:.4e} A^2, K_cap={k_val:.4e} cm^3/s")
    print(f"Filtered capture ICS (80..120 cm^-1): E={ics_cap_hi.energies('cm-1')} cm^-1, ICS={ics_cap_hi.values} A^2")
    for warning in ics_cap.warnings:
        print(f"Note: {warning}")
