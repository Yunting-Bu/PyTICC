"""H₂ + OH (²Π)."""

import numpy as np

if __package__:
    from .pes.model import h2_potential, interaction, oh_potential
else:
    from pes.model import h2_potential, interaction, oh_potential

import pyticc as ticc


def run() -> ticc.ScatteringResult:
    """Run H2 + OH(2Pi) by explicitly constructing every PyTICC object."""
    # Load atomic masses in atomic units.
    m_H = ticc.element_mass_au(symbol="H")
    m_O = ticc.element_mass_au(symbol="O")

    # Prepare the field-free monomer basis.
    H2 = ticc.prepare_diatom_monomer(
        potential=h2_potential,
        r=(0.8, 3.2),
        n_dvr=24,
        n_podvr=2,
        vmax=0,
        mass=ticc.reduced_mass(mass1=m_H, mass2=m_H),
        two_jmax=2,
        two_lambda_abs=0,
        two_S=0,
        constants=ticc.FSConstants.from_unit(unit="cm-1", B=60.8),
    )
    OH = ticc.prepare_diatom_monomer(
        potential=oh_potential,
        r=(1.2, 3.6),
        n_dvr=24,
        n_podvr=2,
        vmax=0,
        mass=ticc.reduced_mass(mass1=m_O, mass2=m_H),
        two_jmax=1,
        two_lambda_abs=2,
        two_S=1,
        constants=ticc.FSConstants.from_unit(unit="cm-1", A=-139.2, B=18.9),
    )

    # Set up the spin-resolved interaction.
    pes = ticc.SpinResolvedPES(
        interaction=interaction,
        two_total_spins=(1,),
        orbital_states=(ticc.OrbitalState(two_a_X=0, two_a_Y=-2), ticc.OrbitalState(two_a_X=0, two_a_Y=2)),
        monomer_X=h2_potential,
        monomer_Y=oh_potential,
    )

    # Build the scattering system.
    system = ticc.build_ScattSystem(
        monomer_X=H2,
        monomer_Y=OH,
        two_J=1,
        system_parity=1,
        channel=ticc.ChannelSpec(E_X_cut=300.0 * ticc.CM2AU, E_Y_cut=300.0 * ticc.CM2AU, K_cut=None),
        potential=pes,
        reduced_mass=ticc.reduced_mass(mass1=2.0 * m_H, mass2=m_O + m_H),
    )

    # Evaluate the potential on the propagation grid.
    grid = ticc.prepare_potential(
        system=system,
        boundaries=(6.0, 7.0),
        half_steps=(0.25,),
        n_theta_X=4,
        n_theta_Y=4,
        n_phi=6,
    )

    # Propagate and match the scattering solutions.
    result = ticc.solve(
        problem=system,
        Etot=np.array([30.0, 60.0]) * ticc.CM2AU,
        potential_grid=grid,
        propagation=ticc.Propagation(memory_mb=256.0, device="cpu"),
    )
    return result


if __name__ == "__main__":
    pp = ticc.postprocess
    result = run()

    # Inspect the scattering result.
    print(ticc.report.smatrix(result=result))

    # Post-processing for half-integer J=1/2, P=+1.
    initial = {"v_X": 0, "f_X": 0, "tau_X": 0, "v_Y": 0, "f_Y": 0.5, "tau_Y": 0, "parity_Y": -1}
    prob = pp.probability(result, initial=initial, kind="transition")
    ics_res = pp.ics(result, initial=initial, unit="A2")
    ics_high = pp.ics(result, initial=initial, energy_range=(40.0, 70.0), energy_unit="cm-1", energy_scope="total", unit="A2")
    theta = np.linspace(0.0, np.pi, 37)
    dcs_res = pp.dcs(result, initial=initial, theta=theta, energy_indices=[1], unit="A2/sr")
    dcs_int = dcs_res.integrate_ics(unit="A2")
    k_coll = pp.collision_rate(ics_res, unit="cm3/s")

    print("\n--- Post-processing (J=1/2, P=+1) ---")
    print(f"Unitarity sum(P) by energy = {np.sum(prob.values[0], axis=0)}")
    print(f"Filtered energies (40..70 cm^-1): {ics_high.energies('cm-1')} cm^-1")
    for f_idx, f_state in enumerate(ics_res.final_states):
        print(
            f"  -> {f_state.label}: "
            f"ICS(E0,E1)=({ics_res.values[f_idx, 0]:.4e}, {ics_res.values[f_idx, 1]:.4e}) A^2, "
            f"int DCS(E1)={dcs_int[f_idx, 0]:.4e} A^2, "
            f"K(E1)={k_coll.values[f_idx, 1]:.4e} cm^3/s"
        )
