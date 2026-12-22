"""Reactive H + H₂ scattering."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc
from pyticc.propagation.grid import build_radial_sectors
from pyticc.scattering import delves

EV2AU = ticc.energy_to_au(value=1.0, unit="eV")


def run() -> ticc.ReactiveScatteringResult:
    example_dir = Path(__file__).parent / "pes"

    # Load the potential energy surface.
    with closing(
        thing=ticc.load_fortran_total_pes(
            sources=[example_dir / "bkmp2.f"],
            wrapper=example_dir / "pyticc_total_wrapper.f90",
            workdir=example_dir,
        )
    ) as pes:
        # Load atomic masses in atomic units.
        m_H = ticc.element_mass_au(symbol="H")
        mass = (m_H, m_H, m_H)
        energy_cut = 0.6 * EV2AU
        total_energies = np.array([0.45 * EV2AU])

        # Prepare the three arrangements in Delves coordinates.
        monomer = ticc.prepare_Delves(
            total_potential=pes,
            mass=mass,
            energy_zero="minimum",
        )

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=monomer,
            Jtot=0,
            system_parity=1,
            jmax=0,
            channel=ticc.ChannelSpec(exchange_parity_Y=1, E_Y_cut=energy_cut, K_cut=0),
            total_potential=pes,
        )

        hamiltonian = delves.build_hamiltonian(system=system)
        # Set up the hyperradial intervals.
        radial_sectors = build_radial_sectors(
            radial_boundaries=(hamiltonian.basis.rho_min, 12.0),
            radial_half_steps=((12.0 - hamiltonian.basis.rho_min) / 240.0,),
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=hamiltonian,
            Etot=total_energies,
            potential_grid=radial_sectors,
            propagation=ticc.Propagation(device="auto"),
        )


if __name__ == "__main__":
    pp = ticc.postprocess
    result = run()
    print(f"Native PES energy zero = {result.energy_zero / EV2AU:.10f} eV")
    print(f"\npropagation sectors={result.radial_points.size - 1}")

    print("\nAsymptotic channels:")

    # Inspect the scattering result.
    print(ticc.report.channels(basis=result.basis))
    print("\nOpen/closed channels:")
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    print("\nComplex S matrix:")
    print(ticc.report.smatrix(result=result, energy_indices=0))

    # Post-processing for H + H2(v=0, j=0) -> elastic (a=1) and reactive (a=2) at J=0.
    initial = {"a": 1, "v": 0, "j": 0}
    prob = pp.probability(result, initial=initial, kind="transition")
    ics_res = pp.ics(result, initial=initial, unit="A2")
    theta = np.linspace(0.0, np.pi, 37)
    dcs_reac = pp.dcs(result, initial=initial, final={"a": 2}, theta=theta, reactive_angle="product", unit="A2/sr")
    k_coll = pp.collision_rate(ics_res, unit="cm3/s")

    print("\n--- Post-processing (J=0, P=+1, exchange_parity=+1) ---")
    for f_idx, f_state in enumerate(ics_res.final_states):
        print(
            f"  -> {f_state.label}: P={prob.values[0, f_idx, 0]:.8e}, "
            f"ICS={ics_res.values[f_idx, 0]:.6e} A^2, "
            f"K(E)={k_coll.values[f_idx, 0]:.6e} cm^3/s"
        )
    print(f"Reactive DCS (a=2, product frame) at theta=0, 90, 180 deg: {dcs_reac.values[0, 0, [0, 18, -1]]} A^2/sr")
