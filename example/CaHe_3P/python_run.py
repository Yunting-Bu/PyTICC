"""Ca (³P) + He."""

import numpy as np

if __package__:
    from .pes.model import pes
else:
    from pes.model import pes

import pyticc as ticc
from pyticc.constants import AMU2AU


def run() -> ticc.ScatteringResult:
    # Ca(3P), [Ar]4s5p, L=1, S=1, J=0,1,2, parity=-1
    Ca = ticc.prepare_atom(
        two_L=2,
        two_S=2,
        atom_parity=-1,
        two_j_levels=(0, 2, 4),
        level_energies=(0.0, 7.076, 27.44),
        unit="cm-1",
    )
    He = ticc.prepare_atom()
    total_energies = np.array([113.04080295]) * ticc.CM2AU

    # Build the scattering system.
    system = ticc.build_ScattSystem(
        monomer_X=Ca,
        monomer_Y=He,
        two_J=2,
        system_parity=-1,
        approx=ticc.Approx.EXACT,
        potential=pes,
        reduced_mass=3.638205 * AMU2AU,
    )

    # Evaluate the potential on the propagation grid.
    grid = ticc.prepare_potential(
        system=system,
        boundaries=(4.0, 25.0),
        half_steps=(0.025,),
    )

    # Propagate and match the scattering solutions.
    result = ticc.solve(
        problem=system,
        Etot=total_energies,
        potential_grid=grid,
        propagation=ticc.Propagation(mode="inelastic"),
    )
    return result


if __name__ == "__main__":
    from pathlib import Path

    pp = ticc.postprocess
    result = run()

    # Inspect the scattering result.
    print(ticc.report.channels(basis=result.basis))
    print(ticc.report.smatrix(result=result))

    # Post-processing for Ca(3P_1) + He -> Ca(3P_j') + He (J=1, P=-1).
    initial = {"f_X": 1, "tau_X": 0}
    prob = pp.probability(result, initial=initial, kind="transition")
    ics_res = pp.ics(result, initial=initial, unit="A2")
    theta = np.linspace(0.0, np.pi, 181)
    dcs_res = pp.dcs(result, initial=initial, theta=theta, unit="A2/sr")
    dcs_int = dcs_res.integrate_ics(unit="A2")
    k_coll = pp.collision_rate(ics_res, unit="cm3/s")

    print("\n--- Post-processing (initial: Ca 3P_1, J=1, P=-1) ---")
    print(f"Unitarity sum(P) = {float(np.sum(prob.values[0, :, 0])):.12f}")
    for f_idx, f_state in enumerate(ics_res.final_states):
        print(
            f"  -> {f_state.label}: P={prob.values[0, f_idx, 0]:.6f}, "
            f"ICS={ics_res.values[f_idx, 0]:.6e} A^2 "
            f"(int DCS={dcs_int[f_idx, 0]:.6e} A^2), "
            f"K(E)={k_coll.values[f_idx, 0]:.6e} cm^3/s"
        )

    # S-matrix archive round-trip (pickle-free ZIP).
    archive_path = Path(__file__).resolve().parent / "results/smatrix.ptsm"
    pp.save_smatrix(archive_path, result)
    loaded = pp.load_smatrix(archive_path)
    ics_loaded = pp.ics(loaded, initial=initial, unit="A2")
    np.testing.assert_allclose(ics_loaded.values, ics_res.values, rtol=1.0e-13)
    print(f"Saved and verified archive round-trip: {archive_path}")
