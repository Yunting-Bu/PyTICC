"""Run a small single-channel calculation with the external Yu PES."""

import sys
from pathlib import Path

import numpy as np

import pyticc as ticc

if __package__:
    from .pes.yu import h2_potential, h2o_radau_potential, load_interaction
else:
    from pes.yu import h2_potential, h2o_radau_potential, load_interaction


def run(pes_root: Path) -> ticc.ScatteringResult:
    """Exercise the full-dimensional potential on a short radial interval."""
    # Load atomic masses in atomic units.
    m_H = ticc.element_mass_au(symbol="H")
    m_O = ticc.element_mass_au(symbol="O")
    masses = (m_H, m_O, m_H)
    example_root = Path(__file__).resolve().parent
    interaction = load_interaction(pes_root=pes_root, masses=(*masses, m_H, m_H))

    # Load the potential energy surface.
    h2o_total = ticc.load_fortran_total_pes(
        sources=(pes_root / "H2Opotential.f",),
        wrapper=example_root / "pes" / "h2o_wrapper.f90",
        workdir=pes_root,
    )

    try:
        # Prepare the triatomic rovibrational basis.
        H2O = ticc.prepare_Triatom(
            potential=lambda coordinates: h2o_radau_potential(
                total_pes=h2o_total, masses=masses, coordinates=coordinates
            ),
            r=((1.2, 2.8), (1.2, 2.8)),
            n_dvr=(16, 16),
            n_podvr=(1, 1),
            vmax=(0, 0),
            masses=masses,
            equilibrium=(1.77, 1.77, float(np.deg2rad(107.74))),
            n_theta=6,
            j1max=1,
            j2max=0,
            tmax=0,
            exchange_parity=1,
            Kmax=0,
        )

        # Prepare the diatomic basis.
        H2 = ticc.prepare_Diatom(
            potential=h2_potential,
            r=(0.8, 2.5),
            n_dvr=24,
            n_podvr=1,
            vmax=0,
            jmax=0,
            mass=ticc.reduced_mass(mass1=m_H, mass2=m_H),
        )

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=H2O,
            monomer_Y=H2,
            Jtot=0,
            system_parity=1,
            channel=ticc.ChannelSpec(
                exchange_parity_X=1,
                exchange_parity_Y=1,
                E_X_cut=100.0 * ticc.CM2AU,
                E_Y_cut=100.0 * ticc.CM2AU,
            ),
            potential=interaction,
            reduced_mass=ticc.reduced_mass(mass1=2.0 * m_H + m_O, mass2=2.0 * m_H),
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(8.0, 8.4),
            half_steps=(0.1,),
            n_beta_X=3,
            n_gamma_X=4,
            n_alpha_Y=4,
            n_beta_Y=3,
            memory_mb=64.0,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=system,
            Etot=np.array([50.0]) * ticc.CM2AU,
            potential_grid=grid,
            propagation=ticc.Propagation(device="cpu", memory_mb=128.0),
        )
    finally:
        h2o_total.close()
        interaction.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python yu_run.py /path/to/AB+CDE")
    result = run(pes_root=Path(sys.argv[1]).expanduser().resolve())
    # Inspect the scattering result.
    print(ticc.report.smatrix(result=result, energy_indices=0))
