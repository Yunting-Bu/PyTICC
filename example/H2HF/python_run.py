"""H₂ + HF."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc


def run() -> ticc.ScatteringResult:
    pes_dir = Path(__file__).with_name("pes")

    # Load the potential energy surface.
    with closing(
        thing=ticc.load_fortran_pes(
            sources=[pes_dir / "pesh2hf.f"],
            wrapper=pes_dir / "pyticc_wrapper.f90",
            workdir=pes_dir,
        )
    ) as pes:
        # Load atomic masses in atomic units.
        m_H = ticc.element_mass_au(symbol="H")
        m_F = ticc.element_mass_au(symbol="F")
        m_H2 = 2.0 * m_H
        m_HF = m_H + m_F
        reduced_mass_H2 = ticc.reduced_mass(mass1=m_H, mass2=m_H)
        reduced_mass_HF = ticc.reduced_mass(mass1=m_H, mass2=m_F)
        reduced_mass_H2HF = ticc.reduced_mass(mass1=m_H2, mass2=m_HF)

        # Prepare the diatomic basis.
        H2 = ticc.prepare_Diatom(
            potential=pes.monomer_X,
            r=(0.4, 3.5),
            n_dvr=99,
            n_podvr=5,
            vmax=0,
            jmax=2,
            mass=reduced_mass_H2,
        )

        HF = ticc.prepare_Diatom(
            potential=pes.monomer_Y,
            r=(0.7, 4.7),
            n_dvr=99,
            n_podvr=3,
            vmax=0,
            jmax=2,
            mass=reduced_mass_HF,
        )
        total_energies = np.array([100.0, 300.0, 500.0]) * ticc.CM2AU

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=H2,
            monomer_Y=HF,
            Jtot=0,
            system_parity=1,
            channel=ticc.ChannelSpec(
                exchange_parity_X=1,
                E_X_cut=1000.0 * ticc.CM2AU,
                E_Y_cut=1000.0 * ticc.CM2AU,
                K_cut=None,
            ),
            potential=pes,
            reduced_mass=reduced_mass_H2HF,
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(4.5, 6.5, 10.5, 20.5),
            half_steps=(0.10, 0.20, 0.50),
            n_theta_X=10,
            n_theta_Y=10,
            n_phi=10,
            processes=4,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=system,
            Etot=total_energies,
            potential_grid=grid,
            propagation=ticc.Propagation(),
        )


if __name__ == "__main__":
    result = run()

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
