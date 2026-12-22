"""Ar + HF."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc


def run(show_levels: bool = False) -> ticc.ScatteringResult:
    pes_dir = Path(__file__).with_name("pes")

    # Load the potential energy surface.
    with closing(
        thing=ticc.load_fortran_pes(
            sources=[pes_dir / "interaction-PES.f"],
            wrapper=pes_dir / "pyticc_wrapper.f90",
            workdir=pes_dir,
        )
    ) as pes:
        # Load atomic masses in atomic units.
        m_Ar = ticc.element_mass_au(symbol="Ar")
        m_H = ticc.element_mass_au(symbol="H")
        m_F = ticc.element_mass_au(symbol="F")
        m_HF = m_H + m_F
        reduced_mass_HF = ticc.reduced_mass(mass1=m_H, mass2=m_F)
        reduced_mass_ArHF = ticc.reduced_mass(mass1=m_Ar, mass2=m_HF)

        # Prepare the monomers.
        Ar = ticc.prepare_atom()
        HF = ticc.prepare_Diatom(
            potential=pes.monomer_Y,
            r=(1.5, 4.5),
            n_dvr=100,
            n_podvr=5,
            vmax=4,
            jmax=40,
            mass=reduced_mass_HF,
        )
        if show_levels:
            print(ticc.report.rovib_levels(basis=HF))

        total_energies = np.array([14272.6580, 14372.6580, 14472.6580]) * ticc.CM2AU

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=Ar,
            monomer_Y=HF,
            Jtot=0,
            system_parity=1,
            channel=ticc.ChannelSpec(E_Y_cut=20000000.0 * ticc.CM2AU, K_cut=None),
            potential=pes,
            reduced_mass=reduced_mass_ArHF,
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(4.5, 6.5, 10.0, 25.0),
            half_steps=(0.005, 0.01, 0.05),
            n_theta=45,
            processes=8,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=system,
            Etot=total_energies,
            potential_grid=grid,
            propagation=ticc.Propagation(),
        )


if __name__ == "__main__":
    result = run(show_levels=True)

    # Inspect the monomer levels and scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    print(result.Smat[0][:3, :3])
