"""H + O₂ diabatic scattering."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc


def run() -> ticc.ScatteringResult:
    pes_dir = Path(__file__).with_name("pes")

    # Load the potential energy surface.
    with closing(
        thing=ticc.load_fortran_diabatic_pes(
            sources=[pes_dir / "ho2-dpme.f", pes_dir / "long_range_H_O2.f"],
            wrapper=pes_dir / "pyticc_wrapper.f90",
            workdir=pes_dir,
            lapack=True,
        )
    ) as pes:
        # Load atomic masses in atomic units.
        m_O = ticc.element_mass_au(symbol="O")
        m_H = ticc.element_mass_au(symbol="H")
        m_O2 = 2.0 * m_O
        reduced_mass_O2 = ticc.reduced_mass(mass1=m_O, mass2=m_O)
        reduced_mass_HO2 = ticc.reduced_mass(mass1=m_H, mass2=m_O2)

        # Prepare the monomers.
        H = ticc.prepare_atom()
        O2 = ticc.prepare_DiabaticDiatom(
            potential=pes.monomer_values,
            n_state=pes.n_state,
            r=(1.2, 5.0),
            n_dvr=135,
            n_podvr=80,
            vmax=(29, 26),
            jmax=(55, 56),
            mass=reduced_mass_O2,
        )
        total_energies = np.array([17.38631, 18.18561, 18.46362, 18.77639]) * ticc.CM2AU

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=H,
            monomer_Y=O2,
            Jtot=0,
            system_parity=1,
            channel=ticc.ChannelSpec(
                exchange_parity_Y=(-1, 1),
                E_Y_cut=38000.0 * ticc.CM2AU,
            ),
            potential=pes,
            reduced_mass=reduced_mass_HO2,
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(0.8, 2.5, 6.0, 30.0),
            half_steps=(0.002, 0.005, 0.3),
            n_theta=30,
            processes=4,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=system,
            Etot=total_energies,
            potential_grid=grid,
            propagation=ticc.Propagation(
                memory_mb=4096.0,
                device="auto",
            ),
        )


if __name__ == "__main__":
    result = run()

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    print(ticc.report.smatrix(result=result))
