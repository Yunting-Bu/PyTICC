"""KRb + KRb capture."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc


def run() -> ticc.CoupledStatesResult:
    pes_dir = Path(__file__).with_name("pes")

    # Load the potential energy surface.
    with closing(
        thing=ticc.load_fortran_pes(
            sources=[pes_dir / "pes_interface.f"],
            wrapper=pes_dir / "pyticc_wrapper.f90",
            workdir=pes_dir,
        )
    ) as pes:
        # Load atomic masses in atomic units.
        m_Rb = ticc.element_mass_au(symbol="Rb")
        m_K = ticc.element_mass_au(symbol="K")
        m_KRb = m_Rb + m_K

        # Prepare the diatomic basis.
        KRb = ticc.prepare_Diatom(
            potential=pes.monomer_X,
            r=(4.8, 13.2),
            n_dvr=99,
            n_podvr=3,
            vmax=0,
            jmax=3,
            mass=ticc.reduced_mass(mass1=m_Rb, mass2=m_K),
        )

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=KRb,
            monomer_Y=KRb,
            Jtot=2,
            system_parity=1,
            approx=ticc.Approx.NNCC,
            K_delta=1,
            channel=ticc.ChannelSpec(
                vmin_X=0,
                vmin_Y=0,
                exchange_parity_X=0,
                exchange_parity_Y=0,
                E_X_cut=100.0 * ticc.CM2AU,
                E_Y_cut=100.0 * ticc.CM2AU,
                K_cut=None,
            ),
            potential=pes,
            reduced_mass=ticc.reduced_mass(mass1=m_KRb, mass2=m_KRb),
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(20.0, 25.0, 60.0, 100.0),
            half_steps=(0.05, 0.5, 1.0),
            n_theta_X=21,
            n_theta_Y=15,
            n_phi=21,
            processes=4,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=system,
            Etot=np.array([1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4, 1.0]) * ticc.CM2AU,
            potential_grid=grid,
            propagation=ticc.Propagation(
                mode="capture",
                memory_mb=512.0,
                device="auto",
                print_verbose=False,
            ),
        )


if __name__ == "__main__":
    result = run()

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    if isinstance(result, ticc.CoupledStatesResult):
        print(ticc.report.k_blocks(blocks=result.blocks))
