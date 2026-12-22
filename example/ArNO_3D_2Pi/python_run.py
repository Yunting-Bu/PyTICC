"""Ar + NO (²Π)."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc


def run() -> ticc.ScatteringResult:
    """Calculate one Ar + NO(X 2Pi) block on the 3D Teplukhin-Kendrick surface."""
    root = Path(__file__).parent

    # Load the potential energy surface.
    with closing(thing=ticc.load_fortran_lambda_pes(sources=root / "pes" / "pes.toml")) as pes:
        if pes.monomer_Y is None:
            raise RuntimeError("Ar--NO example PES does not provide the isolated NO potential")

        # Load atomic masses in atomic units.
        m_Ar = ticc.element_mass_au(symbol="Ar")
        m_N = ticc.element_mass_au(symbol="N")
        m_O = ticc.element_mass_au(symbol="O")

        # Prepare the monomers.
        Ar = ticc.prepare_atom()
        NO = ticc.prepare_diatom_monomer(
            potential=pes.monomer_Y,
            r=(1.7, 3.2),
            n_dvr=80,
            n_podvr=5,
            vmax=0,
            mass=ticc.reduced_mass(mass1=m_N, mass2=m_O),
            two_jmax=5,
            two_lambda_abs=2,
            two_S=1,
            constants=root / "parameter/constant_2Pi_NO.csv",
        )

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=Ar,
            monomer_Y=NO,
            two_J=1,
            system_parity=1,
            potential=pes,
            reduced_mass=ticc.reduced_mass(mass1=m_Ar, mass2=m_N + m_O),
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(4.0, 7.0, 12.0, 40.0),
            half_steps=(0.05, 0.10, 0.25),
            n_theta=20,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=system,
            Etot=np.arange(10.0, 30.1, 4.0) * ticc.CM2AU,
            potential_grid=grid,
            propagation=ticc.Propagation(),
        )


if __name__ == "__main__":
    result = run()

    # Inspect the monomer levels and scattering result.
    print(ticc.report.spin_levels(basis=result.basis.monomer_Y))
    print(ticc.report.smatrix(result=result))
