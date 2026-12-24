"""H2 + HF scattering in a static electric field."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc

ROOT = Path(__file__).resolve().parent


def run(field_kv_cm: float = 50.0) -> ticc.ScatteringResult:
    """Solve the M = 0 block with para-H2 and a polar HF rotor."""
    # Load atomic masses in atomic units.
    m_H = ticc.element_mass_au(symbol="H")
    m_F = ticc.element_mass_au(symbol="F")

    # Load the potential energy surface.
    with closing(thing=ticc.load_fortran_pes(sources=ROOT / "pes/pes.toml")) as pes:
        # Prepare the field-free monomer basis.
        H2 = ticc.prepare_diatom(
            potential=pes.monomer_X,
            r=(0.4, 3.5),
            n_dvr=99,
            n_podvr=5,
            vmax=0,
            mass=ticc.reduced_mass(mass1=m_H, mass2=m_H),
            j_values=(0, 2),
            constants=ticc.FSConstants.from_unit(unit="cm-1", B=60.853),
        )
        HF = ticc.prepare_diatom(
            potential=pes.monomer_Y,
            r=(0.7, 4.7),
            n_dvr=99,
            n_podvr=3,
            vmax=0,
            mass=ticc.reduced_mass(mass1=m_H, mass2=m_F),
            jmax=2,
            constants=ticc.FSConstants.from_unit(unit="cm-1", B=20.559),
        )
        # Only HF has a permanent dipole in this model.
        H2_field = ticc.prepare_electric(
            monomer=H2,
            strength=field_kv_cm,
            unit="kV/cm",
            unit_dipoles=np.zeros((1, 1)),
        )
        HF_field = ticc.prepare_electric(
            monomer=HF,
            response=ROOT / "parameter/HF_ele.csv",
            strength=field_kv_cm,
            unit="kV/cm",
        )

        # Build the scattering system.
        system = ticc.build_system(
            monomer_X=H2_field,
            monomer_Y=HF_field,
            M=0,
            lmax=5,
            potential=pes,
            reduced_mass=ticc.reduced_mass(mass1=2 * m_H, mass2=m_H + m_F),
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(4.5, 6.5, 10.5, 16.5),
            half_steps=(0.025, 0.05, 0.15),
            n_theta_X=6,
            n_theta_Y=6,
            n_phi=8,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            system=system,
            Etot=np.array([450.0, 650.0]) * ticc.CM2AU,
            potential_grid=grid,
            propagation=ticc.Propagation(),
        )


if __name__ == "__main__":
    result = run()

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
