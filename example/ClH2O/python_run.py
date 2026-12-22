"""Cl + H₂O."""

from contextlib import closing
from pathlib import Path

import numpy as np

import pyticc as ticc


def h2o_radau_potential(
    total_pes: ticc.TotalPES,
    masses: tuple[float, float, float],
    coordinates: np.ndarray,
) -> np.ndarray:
    """Evaluate the H2O monomer PES from Radau coordinates."""
    cartesian = ticc.radau_triatom_cartesian(coordinates=coordinates, masses=masses)
    bonds = np.stack(
        (
            np.linalg.norm(cartesian[0] - cartesian[1], axis=0),
            np.linalg.norm(cartesian[1] - cartesian[2], axis=0),
            np.linalg.norm(cartesian[2] - cartesian[0], axis=0),
        )
    )
    return total_pes(bonds=bonds)


def run() -> ticc.ScatteringResult:
    """Run a reduced end-to-end Cl + H2O scattering calculation."""
    pes_dir = Path(__file__).with_name("pes")

    # Load atomic masses in atomic units.
    m_H = ticc.element_mass_au(symbol="H")
    m_O = ticc.element_mass_au(symbol="O")
    m_Cl = ticc.element_mass_au(symbol="Cl")
    masses = (m_H, m_O, m_H)

    # Load the potential energy surface.
    with closing(thing=ticc.load_fortran_total_pes(sources=pes_dir / "h2o_pes.toml")) as h2o_total:

        def monomer_potential(coordinates: np.ndarray) -> np.ndarray:
            return h2o_radau_potential(total_pes=h2o_total, masses=masses, coordinates=coordinates)

        # Prepare the monomers.
        Cl = ticc.prepare_atom()
        H2O = ticc.prepare_Triatom(
            potential=monomer_potential,
            r=((1.2, 2.8), (1.2, 2.8)),
            n_dvr=(24, 24),
            n_podvr=(2, 2),
            vmax=(0, 0),
            masses=masses,
            equilibrium=(1.8, 1.8, np.deg2rad(105.0)),
            n_theta=8,
            j1max=2,
            j2max=1,
            tmax=2,
            exchange_parity=1,
        )

    # Load the Cl + H2O interaction.
    with closing(thing=ticc.load_fortran_pes(sources=pes_dir / "pes.toml")) as pes:
        reduced_mass = ticc.reduced_mass(mass1=m_Cl, mass2=2.0 * m_H + m_O)

        # Build the scattering system.
        system = ticc.build_ScattSystem(
            monomer_X=Cl,
            monomer_Y=H2O,
            Jtot=0,
            system_parity=1,
            channel=ticc.ChannelSpec(E_Y_cut=500.0 * ticc.CM2AU),
            potential=pes,
            reduced_mass=reduced_mass,
        )

        # Evaluate the potential on the propagation grid.
        grid = ticc.prepare_potential(
            system=system,
            boundaries=(5.0, 7.0, 10.0),
            half_steps=(0.25, 0.5),
            n_theta_2=5,
            n_phi=6,
        )

        # Propagate and match the scattering solutions.
        return ticc.solve(
            problem=system,
            Etot=np.array([300.0]) * ticc.CM2AU,
            potential_grid=grid,
            propagation=ticc.Propagation(device="cpu"),
        )


if __name__ == "__main__":
    result = run()
    if not isinstance(result, ticc.ScatteringResult):
        raise RuntimeError("Exact Cl + H2O calculation did not return a scattering S matrix")
    smatrix = result.Smat[0]
    unitarity_error = np.linalg.norm(smatrix.conj().T @ smatrix - np.eye(smatrix.shape[0]))

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    print(ticc.report.smatrix(result=result, energy_indices=0))
    print(f"||S^dagger S-I||: {unitarity_error:.3e}")
