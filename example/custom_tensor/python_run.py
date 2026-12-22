"""Use the plugins from generate.py in a model He + OH(2Π) calculation."""

from pathlib import Path

if __package__:
    from .pes.model import interaction, oh_potential, xi
else:
    from pes.model import interaction, oh_potential, xi

import pyticc as ticc
from pyticc.plugins import load_plugin


def run() -> ticc.ScatteringResult:
    """Calculate OH fine-structure levels and one field-free He–OH scattering block."""
    output = Path(__file__).with_name("results")

    # Load atomic masses in atomic units.
    m_He = ticc.element_mass_au(symbol="He")
    m_O = ticc.element_mass_au(symbol="O")
    m_H = ticc.element_mass_au(symbol="H")

    # Add the Λ-doubling corrections before diagonalizing the OH Hamiltonian.
    distortion = load_plugin(path=output / "lambda_cd", parameters={"p_D": 10.0, "q_D": 2.0}, unit="kHz")

    # Prepare the monomers.
    He = ticc.prepare_atom()
    OH = ticc.prepare_diatom_monomer(
        potential=oh_potential,
        r=(1.2, 3.6),
        n_dvr=24,
        n_podvr=2,
        vmax=0,
        mass=ticc.reduced_mass(mass1=m_O, mass2=m_H),
        two_jmax=3,
        two_lambda_abs=2,
        two_S=1,
        constants=ticc.FSConstants.from_unit(unit="cm-1", A=-139.2, B=18.9),
        fs_terms=distortion,
    )

    # Build channels from the corrected OH levels and add xi(R) L · S_Y.
    spin_orbit = load_plugin(path=output / "relative_so", parameters={"xi": xi}, unit="cm-1")

    # Build the scattering system.
    system = ticc.build_ScattSystem(
        monomer_X=He,
        monomer_Y=OH,
        two_J=3,
        system_parity=1,
        potential=ticc.PESWrapper(interaction=interaction, monomer_Y=oh_potential),
        reduced_mass=ticc.reduced_mass(mass1=m_He, mass2=m_O + m_H),
        interaction_terms=spin_orbit,
    )

    # Evaluate the potential on the propagation grid.
    grid = ticc.prepare_potential(system=system, boundaries=(6.0, 7.0), half_steps=(0.25,), n_theta=10)

    # Propagate and match the scattering solutions.
    result = ticc.solve(
        problem=system,
        Etot=[250.0 * ticc.CM2AU],
        potential_grid=grid,
        propagation=ticc.Propagation(device="cpu"),
    )
    return result


if __name__ == "__main__":
    result = run()

    # Inspect the monomer levels and scattering result.
    print(ticc.report.spin_levels(basis=result.basis.monomer_Y))
    print(ticc.report.smatrix(result=result))
