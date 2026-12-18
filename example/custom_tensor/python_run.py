"""Use the plugins from generate.py in a model He + OH(2Π) calculation."""

from pathlib import Path

from model import interaction, oh_potential, xi

import pyticc as ticc
from pyticc.plugins import load_plugin


def main() -> None:
    """Calculate OH fine-structure levels and one field-free He–OH scattering block."""
    output = Path(__file__).with_name("outputs")
    mass_he, mass_o, mass_h = ticc.element_masses_au("He", "O", "H")

    # Add the Λ-doubling corrections before diagonalizing the OH Hamiltonian.
    distortion = load_plugin(output / "lambda_cd", {"p_D": 10.0, "q_D": 2.0}, unit="kHz")
    oh = ticc.prepare_diatom_monomer(
        oh_potential,
        r=(1.2, 3.6),
        n_dvr=24,
        n_podvr=2,
        vmax=0,
        mass=ticc.reduced_mass(mass_o, mass_h),
        two_jmax=3,
        two_lambda_abs=2,
        two_S=1,
        constants=ticc.FSConstants.from_unit("cm-1", A=-139.2, B=18.9),
        fs_terms=distortion,
    )
    print(ticc.report.spin_levels(oh))

    # Build channels from the corrected OH levels and add xi(R) L · S_Y.
    spin_orbit = load_plugin(output / "relative_so", {"xi": xi}, unit="cm-1")
    system = ticc.build_ScattSystem(
        ticc.prepare_structureless_atom(),
        oh,
        two_J=3,
        system_parity=1,
        potential=ticc.PESWrapper(interaction=interaction, monomer_Y=oh_potential),
        reduced_mass=ticc.reduced_mass(mass_he, mass_o + mass_h),
        interaction_terms=spin_orbit,
    )
    grid = ticc.prepare_potential(system, (6.0, 7.0), (0.25,), n_theta=10)
    result = ticc.solve(system, [250.0 * ticc.CM2AU], grid, ticc.Propagation(device="cpu"))
    #print(ticc.report.smatrix(result))


if __name__ == "__main__":
    main()
