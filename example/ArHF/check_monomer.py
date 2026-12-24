"""Inspect the HF levels used by the Ar + HF TOML example before scattering."""

import tomllib
from contextlib import closing
from pathlib import Path

import pyticc as ticc


def main() -> None:
    """Print the HF rovibrational energies relative to the ground state."""
    directory = Path(__file__).resolve().parent / "parameter"
    with (directory / "input.toml").open("rb") as file:
        config = tomllib.load(file)

    surface = config["pes"]
    pes_dir = directory / surface["path"]
    sources = [pes_dir / source for source in surface["sources"]]

    # Load atomic masses in atomic units.
    m_H = ticc.element_mass_au(symbol=config["diatom"][0])
    m_F = ticc.element_mass_au(symbol=config["diatom"][1])
    basis = config["basis"]
    basis["r"] = tuple(basis["r"])

    # Load the potential energy surface.
    with closing(
        ticc.load_fortran_pes(
            sources=sources, wrapper=pes_dir / surface["wrapper"], workdir=pes_dir / surface["workdir"]
        )
    ) as pes:
        # Prepare the diatomic basis.
        HF = ticc.prepare_diatom(
            potential=pes.monomer_Y, mass=ticc.reduced_mass(mass1=m_H, mass2=m_F), **basis
        )
    print(ticc.report.rovib_levels(basis=HF))


if __name__ == "__main__":
    main()
