"""Run the same model with the plugin paths and coefficients in input.toml."""

from pathlib import Path

from model import interaction, oh_potential

import pyticc as ticc


def main() -> None:
    """Calculate the He–OH scattering matrix using the plugins from generate.py."""
    pes = ticc.PESWrapper(interaction=interaction, monomer_Y=oh_potential)
    result = ticc.run(Path(__file__).with_name("input.toml"), pes=pes)
    print(ticc.report.smatrix(result))


if __name__ == "__main__":
    main()
