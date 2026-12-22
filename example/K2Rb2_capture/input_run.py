from pathlib import Path

import pyticc as ticc


def main() -> None:
    # Run the calculation from the TOML input.
    result = ticc.run(source=Path(__file__).resolve().parent / "parameter/input.toml")

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    if isinstance(result, ticc.CoupledStatesResult):
        print(ticc.report.k_blocks(blocks=result.blocks))


if __name__ == "__main__":
    main()
