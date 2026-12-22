from pathlib import Path

import pyticc as ticc


def main() -> None:
    input_file = Path(__file__).resolve().parent / "parameter/input.toml"

    # Run the calculation from the TOML input.
    result = ticc.run(source=input_file)

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    print(ticc.report.smatrix(result=result, energy_indices=0))


if __name__ == "__main__":
    main()
