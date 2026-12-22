from pathlib import Path

import pyticc as ticc


def main() -> None:
    input_file = Path(__file__).resolve().parent / "parameter/input.toml"

    # Run the calculation from the TOML input.
    result = ticc.run(source=input_file)

    # Inspect the scattering result.
    print(ticc.report.open_closed(basis=result.basis, energies=result.Etot))
    if isinstance(result, ticc.CoupledStatesResult):
        print(ticc.report.k_blocks(blocks=result.blocks))
    else:
        print(ticc.report.smatrix(result=result, energy_indices=0, v=0, j=5, v_prime=0, j_prime=2))


if __name__ == "__main__":
    main()
