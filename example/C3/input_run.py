from pathlib import Path

import pyticc as ticc


def main() -> None:
    input_file = Path(__file__).resolve().parent / "parameter/input.toml"

    # Run the calculation from the TOML input.
    result = ticc.run(source=input_file)

    # Inspect the retained trimer levels.
    print(ticc.report.rovib_levels(basis=result))


if __name__ == "__main__":
    main()
