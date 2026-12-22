"""Generate the OH and He–OH operators once before running either calculation."""

from pathlib import Path

from pyticc.tensor import derive


def main() -> None:
    """Export the angular kernels and their derivations beside this script."""
    output = Path(__file__).with_name("results")

    if all((output / name / "plugin.toml").is_file() for name in ("lambda_cd", "relative_so")):
        print(f"Using existing plugins in {output}")
        return

    # OH(2Π) centrifugal corrections to Λ doubling.
    distortion = derive(
        basis="HundCaseA",
        operator={
            "p_distortion": "-p_D/2 * anti(N**2, hc(E(-2)*T(2,N,S)[+2]))",
            "q_distortion": "q_D/2 * anti(N**2, hc(E(-2)*T(2,N,N)[+2]))",
        },
    )
    distortion.export(path=output / "lambda_cd")

    # He–OH relative orbital angular momentum coupled to the OH electron spin.
    spin_orbit = derive(basis="AtomDiatom_FS", operator="xi(R)*dot(L,S_Y)")
    spin_orbit.export(path=output / "relative_so")


if __name__ == "__main__":
    main()
