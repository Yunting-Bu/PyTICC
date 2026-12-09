"""Compile the external Yu H2O-H2 PES and check its Cartesian PyTICC adapter."""

import sys
from pathlib import Path

import numpy as np

import pyticc as ticc


def main() -> None:
    """Evaluate the stored BAST reference geometries with the Cartesian PES."""
    if len(sys.argv) != 2:
        raise SystemExit("Usage: uv run python example/H2OH2_Yu/benchmark.py /path/to/TICC/AB+CDE")

    pes_root = Path(sys.argv[1]).expanduser().resolve()
    short_range = pes_root / "PES" / "h2oh2_shortrange_Yu"
    long_range = pes_root / "PES" / "h2oh2_longrange_Yu"
    sources = (
        short_range / "h2h2o_coordinates.f",
        short_range / "h2h2o_nnpes.f90",
        long_range / "spl.f",
        long_range / "long_interactions.f",
        long_range / "get_mult_polar_disp.f",
    )
    wrapper = Path(__file__).parent / "pes" / "pyticc_wrapper.f90"
    reference = np.genfromtxt(Path(__file__).parent / "reference.csv", delimiter=",", names=True)
    coordinate_names = ("r1", "r2", "theta", "beta_X", "gamma_X", "r3", "alpha_Y", "beta_Y")

    pes = ticc.load_fortran_triatom_diatom_cartesian_pes(
        sources,
        wrapper,
        masses=(1.00782503223, 15.99491461957, 1.00782503223, 1.00782503223, 1.00782503223),
        atom_order=(3, 4, 1, 0, 2),
        energy_scale=ticc.CM2AU,
        workdir=pes_root,
        lapack=True,
        legacy=True,
    )
    try:
        calculated_blocks = []
        expected_blocks = []
        for separation in np.unique(reference["R"]):
            block = reference[reference["R"] == separation]
            coordinates = np.stack(tuple(block[name] for name in coordinate_names))
            calculated_blocks.append(pes.interaction(float(separation), coordinates))
            expected_blocks.append(block["energy_hartree"])
        calculated = np.concatenate(calculated_blocks)
        expected = np.concatenate(expected_blocks)
    finally:
        pes.close()

    absolute_error = np.max(np.abs(calculated - expected))
    relative_error = np.max(np.abs(calculated - expected) / np.maximum(np.abs(expected), 1.0e-300))
    print(f"maximum absolute error: {absolute_error:.6e} Hartree")
    print(f"maximum relative error: {relative_error:.6e}")
    np.testing.assert_allclose(calculated, expected, rtol=5.0e-10, atol=2.0e-15)


if __name__ == "__main__":
    main()
