"""Run a reduced end-to-end H2O-H2 scattering smoke calculation."""

import sys
from pathlib import Path

import numpy as np

import pyticc as ticc


def h2_potential(r: np.ndarray) -> np.ndarray:
    """Evaluate the reference extended-Rydberg H2 monomer potential in Hartree."""
    distance = np.asarray(r, dtype=np.float64) * ticc.AU2ANG
    displacement = distance - 0.7414
    energy_ev = -4.747 * (1.0 + 3.961 * displacement + 4.064 * displacement**2 + 3.574 * displacement**3) * np.exp(-3.961 * displacement)
    return (energy_ev + 4.747) * 0.036749322480854656


def h2o_radau_potential(
    total_pes: ticc.TotalPES,
    masses: tuple[float, float, float],
    coordinates: np.ndarray,
) -> np.ndarray:
    """Evaluate the reference H2O PES from corrected Radau coordinates."""
    cartesian = ticc.radau_triatom_cartesian(coordinates, masses)
    bonds = np.stack(
        (
            np.linalg.norm(cartesian[0] - cartesian[1], axis=0),
            np.linalg.norm(cartesian[1] - cartesian[2], axis=0),
            np.linalg.norm(cartesian[2] - cartesian[0], axis=0),
        )
    )
    return total_pes(bonds)


def main() -> None:
    """Prepare reduced monomer bases, project the Yu PES, and propagate once."""
    if len(sys.argv) != 2:
        raise SystemExit("Usage: uv run python example/H2OH2_Yu/python_run.py /path/to/TICC/AB+CDE")

    pes_root = Path(sys.argv[1]).expanduser().resolve()
    example_root = Path(__file__).parent
    short_range = pes_root / "PES" / "h2oh2_shortrange_Yu"
    long_range = pes_root / "PES" / "h2oh2_longrange_Yu"
    interaction = ticc.load_fortran_triatom_diatom_cartesian_pes(
        (
            short_range / "h2h2o_coordinates.f",
            short_range / "h2h2o_nnpes.f90",
            long_range / "spl.f",
            long_range / "long_interactions.f",
            long_range / "get_mult_polar_disp.f",
        ),
        example_root / "pes" / "pyticc_wrapper.f90",
        masses=(1.00782503223, 15.99491461957, 1.00782503223, 1.00782503223, 1.00782503223),
        atom_order=(3, 4, 1, 0, 2),
        energy_scale=ticc.CM2AU,
        workdir=pes_root,
        lapack=True,
        legacy=True,
    )
    h2o_total = ticc.load_fortran_total_pes(
        (pes_root / "H2Opotential.f",),
        example_root / "pes" / "h2o_wrapper.f90",
        workdir=pes_root,
    )

    try:
        mass_h, mass_o = ticc.element_masses_au("H", "O")
        h2o_masses = (mass_h, mass_o, mass_h)
        h2o = ticc.prepare_Triatom(
            potential=lambda coordinates: h2o_radau_potential(h2o_total, h2o_masses, coordinates),
            r=((1.2, 2.8), (1.2, 2.8)),
            n_dvr=(16, 16),
            n_podvr=(1, 1),
            vmax=(0, 0),
            masses=h2o_masses,
            equilibrium=(1.77, 1.77, float(np.deg2rad(107.74))),
            n_theta=6,
            j1max=1,
            j2max=0,
            tmax=0,
            exchange_parity=1,
            Kmax=0,
        )
        h2 = ticc.prepare_Diatom(
            h2_potential,
            r=(0.8, 2.5),
            n_dvr=24,
            n_podvr=1,
            vmax=0,
            jmax=0,
            mass=ticc.reduced_mass(mass_h, mass_h),
        )
        system = ticc.build_ScattSystem(
            h2o,
            h2,
            Jtot=0,
            system_parity=1,
            channel=ticc.ChannelSpec(
                exchange_parity_X=1,
                exchange_parity_Y=1,
                E_X_cut=100.0 * ticc.CM2AU,
                E_Y_cut=100.0 * ticc.CM2AU,
            ),
            potential=interaction,
            reduced_mass=ticc.reduced_mass(2.0 * mass_h + mass_o, 2.0 * mass_h),
        )
        potential_grid = ticc.prepare_potential(
            system,
            boundaries=(8.0, 8.4),
            half_steps=(0.1,),
            n_beta_X=3,
            n_gamma_X=4,
            n_alpha_Y=4,
            n_beta_Y=3,
            memory_mb=64.0,
        )
        result = ticc.solve(
            system,
            np.array([50.0]) * ticc.CM2AU,
            potential_grid,
            ticc.Propagation(device="cpu", memory_mb=128.0),
        )
    finally:
        h2o_total.close()
        interaction.close()

    if not isinstance(result, ticc.ScatteringResult):
        raise RuntimeError("Reduced H2O-H2 calculation did not return an S matrix")
    scattering_matrix = result.Smat[0]
    unitarity_error = np.linalg.norm(scattering_matrix.conj().T @ scattering_matrix - np.eye(scattering_matrix.shape[0]))
    print(f"channels: {result.basis.n_channel}")
    print(f"open channels at 50 cm^-1: {scattering_matrix.shape[0]}")
    print(f"||S^dagger S-I||: {unitarity_error:.6e}")
    print("This reduced short-range smoke calculation is not a converged physical result.")


if __name__ == "__main__":
    main()
