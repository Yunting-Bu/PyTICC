"""Run a laptop-sized version of the paper's para-H2O rotational test.

This is a regression calculation, not a converged reproduction of the paper's
integral cross sections. It keeps every channel open to H2O(2_20) at 50 cm-1
for J=0 while retaining the full nine-dimensional Yu interaction PES. The
result is checked against a same-basis Fortran run and separately compared with
the stored, converged calculation from the paper.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from python_run import h2_potential, h2o_radau_potential

import pyticc as ticc
from pyticc.basis.channel import ChannelBasis
from pyticc.scattering.energy_transfer.triatom_diatom import build_hamiltonian

STATE_LABELS = {
    (0, 0): "0_00",
    (1, 0): "1_11",
    (2, 0): "2_02",
    (2, 2): "2_20",
    (3, 0): "3_13",
}
PAPER_THRESHOLDS_CM = {
    "0_00": 0.00,
    "1_11": 37.12,
    "2_02": 70.06,
    "2_20": 136.09,
    "3_13": 142.21,
}
INITIAL_STATE = "2_20"
COLLISION_ENERGY_CM = 50.0
FORTRAN_INITIAL_STATE = (2, 5, 0, 0)
SAME_BASIS_FORTRAN_PROBABILITIES = {
    "0_00": 9.072714764e-3,
    "1_11": 8.625955694e-2,
    "2_02": 1.270991984e-3,
    "2_20": 9.033300570e-1,
    "3_13": 6.667933675e-5,
}
SAME_BASIS_FORTRAN_COLLISION_ENERGY_CM = 50.0000290


@dataclass(frozen=True, slots=True)
class _FortranReference:
    """One original-program probability block at a fixed collision energy."""

    total_energy_cm: float
    collision_energy_cm: float
    probabilities: dict[str, float]


def parse_args() -> argparse.Namespace:
    """Parse the external PES root and optional CSV destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pes_root", type=Path, help="root of the reference TICC/AB+CDE source tree")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("paper_minimum_results.csv"),
        help="result table (default: paper_minimum_results.csv beside this script)",
    )
    parser.add_argument(
        "--fortran-output",
        type=Path,
        default=None,
        help="stored original-program output (default: Yu_PES_test/short_PES_data/ipar1J0v0.out)",
    )
    return parser.parse_args()


def _cms_state_labels(path: Path) -> dict[tuple[int, int, int, int], str]:
    """Read spectroscopic labels from the original contracted-state table."""
    labels: dict[tuple[int, int, int, int], str] = {}
    with path.open(encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            fields = line.split()
            if len(fields) < 12:
                continue
            j_X, k_a, k_c = (int(fields[index]) for index in range(3))
            t_X, j_Y, v_Y = int(fields[6]), int(fields[10]), int(fields[11])
            labels[(j_X, t_X, v_Y, j_Y)] = f"{j_X}_{k_a}{k_c}"
    return labels


def read_fortran_reference(output: Path, cms: Path) -> _FortranReference:
    """Extract the original J=0 probabilities nearest 50 cm-1 collision energy."""
    state_labels = _cms_state_labels(cms)
    lines = output.read_text(encoding="utf-8").splitlines()
    current_total_energy = float("nan")
    candidates: list[_FortranReference] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if "Energy No." in line and "Total energy:" in line:
            current_total_energy = float(line.split("Total energy:", maxsplit=1)[1].split()[0])
        if "Initial state:" not in line:
            index += 1
            continue
        quantum_numbers = tuple(int(value) for value in re.findall(r"=\s*(-?\d+)", line))
        if quantum_numbers != FORTRAN_INITIAL_STATE:
            index += 1
            continue

        collision_energy = float(lines[index + 1].split(":", maxsplit=1)[1].split()[0])
        probabilities: dict[str, float] = {}
        index += 3
        while index < len(lines) and "The total probability" not in lines[index]:
            fields = lines[index].split()
            if len(fields) == 5:
                final_state = tuple(int(value) for value in fields[:4])
                try:
                    label = state_labels[final_state]
                except KeyError as error:
                    raise RuntimeError(f"Fortran output contains an unknown final state {final_state}") from error
                probabilities[label] = float(fields[4])
            index += 1
        candidates.append(_FortranReference(current_total_energy, collision_energy, probabilities))
        index += 1

    if not candidates:
        raise RuntimeError(f"No H2O(2_20) probability blocks found in {output}")
    reference = min(candidates, key=lambda item: abs(item.collision_energy_cm - COLLISION_ENERGY_CM))
    if abs(reference.collision_energy_cm - COLLISION_ENERGY_CM) > 1.0e-3:
        raise RuntimeError(f"Nearest Fortran collision energy is {reference.collision_energy_cm:.7f} cm^-1")
    if set(reference.probabilities) != set(PAPER_THRESHOLDS_CM):
        raise RuntimeError(f"Expected five open Fortran states, but found {tuple(reference.probabilities)}")
    if abs(sum(reference.probabilities.values()) - 1.0) > 1.0e-7:
        raise RuntimeError("Stored Fortran probabilities do not sum to one")
    return reference


def load_potentials(pes_root: Path) -> tuple[ticc.PESWrapper, ticc.TotalPES]:
    """Compile or load the Yu interaction and POKAZATEL monomer adapters."""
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
    try:
        h2o_total = ticc.load_fortran_total_pes(
            (pes_root / "H2Opotential.f",),
            example_root / "pes" / "h2o_wrapper.f90",
            workdir=pes_root,
        )
    except Exception:
        interaction.close()
        raise
    return interaction, h2o_total


def build_system(
    interaction: ticc.PESWrapper,
    h2o_total: ticc.TotalPES,
) -> ticc.ScattSystem:
    """Build the reduced five-channel J=0, positive-parity system."""
    mass_h, mass_o = ticc.element_masses_au("H", "O")
    h2o_masses = (mass_h, mass_o, mass_h)
    h2o = ticc.prepare_Triatom(
        potential=lambda coordinates: h2o_radau_potential(h2o_total, h2o_masses, coordinates),
        r=((0.9, 4.5), (0.9, 4.5)),
        n_dvr=(32, 32),
        n_podvr=(3, 3),
        vmax=(2, 2),
        masses=h2o_masses,
        equilibrium=(1.77, 1.77, float(np.deg2rad(107.74))),
        n_theta=18,
        j1max=8,
        j2max=3,
        tmax=2,
        exchange_parity=1,
        Kmax=0,
    )
    h2 = ticc.prepare_Diatom(
        h2_potential,
        r=(0.8, 2.5),
        n_dvr=32,
        n_podvr=1,
        vmax=0,
        jmax=0,
        mass=ticc.reduced_mass(mass_h, mass_h),
    )
    return ticc.build_ScattSystem(
        h2o,
        h2,
        Jtot=0,
        system_parity=1,
        channel=ticc.ChannelSpec(
            exchange_parity_X=1,
            exchange_parity_Y=1,
            E_X_cut=150.0 * ticc.CM2AU,
            E_Y_cut=1.0 * ticc.CM2AU,
        ),
        potential=interaction,
        reduced_mass=ticc.reduced_mass(2.0 * mass_h + mass_o, 2.0 * mass_h),
    )


def channel_labels(system: ticc.ScattSystem) -> tuple[str, ...]:
    """Map the deliberately retained contracted states to spectroscopic labels."""
    if not isinstance(system.basis, ChannelBasis):
        raise TypeError("The paper-minimum calculation requires a field-free channel basis")
    labels: list[str] = []
    for channel in system.basis:
        key = (channel.mis_X.j, channel.mis_X.t)
        try:
            labels.append(STATE_LABELS[key])
        except KeyError as error:
            raise RuntimeError(f"Unexpected reduced-basis H2O state {key}") from error
    if set(labels) != set(PAPER_THRESHOLDS_CM):
        raise RuntimeError(f"Expected the four paper states, but constructed {labels}")
    return tuple(labels)


def write_results(
    output: Path,
    system: ticc.ScattSystem,
    labels: tuple[str, ...],
    result: ticc.ScatteringResult,
    paper_fortran: _FortranReference,
    potential_seconds: float,
    total_seconds: float,
    radial_points: int,
    quadrature_points: int,
) -> tuple[float, float, float, float]:
    """Validate the result and write one compact transition table."""
    if not isinstance(system.basis, ChannelBasis):
        raise TypeError("The paper-minimum calculation requires a field-free channel basis")
    open_indices = result.open_channel_indices[0]
    open_labels = tuple(labels[int(index)] for index in open_indices)
    if set(open_labels) != set(PAPER_THRESHOLDS_CM):
        raise RuntimeError(f"Expected five open channels, but found {open_labels}")

    Smat = result.Smat[0]
    unitarity_error = float(np.linalg.norm(Smat.conj().T @ Smat - np.eye(Smat.shape[0])))
    if not np.isfinite(unitarity_error) or unitarity_error > 1.0e-8:
        raise RuntimeError(f"S matrix failed the unitarity check: {unitarity_error:.3e}")

    initial_open = open_labels.index(INITIAL_STATE)
    initial_global = int(open_indices[initial_open])
    initial_channel = system.basis[initial_global]
    collision_energy = COLLISION_ENERGY_CM * ticc.CM2AU
    wave_number_sq = 2.0 * float(system.reduced_mass) * collision_energy
    degeneracy = (2 * initial_channel.mis_X.j + 1) * (2 * initial_channel.mis_Y.j + 1)
    partial_prefactor = np.pi / (degeneracy * wave_number_sq)

    rows: list[dict[str, object]] = []
    inelastic_probability = 0.0
    same_basis_fortran_inelastic_probability = sum(
        probability for label, probability in SAME_BASIS_FORTRAN_PROBABILITIES.items() if label != INITIAL_STATE
    )
    paper_fortran_inelastic_probability = sum(probability for label, probability in paper_fortran.probabilities.items() if label != INITIAL_STATE)
    for final_open, final_global in enumerate(open_indices):
        final_label = open_labels[final_open]
        channel = system.basis[int(final_global)]
        s_probability = float(abs(Smat[final_open, initial_open]) ** 2)
        delta_minus_s = (1.0 if final_open == initial_open else 0.0) - Smat[final_open, initial_open]
        partial_cross_section = float(partial_prefactor * abs(delta_minus_s) ** 2)
        if final_open != initial_open:
            inelastic_probability += s_probability
        threshold_cm = float((channel.E_int - system.basis.E_int[0]) / ticc.CM2AU)
        paper_threshold = PAPER_THRESHOLDS_CM[final_label]
        same_basis_fortran_probability = SAME_BASIS_FORTRAN_PROBABILITIES[final_label]
        paper_fortran_probability = paper_fortran.probabilities[final_label]
        same_basis_probability_error = s_probability - same_basis_fortran_probability
        paper_probability_error = s_probability - paper_fortran_probability
        rows.append(
            {
                "initial_state": INITIAL_STATE,
                "final_state": final_label,
                "j_X": channel.mis_X.j,
                "t_X_zero_based": channel.mis_X.t,
                "threshold_cm-1": f"{threshold_cm:.8f}",
                "paper_threshold_cm-1": f"{paper_threshold:.8f}",
                "threshold_error_cm-1": f"{threshold_cm - paper_threshold:.8f}",
                "collision_energy_cm-1": f"{COLLISION_ENERGY_CM:.8f}",
                "S_probability": f"{s_probability:.12e}",
                "same_basis_fortran_S_probability": f"{same_basis_fortran_probability:.12e}",
                "same_basis_probability_error": f"{same_basis_probability_error:.12e}",
                "paper_fortran_S_probability": f"{paper_fortran_probability:.12e}",
                "paper_probability_error": f"{paper_probability_error:.12e}",
                "paper_probability_relative_error": f"{paper_probability_error / paper_fortran_probability:.12e}",
                "total_inelastic_probability": "pending",
                "same_basis_fortran_total_inelastic_probability": f"{same_basis_fortran_inelastic_probability:.12e}",
                "same_basis_total_inelastic_probability_error": "pending",
                "paper_fortran_total_inelastic_probability": f"{paper_fortran_inelastic_probability:.12e}",
                "paper_total_inelastic_probability_error": "pending",
                "J0_partial_cross_section_bohr2": f"{partial_cross_section:.12e}",
                "same_basis_fortran_collision_energy_cm-1": f"{SAME_BASIS_FORTRAN_COLLISION_ENERGY_CM:.8f}",
                "paper_fortran_total_energy_cm-1": f"{paper_fortran.total_energy_cm:.8f}",
                "paper_fortran_collision_energy_cm-1": f"{paper_fortran.collision_energy_cm:.8f}",
                "unitarity_error": f"{unitarity_error:.12e}",
                "n_channels": system.basis.n_channel,
                "n_open_channels": len(open_indices),
                "radial_points": radial_points,
                "quadrature_points_per_radial": quadrature_points,
                "potential_wall_seconds": f"{potential_seconds:.6f}",
                "solve_wall_seconds": f"{result.timing.wall_seconds if result.timing else float('nan'):.6f}",
                "total_wall_seconds": f"{total_seconds:.6f}",
            }
        )

    maximum_threshold_error = max(abs(float(row["threshold_error_cm-1"])) for row in rows)
    if maximum_threshold_error > 5.0:
        raise RuntimeError(f"Reduced H2O thresholds drifted by {maximum_threshold_error:.3f} cm^-1")
    if not np.isfinite(inelastic_probability) or inelastic_probability <= 1.0e-12:
        raise RuntimeError(f"No resolved inelastic relaxation: probability={inelastic_probability:.3e}")
    for row in rows:
        row["total_inelastic_probability"] = f"{inelastic_probability:.12e}"
        row["same_basis_total_inelastic_probability_error"] = f"{inelastic_probability - same_basis_fortran_inelastic_probability:.12e}"
        row["paper_total_inelastic_probability_error"] = f"{inelastic_probability - paper_fortran_inelastic_probability:.12e}"
    maximum_same_basis_probability_error = max(abs(float(row["same_basis_probability_error"])) for row in rows)
    maximum_paper_probability_error = max(abs(float(row["paper_probability_error"])) for row in rows)
    if maximum_same_basis_probability_error > 1.0e-6:
        raise RuntimeError(f"Same-basis PyTICC/Fortran probability error reached {maximum_same_basis_probability_error:.3e}")

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return unitarity_error, inelastic_probability, maximum_same_basis_probability_error, maximum_paper_probability_error


def main() -> None:
    """Run and validate the paper-minimum calculation."""
    args = parse_args()
    pes_root = args.pes_root.expanduser().resolve()
    fortran_output = (
        args.fortran_output.expanduser().resolve()
        if args.fortran_output is not None
        else pes_root / "Yu_PES_test" / "short_PES_data" / "ipar1J0v0.out"
    )
    fortran_cms = fortran_output.with_name("paraH2O_paraH2_CMSv0.dat")
    paper_fortran = read_fortran_reference(fortran_output, fortran_cms)
    started = perf_counter()
    interaction, h2o_total = load_potentials(pes_root)
    try:
        system = build_system(interaction, h2o_total)
        labels = channel_labels(system)

        potential_started = perf_counter()
        potential_grid = ticc.prepare_potential(
            system,
            boundaries=(4.5, 6.0, 10.0, 16.0),
            half_steps=(0.25, 0.5, 1.0),
            n_theta=8,
            n_beta_X=5,
            n_gamma_X=6,
            n_alpha_Y=6,
            n_beta_Y=5,
            memory_mb=128.0,
        )
        potential_seconds = perf_counter() - potential_started

        initial_index = labels.index(INITIAL_STATE)
        total_energy = system.basis.E_int[initial_index] + COLLISION_ENERGY_CM * ticc.CM2AU
        hamiltonian = build_hamiltonian(
            system,
            wavefunction_cutoff=1.0e-9,
            contraction_memory_mb=128.0,
            potential_grid=potential_grid,
        )
        result = ticc.solve(
            hamiltonian,
            np.asarray([total_energy]),
            potential_grid.sectors,
            ticc.Propagation(device="cpu", memory_mb=256.0),
        )
    finally:
        h2o_total.close()
        interaction.close()

    if not isinstance(result, ticc.ScatteringResult):
        raise RuntimeError("The exact J=0 calculation did not return a ScatteringResult")
    total_seconds = perf_counter() - started
    quadrature_points = 3 * 3 * 8 * 5 * 6 * 1 * 6 * 5
    unitarity_error, inelastic_probability, maximum_same_basis_probability_error, maximum_paper_probability_error = write_results(
        args.output,
        system,
        labels,
        result,
        paper_fortran,
        potential_seconds,
        total_seconds,
        potential_grid.radial_points.size,
        quadrature_points,
    )

    print(f"channels/open channels: {system.basis.n_channel}/5")
    print(f"radial/quadrature points: {potential_grid.radial_points.size}/{quadrature_points} per radial point")
    print(f"potential/total wall time: {potential_seconds:.3f}/{total_seconds:.3f} s")
    print(f"S-matrix unitarity error: {unitarity_error:.3e}")
    same_basis_fortran_inelastic_probability = 1.0 - SAME_BASIS_FORTRAN_PROBABILITIES[INITIAL_STATE]
    paper_fortran_inelastic_probability = 1.0 - paper_fortran.probabilities[INITIAL_STATE]
    print(
        f"same-basis J=0 inelastic probability from {INITIAL_STATE}: "
        f"PyTICC={inelastic_probability:.6e}, Fortran={same_basis_fortran_inelastic_probability:.6e}"
    )
    print(
        f"paper-basis J=0 inelastic probability from {INITIAL_STATE}: "
        f"reduced PyTICC={inelastic_probability:.6e}, converged Fortran={paper_fortran_inelastic_probability:.6e}"
    )
    print(f"maximum same-basis PyTICC/Fortran probability error: {maximum_same_basis_probability_error:.6e}")
    print(f"maximum reduced/converged-paper probability difference: {maximum_paper_probability_error:.6e}")
    print(f"results: {args.output.expanduser().resolve()}")
    print("PASS: same-basis Fortran implementation regression; paper-basis convergence is reported separately.")


if __name__ == "__main__":
    main()
