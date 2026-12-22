"""Check zero-field H2 + HF scattering against full field-free blocks."""

import csv
from collections.abc import Callable
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import TextIO

import numpy as np
from numpy.typing import NDArray

import pyticc as ticc
from pyticc.basis.channel import Channel, ChannelBasis
from pyticc.basis.podvr import build_VibPODVR
from pyticc.propagation.grid import build_radial_sectors
from pyticc.spin.electric_transform import ALabel

CHANNEL_LABELS = ("v_X", "j_X", "v_Y", "j_Y", "j_XY", "L")
TOLERANCE = 2.0e-7


def prepare_monomers(
    potential: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    r: tuple[float, float],
    n_podvr: int,
    mass: float,
    j_values: tuple[int, ...],
    B_cm: float,
) -> tuple[ticc.DiatomFSElectricBasis, ticc.DiatomBasis]:
    """Build the same vibrational ground state and rigid rotor in the two monomer types."""
    vib = build_VibPODVR(ticc.build_SineDVR(*r, 99, mass, potential), n_podvr, vmax=0)
    constants = ticc.FSConstants.from_unit("cm-1", B=B_cm)
    fs = ticc.build_diatom_fs_basis(vib, tuple(2 * j for j in j_values), 0, 0, constants)
    dressed = ticc.build_DiatomFSElectricBasis(ticc.build_spin_monomer(fs), electric_strength=0.0)

    j = np.arange(max(j_values) + 1)
    energies = vib.energies[:, None] + constants.B * j * (j + 1)
    wavefunctions = np.repeat(vib.wavefunctions[:, :, None], j.size, axis=2)
    ordinary = ticc.DiatomBasis(
        ticc.RovibBasis(vib.grids, energies, wavefunctions), energy_zero=float(vib.energies[0])
    )
    return dressed, ordinary


def internal_label(transform: ticc.ElectricTransformBasis, a: ALabel) -> tuple[int, int, int, int, int]:
    """Read the two vibrational and rotational labels and their coupled angular momentum."""
    X = transform.monomer_X.blocks[a.beta_X.block]
    Y = transform.monomer_Y.blocks[a.beta_Y.block]
    assert X.v is not None and Y.v is not None and a.beta_X.tau == a.beta_Y.tau == 0
    return X.v, X.two_f // 2, Y.v, Y.two_f // 2, a.two_fXY // 2


def ordinary_label(channel: Channel) -> tuple[int, int, int, int, int]:
    """Return the same internal label from an ordinary AB+CD channel."""
    assert channel.mis_X.v is not None and channel.mis_Y.v is not None
    return channel.mis_X.v, channel.mis_X.j, channel.mis_Y.v, channel.mis_Y.j, channel.j_couple


def evaluate(
    system: ticc.ScattSystem,
    field_free: dict[tuple[int, int], ticc.ScattSystem],
    grid: ticc.PotentialGrid,
    transform: ticc.ElectricTransformBasis,
    energies_cm: NDArray[np.float64],
    propagation: ticc.Propagation,
    output: TextIO | None = None,
) -> tuple[dict[tuple[float, int, int], tuple[int, float]], dict[float, float]]:
    r"""Compare S elementwise in the coupled |(j_X j_Y) j_XY, L; JM> basis.

    Formula:
        S_zero,c = U_open S_zero U_open^T,
        S_free,c = C_open S_free C_open^T, C = T^T B_free.
        T and B_free use the same ordered BF rows. Within each complete
        (J,P) block their overlap C reorders the SF labels and aligns phases.
        The open submatrices retain thresholds strictly below the total energy.
    """
    energies = energies_cm * ticc.CM2AU
    # Both paths use the same raw five-dimensional scalar PES and the same PODVR grids.
    assert system.scattering_type is not None
    zero = ticc.solve(system, energies, replace(grid, scattering_type=system.scattering_type), propagation)
    assert isinstance(zero, ticc.ScatteringResult)
    U, T = transform.U, transform.Tt
    coupled_labels = [(*internal_label(transform, ch.a), ch.l) for ch in transform.coupled]
    coupled_E = np.array(
        [
            transform.monomer_X.blocks[ch.a.beta_X.block].energies[ch.a.beta_X.tau]
            - transform.monomer_X.energy_zero
            + (
                transform.monomer_Y.blocks[ch.a.beta_Y.block].energies[ch.a.beta_Y.tau]
                - transform.monomer_Y.energy_zero
            )
            for ch in transform.coupled
        ]
    )
    coupled_blocks = np.array([(ch.two_J, ch.parity) for ch in transform.coupled])
    off_block = np.any(coupled_blocks[:, None, :] != coupled_blocks[None, :, :], axis=2)
    S_coupled = []
    off_block_errors = {}
    for energy_cm, energy, opened, S in zip(
        energies_cm, energies, zero.open_channel_indices, zero.Smat, strict=True
    ):
        open_coupled = coupled_E < energy
        U_open = U[:, opened]
        assert np.count_nonzero(open_coupled) == opened.size
        np.testing.assert_allclose(U_open[~open_coupled], 0.0, atol=1e-13, rtol=0.0)
        S_c = U_open @ S @ U_open.T
        off_block_errors[float(energy_cm)] = float(np.max(np.abs(S_c[off_block]), initial=0.0))
        S_coupled.append(S_c)

    writer = csv.writer(output, lineterminator="\n") if output is not None else None
    if writer is not None:
        writer.writerow(
            (
                "Etot_cm-1",
                "J",
                "parity",
                *(f"{name}_in" for name in CHANNEL_LABELS),
                *(f"{name}_out" for name in CHANNEL_LABELS),
                "S_zero_re",
                "S_zero_im",
                "S_field_free_re",
                "S_field_free_im",
                "abs_delta_S",
            )
        )

    errors = {}
    for (J, P), reference in field_free.items():
        free = ticc.solve(reference, energies, grid, propagation)
        assert isinstance(free, ticc.ScatteringResult) and isinstance(free.basis, ChannelBasis)
        rows = [i for i, ch in enumerate(transform.bf) if (ch.two_J, ch.parity) == (2 * J, P)]
        cols = np.flatnonzero(np.all(coupled_blocks == (2 * J, P), axis=1))
        positions = {(*ordinary_label(ch), ch.K): i for i, ch in enumerate(free.basis)}
        order = [
            positions[(*internal_label(transform, transform.bf[i].a), transform.bf[i].two_K // 2)]
            for i in rows
        ]
        assert len(set(order)) == len(rows) == cols.size == free.basis.n_channel

        # Check the label permutation separately from the numerical phase overlap.
        free_labels = [(*ordinary_label(ch), round(ell)) for ch, ell in zip(free.basis, free.L, strict=True)]
        free_by_label = {label: i for i, label in enumerate(free_labels)}
        field_free_order = [free_by_label[coupled_labels[i]] for i in cols]
        np.testing.assert_allclose(coupled_E[cols], free.basis.E_int[field_free_order], atol=1e-13, rtol=0.0)
        C = T[np.ix_(rows, cols)].T @ free.asymptotic_transform[order]
        np.testing.assert_allclose(np.abs(C[:, field_free_order]), np.eye(cols.size), atol=1e-12, rtol=0.0)

        for energy_cm, energy, opened, S_free, S_c in zip(
            energies_cm, energies, free.open_channel_indices, free.Smat, S_coupled, strict=True
        ):
            open_rows = np.flatnonzero(coupled_E[cols] < energy)
            open_cols = cols[open_rows]
            np.testing.assert_array_equal(np.sort(np.asarray(field_free_order)[open_rows]), opened)
            C_open = C[np.ix_(open_rows, opened)]
            S_zero = S_c[np.ix_(open_cols, open_cols)]
            S_free_aligned = C_open @ S_free @ C_open.T
            delta = np.abs(S_zero - S_free_aligned)
            errors[float(energy_cm), J, P] = (opened.size, float(np.max(delta, initial=0.0)))
            if writer is not None:
                for outgoing, incoming in np.ndindex(delta.shape):
                    z, f = S_zero[outgoing, incoming], S_free_aligned[outgoing, incoming]
                    writer.writerow(
                        (
                            energy_cm,
                            J,
                            P,
                            *coupled_labels[open_cols[incoming]],
                            *coupled_labels[open_cols[outgoing]],
                            f"{z.real:.16e}",
                            f"{z.imag:.16e}",
                            f"{f.real:.16e}",
                            f"{f.imag:.16e}",
                            f"{delta[outgoing, incoming]:.8e}",
                        )
                    )
    return errors, off_block_errors


def test_h2hf_zero_field() -> None:
    """Run the two solvers at two radial resolutions and emit the fine-grid comparison."""
    example_dir = Path(__file__).resolve().parents[2] / "example/H2HF_electric"
    pes_dir = example_dir / "pes"
    pes = ticc.load_fortran_pes([pes_dir / "pesh2hf.f"], pes_dir / "pyticc_wrapper.f90", workdir=pes_dir)
    assert pes.monomer_X is not None and pes.monomer_Y is not None
    mass_H, mass_F = ticc.element_masses_au("H", "F")
    j_H2, j_HF = (0, 2), (0, 1, 2)
    dressed_X, ordinary_X = prepare_monomers(
        pes.monomer_X, (0.4, 3.5), 5, ticc.reduced_mass(mass_H, mass_H), j_H2, 60.853
    )
    dressed_Y, ordinary_Y = prepare_monomers(
        pes.monomer_Y, (0.7, 4.7), 3, ticc.reduced_mass(mass_H, mass_F), j_HF, 20.559
    )
    settings = dict(potential=pes, reduced_mass=ticc.reduced_mass(2.0 * mass_H, mass_H + mass_F))
    Jmax = 1
    lmax = Jmax + max(j_H2) + max(j_HF)
    system = ticc.build_ScattSystem(dressed_X, dressed_Y, two_M=0, lmax=lmax, **settings)
    assert isinstance(system.basis, ticc.FSElectricChannelBasis)
    transform = ticc.build_electric_transform(dressed_X.monomer, dressed_Y.monomer, system.basis)
    field_free = {
        (J, P): ticc.build_ScattSystem(
            ordinary_X,
            ordinary_Y,
            Jtot=J,
            system_parity=P,
            channel=ticc.ChannelSpec(exchange_parity_X=1),
            **settings,
        )
        for J in range(Jmax + 1)
        for P in (-1, 1)
    }
    # At 450 cm^-1 one monomer pair is closed. At 650 cm^-1 every channel is open.
    energies_cm = np.array([450.0, 650.0])
    propagation = ticc.Propagation(device="cpu", inelastic_boundary="adiabatic")
    boundaries = (4.5, 6.5, 10.5, 16.5)
    fine_steps = (0.005, 0.01, 0.0375)
    fine = ticc.prepare_potential(
        field_free[0, 1], boundaries, fine_steps, n_theta_X=6, n_theta_Y=6, n_phi=8, processes=4
    )
    coarse_steps = tuple(2.0 * step for step in fine_steps)
    coarse_sectors = build_radial_sectors(boundaries, coarse_steps)
    coarse_points = np.array(
        [coarse_sectors[0].radial_start, *(R for s in coarse_sectors for R in (s.radial_mid, s.radial_end))]
    )
    np.testing.assert_allclose(coarse_points, fine.radial_points[::2], atol=2e-14, rtol=0.0)
    coarse = replace(
        fine,
        half_steps=coarse_steps,
        sectors=coarse_sectors,
        radial_points=coarse_points,
        values=fine.take(fine.radial_points[::2]),
    )

    coarse_errors, coarse_off_block = evaluate(
        system, field_free, coarse, transform, energies_cm, propagation
    )
    with StringIO(newline="") as comparison:
        fine_errors, fine_off_block = evaluate(
            system, field_free, fine, transform, energies_cm, propagation, output=comparison
        )
        for energy, error in fine_off_block.items():
            assert error < TOLERANCE and error < coarse_off_block[energy], (
                f"Etot={energy:g} cm^-1: off-block max |S|={error:.3e}"
            )
        for (energy, J, P), (n_open, error) in fine_errors.items():
            coarse_n, coarse_error = coarse_errors[energy, J, P]
            assert n_open == coarse_n
            if energy == energies_cm[-1]:
                assert n_open == field_free[J, P].n_channel
            assert error < TOLERANCE and error < coarse_error, (
                f"Etot={energy:g} cm^-1, J={J}, P={P:+d}: max |ΔS|={error:.3e}"
            )
        comparison.seek(0)
        actual = np.loadtxt(comparison, delimiter=",", skiprows=1)
        baseline = Path(__file__).resolve().parents[1] / "data/h2hf_zero_field.csv"
        expected = np.loadtxt(baseline, delimiter=",", skiprows=1)
        np.testing.assert_allclose(actual, expected, atol=TOLERANCE, rtol=0)
