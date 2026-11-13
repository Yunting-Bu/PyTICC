import hashlib
import shutil
import tempfile
import tomllib
from pathlib import Path
from typing import cast

import numpy as np
from loguru import logger

import pyticc as ticc
from pyticc.propagation.grid import build_radial_sectors

ELECTRIC_STRENGTH = 0.0
M = 0
LMAX = 25
PES_FILES = (
    "interaction-PES.f",
    "pyticc_wrapper.f90",
    "weights.txt-23",
    "biases.txt-23",
    "rhf.dat",
    "alpha1.dat",
    "alpha2.dat",
    "dipole.dat",
    "data_coeff_d.dat",
)


def _cached_potential(
    system: ticc.ScattSystem,
    pes_dir: Path,
    cache_root: Path,
    boundaries: tuple[float, ...],
    half_steps: tuple[float, ...],
    **quadrature: int | bool,
) -> ticc.PotentialGrid:
    """Prepare or reload this scalar ArHF electric-SF potential grid.

    The fingerprint covers PODVR bond lengths, propagation and angular grids,
    and all ArHF PES source/data files. Channel selections, collision energies,
    worker counts and electric strength do not change this field-free PES.
    A completed cache is published by renaming a staging directory only after
    all files have been written. Existing cache generations are preserved.

    Inputs:
        system: ScattSystem - electric-SF atom-diatom system
        pes_dir: Path - directory containing PES_FILES
        cache_root: Path - directory for fingerprint-named cache generations
        boundaries, half_steps: tuple[float,...] - propagation grids in bohr
        quadrature: int | bool - prepare_potential angular orders and processes

    Returns:
        grid: PotentialGrid - raw Hartree values indexed as
            (R,r,theta_r,theta_R,delta), backed by a read-only memory map
    """
    radial = cast(ticc.DiatomElectricBasis, system.monomer_Y).grids
    settings = tuple(sorted((name, value) for name, value in quadrature.items() if name != "processes"))
    digest = hashlib.sha256(repr((1, boundaries, half_steps, settings)).encode())
    digest.update(np.asarray(radial, dtype="<f8").tobytes())
    for name in PES_FILES:
        digest.update(name.encode())
        digest.update((pes_dir / name).read_bytes())
    key = digest.hexdigest()
    directory = cache_root / key
    if not directory.exists():
        grid = ticc.prepare_potential(system, boundaries, half_steps, **quadrature)
        cache_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".writing-", dir=cache_root))
        try:
            values = cast(np.ndarray, grid.values)
            logger.info(f"Saving potential grid: {directory}, {values.nbytes / 1024**3:.3f} GiB")
            np.save(staging / "values.npy", grid.values, allow_pickle=False)
            np.savez(
                staging / "grids.npz",
                boundaries=grid.boundaries,
                half_steps=grid.half_steps,
                radial_points=grid.radial_points,
                coordinate_names=np.array([name for name, _ in grid.coordinates]),
                weight_names=np.array([name for name, _ in grid.weights]),
                **{f"coordinate_{name}": array for name, array in grid.coordinates},
                **{f"weight_{name}": array for name, array in grid.weights},
            )
            (staging / "cache.toml").write_text(f'version = 1\nfingerprint = "{key}"\n', encoding="utf-8")
            staging.rename(directory)
            logger.info(f"Potential grid saved: {directory}")
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    else:
        logger.info(f"Reusing saved potential grid: {directory}")
    return _load_potential(directory)


def _load_potential(directory: Path) -> ticc.PotentialGrid:
    """Read one completed scalar cache without loading the full PES into RAM.

    Inputs:
        directory: Path - cache generation containing cache.toml, grids.npz
            and values.npy; the latter has axes (R,r,theta_r,theta_R,delta)

    Returns:
        grid: PotentialGrid - scalar electric-SF grid in atomic units
    """
    with (directory / "cache.toml").open("rb") as stream:
        metadata = tomllib.load(stream)
    if metadata["version"] != 1 or metadata["fingerprint"] != directory.name:
        raise ValueError(f"Incompatible potential-grid cache: {directory}")
    with np.load(directory / "grids.npz", allow_pickle=False) as data:
        boundaries = tuple(float(value) for value in data["boundaries"])
        half_steps = tuple(float(value) for value in data["half_steps"])
        return ticc.PotentialGrid(
            boundaries=boundaries,
            half_steps=half_steps,
            sectors=build_radial_sectors(boundaries, half_steps),
            radial_points=data["radial_points"],
            scattering_type=ticc.ScatteringType.ATOM_DIATOM_ELECTRIC,
            coordinates=tuple((str(name), data[f"coordinate_{name}"]) for name in data["coordinate_names"]),
            weights=tuple((str(name), data[f"weight_{name}"]) for name in data["weight_names"]),
            values=np.load(directory / "values.npy", mmap_mode="r", allow_pickle=False),
        )


def main() -> None:
    """Run one exact Electric-SF Ar-HF scattering calculation."""
    example_dir = Path(__file__).parent
    pes_dir = example_dir.parent / "ArHF/pes"
    response_file = example_dir / "pes/HF_ele.csv"
    pes = ticc.load_fortran_pes(
        [pes_dir / "interaction-PES.f"],
        pes_dir / "pyticc_wrapper.f90",
        workdir=pes_dir,
    )

    mass_Ar, mass_H, mass_F = ticc.element_masses_au("Ar", "H", "F")
    mass_HF = ticc.reduced_mass(mass_H, mass_F)
    mass_ArHF = ticc.reduced_mass(mass_Ar, mass_H + mass_F)
    electric_HF = ticc.prepare_DiatomElectric(
        pes.monomer_Y,
        response_file,
        r=(0.75, 6.55),
        n_dvr=50,
        electric_strength=ELECTRIC_STRENGTH,
        n_podvr=8,
        jmax=25,
        M=M,
        lmax=LMAX,
        mass=mass_HF,
    )

    system = ticc.build_ScattSystem(
        ticc.AtomSpec(),
        electric_HF,
        M=M,
        lmax=LMAX,
        channel=ticc.ChannelSpec(E_Y_cut=2000.0 * ticc.CM2AU),
        potential=pes,
        reduced_mass=mass_ArHF,
    )
    potential_grid = _cached_potential(
        system,
        pes_dir,
        example_dir / "potential_cache",
        (2.0, 15.0, 25.0, 40.0),
        (0.002, 0.005, 0.01),
        n_theta_r=25,
        n_theta_R=25,
        n_delta=100,
        processes=8,
    )
    result = ticc.solve(
        system,
        np.array([41.5105]) * ticc.CM2AU,
        potential_grid,
        ticc.Propagation(memory_mb=1024.0, device="cpu", print_verbose=True),
    )

    print("\nElectric-SF channels:")
    print(ticc.report.channels(result.basis))
    print("\nOpen/closed channels:")
    print(ticc.report.open_closed(result.basis, result.Etot))
    print("\nS-matrix:")
    print(ticc.report.smatrix(result))


if __name__ == "__main__":
    main()
