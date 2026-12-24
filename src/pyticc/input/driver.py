import runpy
import tomllib
from pathlib import Path
from time import perf_counter, process_time

from loguru import logger

import pyticc.input.diabatic as diabatic
import pyticc.input.electric as electric
import pyticc.input.magnetic as magnetic
import pyticc.input.spin_resolved as spin_resolved
from pyticc.basis.triatom import Triatom
from pyticc.input import triatom
from pyticc.input.common import TomlTable, resolve_path, section
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.diabatic import DiabaticPESWrapper
from pyticc.pes.fortran import load_fortran_diabatic_pes, load_fortran_lambda_pes, load_fortran_pes
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES
from pyticc.result import CoupledStatesResult, ReactiveScatteringResult, ScatteringResult, Timing
from pyticc.scattering.scan import FieldScanResult
from pyticc.system import ScatteringType


def _load_pes(config: TomlTable, base: Path, scattering_type: ScatteringType) -> PESWrapper | DiabaticPESWrapper | LambdaPES | SpinResolvedPES:
    values = section(config, "pes")
    pes_dir = resolve_path(base, values.get("path", "."))
    loader = values.get("loader", "fortran")
    if loader == "python":
        # As with tensor plugins, only load models from trusted inputs.
        return runpy.run_path(str(pes_dir))["pes"]
    if loader == "lambda":
        return load_fortran_lambda_pes(sources=pes_dir)
    if loader != "fortran":
        raise ValueError(f"Unsupported PES loader: {loader!r}")
    if pes_dir.suffix == ".toml":
        return load_fortran_pes(sources=pes_dir)
    sources = values.get("sources", ["interaction-PES.f"])
    if isinstance(sources, str):
        sources = [sources]
    source_paths = [resolve_path(pes_dir, source) for source in sources]
    wrapper = resolve_path(pes_dir, values.get("wrapper", "pyticc_wrapper.f90"))
    workdir = resolve_path(pes_dir, values.get("workdir", "."))
    lapack = values.get("lapack", False)
    if scattering_type is ScatteringType.ATOM_DIATOM_DIABATIC:
        return load_fortran_diabatic_pes(source_paths, wrapper, n_state=int(values.get("n_state", 2)), workdir=workdir, lapack=lapack)
    return load_fortran_pes(source_paths, wrapper, workdir=workdir, lapack=lapack)


def _check_quantum_keys(config: TomlTable, prefix: str = "") -> None:
    for key, value in config.items():
        if key.startswith("two_") or key == "nuclear_two_spins":
            raise ValueError(f"Obsolete quantum number {prefix}{key}. Enter physical angular momenta (Jtot, M, Lambda, S, I, jmax, j_values).")
        if isinstance(value, dict):
            _check_quantum_keys(value, f"{prefix}{key}.")
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _check_quantum_keys(item, f"{prefix}{key}.")


def _validate_input_keys(config: TomlTable) -> None:
    """Reject superseded settings before a calculation can ignore them."""
    if "fine_structure" in config:
        raise ValueError("Use [spin] instead of [fine_structure]")
    if "dd_ele_ele_coeff" in config:
        raise ValueError("Root dd_ele_ele_coeff is not supported. Use spin.dd_ele_ele_coeff_au_bohr3 for field-free scattering")
    for side in ("X", "Y"):
        table = config.get("monomer_" + side)
        if isinstance(table, dict) and "zeeman" in table:
            name = ("atom" if side == "X" else "diatom") if "atom" in config else "diatom_" + side
            raise ValueError(f"Set Zeeman constants in [spin.{name}.zeeman]")
    if "spin" in config:
        section(config, "spin")


def _resolve_scattering_type(config: TomlTable) -> ScatteringType:
    _validate_input_keys(config)
    requested = config.get("type", "auto")
    spin = config.get("spin", {})
    if "magnetic" in config and "electric" in config:
        raise ValueError("Simultaneous electric and magnetic fields are not supported")
    pairs = [
        label
        for label, table, x, y in (
            ("A+B", spin, "atom_X", "atom_Y"),
            ("A+BC", config, "atom", "diatom"),
            ("AB+CD", config, "diatom_X", "diatom_Y"),
        )
        if x in table and y in table
    ]
    if len(pairs) != 1:
        raise ValueError("Specify exactly one geometry using spin.atom_X/atom_Y, atom/diatom or diatom_X/diatom_Y")
    pair = pairs[0]
    if "electric" in config or "magnetic" in config:
        field = "electric" if "electric" in config else "magnetic"
        if pair == "A+B":
            raise ValueError(f"A+B does not support {field} scattering")
        selected = ScatteringType(f"{pair}_{field}")
    elif "spin" in config:
        if requested == pair:
            return ScatteringType.SPIN_RESOLVED
        selected = ScatteringType.SPIN_RESOLVED
    elif requested == "A+BC_diabatic" and pair == "A+BC":
        selected = ScatteringType.ATOM_DIATOM_DIABATIC
    else:
        selected = ScatteringType(pair)
    if requested not in ("auto", selected.value):
        raise ValueError(f"Incompatible type {requested!r} for {pair}. Expected {selected.value!r} or 'auto'")
    return selected


def run(
    source: str | Path,
    *,
    base_dir: str | Path | None = None,
    pes: PESWrapper | DiabaticPESWrapper | LambdaPES | SpinResolvedPES | None = None,
) -> ScatteringResult | CoupledStatesResult | FieldScanResult | Triatom | ReactiveScatteringResult:
    """Run a monomer or scattering calculation from a TOML input file.

    Inputs:
        source: Calculation input file.
        base_dir: Original directory for relative paths when running a relocated
            snapshot. Defaults to the directory containing the input file.
        pes: Optional preloaded potential.

    Returns:
        Prepared triatom, scattering result or field scan.
    """
    wall_start = perf_counter()
    cpu_start = process_time()
    input_path = Path(source).expanduser().resolve()
    try:
        with input_path.open("rb") as file:
            config = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"Failed to read PyTICC input {input_path}: {error}") from error

    _check_quantum_keys(config)
    base = input_path.parent if base_dir is None else Path(base_dir).expanduser().resolve()
    if config.get("type") in ("ABC", "A+BCD", "ABC+DE", "A+BC_Delves"):
        _validate_input_keys(config)
        if pes is not None:
            raise ValueError("Triatomic inputs require the potential definitions in [pes]")
        if config["type"] == "A+BC_Delves":
            return triatom.run_delves(config, base)
        return triatom.run(config, base)

    scattering_type = _resolve_scattering_type(config)
    if pes is None and "pes" not in config and scattering_type is ScatteringType.SPIN_RESOLVED:
        raise ValueError("Spin-resolved TOML input requires a PES object through pes=...")
    potential = _load_pes(config, base, scattering_type) if pes is None else pes

    try:
        if scattering_type is ScatteringType.ATOM_DIATOM_ELECTRIC:
            result = electric.run(config, base, potential, atomic=True)
        elif scattering_type in (ScatteringType.ATOM_DIATOM_MAGNETIC, ScatteringType.DIATOM_DIATOM_MAGNETIC):
            if not isinstance(potential, PESWrapper | LambdaPES | SpinResolvedPES):
                raise TypeError(f"Compatible PES required for {scattering_type.value}")
            result = magnetic.run(config, base, potential)
        elif scattering_type is ScatteringType.DIATOM_DIATOM_ELECTRIC and isinstance(potential, PESWrapper | LambdaPES | SpinResolvedPES):
            result = electric.run(config, base, potential)
        elif scattering_type is ScatteringType.ATOM_DIATOM_DIABATIC and isinstance(potential, DiabaticPESWrapper):
            result = diabatic.run(config, base, potential)
        elif scattering_type in (ScatteringType.SPIN_RESOLVED, ScatteringType.ATOM_DIATOM, ScatteringType.DIATOM_DIATOM) and isinstance(
            potential, SpinResolvedPES | PESWrapper | LambdaPES
        ):
            result = spin_resolved.run(config, base, potential)
        else:
            raise TypeError(f"Incompatible PES type {type(potential).__name__} for calculation type {scattering_type.value!r}")
    finally:
        if pes is None and hasattr(potential, "close"):
            potential.close()

    total_timing = Timing(wall_seconds=perf_counter() - wall_start, cpu_seconds=process_time() - cpu_start)
    logger.info(f"Calculation complete: total {total_timing}")
    return result
