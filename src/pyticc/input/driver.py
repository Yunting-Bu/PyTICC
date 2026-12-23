import runpy
import tomllib
from pathlib import Path
from time import perf_counter, process_time

from loguru import logger

import pyticc.input.atom_diatom as atom_diatom
import pyticc.input.diabatic as diabatic
import pyticc.input.diatom_diatom as diatom_diatom
import pyticc.input.electric as electric
import pyticc.input.magnetic as magnetic
import pyticc.input.spin_resolved as spin_resolved
from pyticc.basis.triatom import TriatomBasis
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


def _resolve_scattering_type(config: TomlTable) -> ScatteringType:
    type_value = str(config.get("type", "auto"))
    if "magnetic" in config and "electric" in config:
        raise ValueError("Simultaneous electric and magnetic fields are not supported")
    if "magnetic" in config:
        spin_table = config.get("spin", config.get("fine_structure", {}))
        if not isinstance(spin_table, dict):
            spin_table = {}
        atom_diatom = ("atom" in config and "diatom" in config) or ("atom" in spin_table and "diatom" in spin_table)
        diatom_diatom = ("diatom_X" in config and "diatom_Y" in config) or ("diatom_X" in spin_table and "diatom_Y" in spin_table)
        if atom_diatom == diatom_diatom:
            raise ValueError("Magnetic input must specify exactly one of atom+diatom or diatom_X+diatom_Y")
        selected_magnetic = ScatteringType.ATOM_DIATOM_MAGNETIC if atom_diatom else ScatteringType.DIATOM_DIATOM_MAGNETIC
        if type_value not in ("auto", selected_magnetic.value):
            raise ValueError(f"Incompatible type {type_value!r} for magnetic scattering")
        if "spin" not in config and "fine_structure" not in config:
            raise ValueError("Magnetic input requires [spin] or [fine_structure] monomer sections")
        return selected_magnetic
    if "electric" in config and "atom" in config and "diatom" in config:
        if type_value not in ("auto", "A+BC", "A+BC_electric"):
            raise ValueError("Incompatible type for atom-diatom electric scattering")
        return ScatteringType.ATOM_DIATOM_ELECTRIC
    if "electric" in config and "diatom_X" in config and "diatom_Y" in config:
        if "spin" not in config and "fine_structure" not in config:
            raise ValueError("AB+CD_electric requires [spin.diatom_X] and [spin.diatom_Y] fine-structure sections")
        return ScatteringType.DIATOM_DIATOM_ELECTRIC
    if "spin" in config or "fine_structure" in config:
        if "electric" in config:
            raise ValueError("Combined external-field and spin-resolved input is not implemented for this geometry")
        return ScatteringType.SPIN_RESOLVED
    if type_value in ("auto", ScatteringType.ATOM_DIATOM.value):
        if "electric" in config:
            return ScatteringType.ATOM_DIATOM_ELECTRIC
        if type_value == ScatteringType.ATOM_DIATOM.value or ("atom" in config and "diatom" in config):
            return ScatteringType.ATOM_DIATOM
        if "diatom_X" in config and "diatom_Y" in config:
            return ScatteringType.DIATOM_DIATOM
        raise ValueError("Cannot infer TOML scattering geometry; provide atom/diatom, diatom_X/diatom_Y, or [spin]")
    try:
        selected = ScatteringType(type_value)
    except ValueError as error:
        supported = ", ".join(value.value for value in ScatteringType)
        raise ValueError(f"Unsupported TOML type {type_value!r}; supported: auto, {supported}") from error
    if selected is ScatteringType.SPIN_RESOLVED:
        raise ValueError("spin_resolved requires a [spin] or [fine_structure] TOML section")
    return selected


def run(
    source: str | Path,
    *,
    base_dir: str | Path | None = None,
    pes: PESWrapper | DiabaticPESWrapper | LambdaPES | SpinResolvedPES | None = None,
) -> ScatteringResult | CoupledStatesResult | FieldScanResult | TriatomBasis | ReactiveScatteringResult:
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

    base = input_path.parent if base_dir is None else Path(base_dir).expanduser().resolve()
    if config.get("type") in ("ABC", "A+BCD", "ABC+DE", "A+BC_Delves"):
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
        if scattering_type is ScatteringType.ATOM_DIATOM and isinstance(potential, PESWrapper):
            result = atom_diatom.run(config, base, potential)
        elif scattering_type is ScatteringType.ATOM_DIATOM_ELECTRIC:
            result = electric.run(config, base, potential, atomic=True)
        elif scattering_type in (ScatteringType.ATOM_DIATOM_MAGNETIC, ScatteringType.DIATOM_DIATOM_MAGNETIC):
            if not isinstance(potential, PESWrapper | LambdaPES | SpinResolvedPES):
                raise TypeError(f"Compatible PES required for {scattering_type.value}")
            result = magnetic.run(config, base, potential)
        elif scattering_type is ScatteringType.DIATOM_DIATOM and isinstance(potential, PESWrapper):
            result = diatom_diatom.run(config, base, potential)
        elif scattering_type is ScatteringType.DIATOM_DIATOM_ELECTRIC and isinstance(potential, PESWrapper | LambdaPES | SpinResolvedPES):
            result = electric.run(config, base, potential)
        elif scattering_type is ScatteringType.ATOM_DIATOM_DIABATIC and isinstance(potential, DiabaticPESWrapper):
            result = diabatic.run(config, base, potential)
        elif scattering_type is ScatteringType.SPIN_RESOLVED and isinstance(potential, SpinResolvedPES | PESWrapper | LambdaPES):
            result = spin_resolved.run(config, base, potential)
        else:
            raise TypeError(f"Incompatible PES type {type(potential).__name__} for calculation type {scattering_type.value!r}")
    finally:
        if pes is None and hasattr(potential, "close"):
            potential.close()

    total_timing = Timing(wall_seconds=perf_counter() - wall_start, cpu_seconds=process_time() - cpu_start)
    logger.info(f"Calculation complete: total {total_timing}")
    return result
