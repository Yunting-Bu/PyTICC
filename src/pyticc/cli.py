"""Command-line entry point for PyTICC."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

_KNOWN_SUBCOMMANDS = frozenset({"run", "python", "ui", "info", "derive"})


def _version() -> str:
    try:
        return importlib.metadata.version("pyticc")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


def _prepend_venv_bin_to_path() -> None:
    """Ensure the active environment's bin directory is on PATH for build tools like meson/ninja."""
    bin_dir = str(Path(sys.executable).parent)
    current = os.environ.get("PATH", "")
    parts = current.split(os.pathsep) if current else []
    if bin_dir not in parts:
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{current}" if current else bin_dir


def _exec_python(args: Sequence[str]) -> int:
    """Execute the PyTICC environment's Python interpreter with the given arguments."""
    _prepend_venv_bin_to_path()
    cmd = [sys.executable, *args]
    if os.name == "posix":
        os.execv(sys.executable, cmd)
    return subprocess.call(cmd)


def _format_toml_report(result: object, *, include_summary: bool, include_smatrix: bool) -> str:
    """Format a calculation result returned by pyticc.run()."""
    from pyticc import CoupledStatesResult, Triatom, report
    from pyticc.scattering.scan import FieldScanResult

    if isinstance(result, Triatom):
        return report.rovib_levels(basis=result) if include_summary else ""
    sections: list[str] = []
    if include_summary:
        if isinstance(result, FieldScanResult):
            sections.append(report.field_scan(result))
        else:
            sections.append(report.open_closed(result.basis, result.Etot))  # type: ignore[attr-defined]
    if include_smatrix and isinstance(result, CoupledStatesResult):
        for index, block in enumerate(result.blocks):
            sections.append(f"K = {block.block.center_K:g}\n" + report.smatrix(result=result, block_index=index))
    elif include_smatrix:
        sections.append(report.smatrix(result))  # type: ignore[arg-type]
    return "\n\n".join(section for section in sections if section)


def _cmd_run(argv: Sequence[str]) -> int:
    """Run a PyTICC TOML input file or a Python script in the PyTICC environment."""
    # If the target is a .py file, forward all subsequent arguments untouched to the script.
    if argv and not argv[0].startswith("-") and Path(argv[0]).suffix.lower() == ".py":
        script = Path(argv[0])
        if not script.is_file():
            print(f"pyticc: script not found: {script}", file=sys.stderr)
            return 2
        return _exec_python([str(script), *argv[1:]])

    parser = argparse.ArgumentParser(
        prog="pyticc run",
        description="Run a PyTICC TOML input file or a Python script using the PyTICC environment.",
    )
    parser.add_argument("target", type=Path, help="Path to an input.toml file or a .py script")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Write formatted report to a text file (TOML mode)")
    parser.add_argument("--no-summary", action="store_true", help="Omit open/closed channel or field-scan summary (TOML mode)")
    parser.add_argument("--no-smatrix", action="store_true", help="Omit S-matrix table output (TOML mode)")
    parser.add_argument("-q", "--quiet", action="store_true", help="Do not print the report to stdout (useful with --output)")
    args, extra = parser.parse_known_args(argv)

    target: Path = args.target
    suffix = target.suffix.lower()
    if suffix == ".py":
        if not target.is_file():
            print(f"pyticc: script not found: {target}", file=sys.stderr)
            return 2
        return _exec_python([str(target), *extra])

    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")

    if suffix != ".toml":
        parser.error(f"unsupported target {target!s}; expected a .toml input file or .py script")

    if not target.is_file():
        print(f"pyticc: input file not found: {target}", file=sys.stderr)
        return 2

    _prepend_venv_bin_to_path()
    import pyticc

    result = pyticc.run(target)
    text = _format_toml_report(result, include_summary=not args.no_summary, include_smatrix=not args.no_smatrix)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + ("\n" if text and not text.endswith("\n") else ""), encoding="utf-8")
    if text and not args.quiet:
        try:
            print(text)
            sys.stdout.flush()
        except BrokenPipeError:
            # Allow clean termination when piped to tools like `head`.
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
            return 0
    return 0


def _cmd_ui(argv: Sequence[str]) -> int:
    """Launch the optional PyTICC terminal interface."""
    _prepend_venv_bin_to_path()
    if importlib.util.find_spec("pyticc_ui") is None:
        print(
            "pyticc-ui is not installed in this environment.\nInstall it with `./install.sh --ui` or `uv sync --extra ui`.",
            file=sys.stderr,
        )
        return 1
    from pyticc_ui.__main__ import main as ui_main

    old_argv = sys.argv
    try:
        sys.argv = ["pyticc-ui", *argv]
        ui_main()
    finally:
        sys.argv = old_argv
    return 0


def _cmd_derive(argv: Sequence[str]) -> int:
    """Generate numerical kernels and a Markdown derivation from a tensor definition."""
    import tomllib

    from pyticc.tensor import FieldResult, Result, derive

    parser = argparse.ArgumentParser(prog="pyticc derive", description="Generate numerical kernels and a Markdown derivation.")
    parser.add_argument("definition", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--backend", choices=("auto", "numpy", "jax"), default="auto")
    args = parser.parse_args(argv)
    try:
        with args.definition.open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) not in ({"basis", "operators"}, {"basis", "operator"}):
            raise ValueError("Expected basis and either operator or [operators]")
        result = derive(basis=data["basis"], operator=data.get("operators", data.get("operator")))
        if not isinstance(result, (Result, FieldResult)):
            raise ValueError("Expected tensor definitions")
        path = result.export(args.output or args.definition.with_suffix(""), backend=args.backend)
    except (OSError, ValueError, AssertionError) as exc:
        parser.error(str(exc))
    print(path)
    return 0


def _cmd_info(argv: Sequence[str]) -> int:
    """Display environment, JAX device, Fortran toolchain, and UI status."""
    parser = argparse.ArgumentParser(prog="pyticc info", description="Show PyTICC environment and toolchain diagnostics.")
    parser.parse_args(argv)

    _prepend_venv_bin_to_path()
    import jax

    import pyticc
    from pyticc.pes.fortran.compiler import _build_tools

    f2py_ok, meson, ninja, compiler = _build_tools()
    ui_installed = importlib.util.find_spec("pyticc_ui") is not None
    devices = ", ".join(f"{dev.platform}:{dev.id} ({dev.device_kind})" for dev in jax.devices())

    lines = [
        f"PyTICC:   {_version()} ({Path(pyticc.__file__).resolve().parent})",
        f"Python:   {sys.version.split()[0]} ({sys.executable})",
        f"JAX:      {jax.__version__} (backend={jax.default_backend()}, devices=[{devices}])",
        f"Fortran:  compiler={compiler or 'missing'}, meson={meson or 'missing'}, ninja={ninja or 'missing'}, f2py={'ok' if f2py_ok else 'missing'}",
        f"UI:       {'installed (pyticc ui / pyticc-ui)' if ui_installed else 'not installed'}",
    ]
    print("\n".join(lines))
    return 0


def _build_top_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyticc",
        description="PyTICC command-line interface (run TOML inputs, Python scripts, TUI, and environment checks).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  pyticc example/ArHF/parameter/input.toml          Run a TOML input directly\n"
            "  pyticc example/ArHF/python_run.py       Run a Python script with PyTICC's environment\n"
            "  pyticc run input.toml -o report.txt     Run a TOML input and save report\n"
            "  pyticc python -c 'import pyticc'        Invoke PyTICC's Python interpreter directly\n"
            "  pyticc ui [project_or_input.toml]       Launch the terminal interface\n"
            "  pyticc derive model.toml -o model       Generate a tensor plugin and derivation\n"
            "  pyticc info                             Show JAX devices and Fortran build tools"
        ),
    )
    parser.add_argument("-V", "--version", action="version", version=f"pyticc {_version()}")
    parser.add_argument(
        "command",
        nargs="?",
        help="Subcommand (run, python, ui, info, derive) or direct path to a .toml / .py file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the `pyticc` command."""
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in ("-h", "--help", "-V", "--version"):
        _build_top_parser().parse_args(args)
        if not args:
            _build_top_parser().print_help()
        return 0

    head, rest = args[0], args[1:]
    if head == "run":
        return _cmd_run(rest)
    if head == "python":
        return _exec_python(rest)
    if head == "ui":
        return _cmd_ui(rest)
    if head == "derive":
        return _cmd_derive(rest)
    if head == "info":
        return _cmd_info(rest)

    # Shorthand: `pyticc input.toml` or `pyticc script.py [args...]`
    if not head.startswith("-") and (Path(head).suffix.lower() in (".toml", ".py") or Path(head).is_file()):
        return _cmd_run(args)

    if head not in _KNOWN_SUBCOMMANDS:
        print(f"pyticc: unknown command or file: {head!r}\nRun `pyticc --help` for usage.", file=sys.stderr)
        return 2
    return 0


def _entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    _entrypoint()
