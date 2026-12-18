"""Command line entry point for generating user operators."""

import argparse
import tomllib
from pathlib import Path

from pyticc.tensor import Result, derive


def main() -> None:
    """Read a tensor definition and export a validated PyTICC plugin directory."""
    parser = argparse.ArgumentParser(prog="pyticc")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("derive", help="Generate numerical kernels and a Markdown derivation")
    command.add_argument("definition", type=Path)
    command.add_argument("-o", "--output", type=Path)
    command.add_argument("--backend", choices=("auto", "numpy", "jax"), default="auto")
    args = parser.parse_args()
    try:
        with args.definition.open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) not in ({"basis", "operators"}, {"basis", "operator"}):
            raise ValueError("Expected basis and either operator or [operators]")
        result = derive(basis=data["basis"], operator=data.get("operators", data.get("operator")))
        if not isinstance(result, Result):
            raise ValueError("Expected tensor definitions")
        path = result.export(args.output or args.definition.with_suffix(""), backend=args.backend)
    except (OSError, ValueError, AssertionError) as exc:
        parser.error(str(exc))
    print(path)


if __name__ == "__main__":
    main()
