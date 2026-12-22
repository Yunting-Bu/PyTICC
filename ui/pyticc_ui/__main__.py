"""Launch the optional terminal frontend."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_project


def main() -> None:
    """Open a saved project, import input.toml, or start with empty inputs."""
    parser = argparse.ArgumentParser(description="PyTICC terminal interface (mouse, keyboard and SSH)")
    parser.add_argument("project", type=Path, nargs="?", help="UI project, example directory, input.toml or .ptsm archive")
    parser.add_argument("--version", action="version", version="pyticc-ui 0.1.0")
    args = parser.parse_args()
    from .app import PyTICCApp

    try:
        project = load_project(args.project) if args.project else None
    except (OSError, ValueError) as error:
        parser.error(str(error))
    PyTICCApp(project).run()


if __name__ == "__main__":
    main()
