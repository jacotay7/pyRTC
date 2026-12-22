"""Validate that a built wheel installs and imports in a clean environment."""

import argparse
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger("pyrtc.validate_dist_install")


def add_logging_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Log level override (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )
    return parser


def configure_logging_from_args(args) -> None:
    level_name = str(getattr(args, "log_level", "INFO")).strip().upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        raise ValueError(f"Invalid log level: {args.log_level}")

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def find_built_wheel(dist_dir: Path) -> Path:
    """Return the newest built ``pyrtcao`` wheel in a distribution directory."""

    wheels = sorted(dist_dir.glob("pyrtcao-*.whl"))
    if not wheels:
        raise FileNotFoundError(f"No built wheel matching 'pyrtcao-*.whl' found in {dist_dir}")
    return wheels[-1]


def python_in_venv(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def build_validation_commands(venv_dir: Path, wheel_path: Path) -> list[list[str]]:
    """Construct the commands used to verify a built wheel in a fresh venv.

    The checks run with ``-I``: without it Python looks in the current directory
    first: pip then finds the build metadata in a checkout and skips the wheel as
    already installed, and the checks import the checkout.
    """

    python_exe = str(python_in_venv(venv_dir))
    return [
        [sys.executable, "-m", "venv", str(venv_dir)],
        [python_exe, "-I", "-m", "pip", "install", "--upgrade", "pip"],
        [python_exe, "-I", "-m", "pip", "install", str(wheel_path)],
        [
            python_exe,
            "-I",
            "-c",
            (
                "import importlib.metadata as md; "
                "import pyrtc; "
                "print('built wheel import OK'); "
                "print(md.version('pyrtcao')); "
                "print(sorted(pyrtc.__all__)[:5]); "
                "tops = {f.parts[0] for f in md.files('pyrtcao') if f.suffix == '.py'}; "
                "assert tops == {'pyrtc'}, f'the wheel installs other packages: {tops}'"
            ),
        ],
        [python_exe, "-I", "-m", "pyrtc.scripts.core_compute_bench", "--help"],
    ]


def run_command(command: list[str]) -> None:
    logger.info("Running command: %s", " ".join(command))
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        if completed.stdout:
            logger.error("Command stdout:\n%s", completed.stdout)
        if completed.stderr:
            logger.error("Command stderr:\n%s", completed.stderr)
        raise subprocess.CalledProcessError(
            completed.returncode, command, completed.stdout, completed.stderr
        )
    if completed.stdout:
        logger.info("Command output:\n%s", completed.stdout.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate that the built pyrtcao wheel installs and imports in a clean venv."
    )
    parser.add_argument(
        "--dist-dir", default="dist", help="Directory containing built distribution artifacts"
    )
    parser.add_argument(
        "--venv-dir", default=None, help="Optional explicit virtualenv path to create and keep"
    )
    add_logging_cli_args(parser)
    return parser


def main(argv=None) -> int:
    """Create a temporary or persistent venv and validate the built wheel."""

    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging_from_args(args)

    dist_dir = Path(args.dist_dir).expanduser().resolve()
    wheel_path = find_built_wheel(dist_dir)
    logger.info("Using built wheel %s", wheel_path)

    if args.venv_dir:
        venv_dir = Path(args.venv_dir).expanduser().resolve()
        if venv_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing virtualenv path: {venv_dir}")
        commands = build_validation_commands(venv_dir, wheel_path)
        for command in commands:
            run_command(command)
        logger.info("Validated built wheel using persistent virtualenv %s", venv_dir)
        return 0

    with tempfile.TemporaryDirectory(prefix="pyrtc-wheel-test-") as tmp_dir:
        venv_dir = Path(tmp_dir) / "venv"
        commands = build_validation_commands(venv_dir, wheel_path)
        for command in commands:
            run_command(command)
        logger.info("Validated built wheel using temporary virtualenv %s", venv_dir)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
