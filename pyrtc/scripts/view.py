"""Command-line entrypoint for the pyrtc mosaic viewer."""

import argparse
import re
import sys

import numpy as np

from pyrtc.logging_utils import add_logging_cli_args, configure_logging_from_args
import pyrtc.utils as utils

from . import viewer_helpers as _viewer_helpers


_INSTALL_HINT = (
    "pyrtc-view requires viewer dependencies (qtpy and a Qt6 binding such as PySide6). "
    "Install with: pip install pyrtcao[viewer]"
)

_compute_window_size = _viewer_helpers.compute_window_size
_normalize_frame = _viewer_helpers.normalize_frame
_read_shm_metadata = _viewer_helpers.read_shm_metadata
_resolve_grid = _viewer_helpers.resolve_grid
_split_targets_and_limits = _viewer_helpers.split_targets_and_limits


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for live SHM viewing."""

    parser = argparse.ArgumentParser(description="View a pyrtc shared-memory stream in real time.")
    parser.add_argument(
        "items",
        nargs="+",
        help=(
            "One or more SHM names to display. For backward compatibility you can still append "
            "optional vmin and vmax values at the end, for example: pyrtc-view signal_2d -1 1"
        ),
    )
    parser.add_argument("--fps", type=int, default=30, help="Refresh rate in frames per second")
    parser.add_argument(
        "--affinity",
        type=int,
        default=None,
        help="Pin the viewer to this CPU core (default: not pinned)",
    )
    parser.add_argument(
        "--geometry",
        default="square",
        help="Layout for multiple SHMs: square, row, column, or an explicit grid like 2x3",
    )
    parser.add_argument(
        "--pixel-scale",
        type=float,
        default=12.0,
        help="Approximate window pixels per SHM pixel when auto-sizing the viewer window",
    )
    parser.add_argument(
        "--theme",
        choices=["dark", "light"],
        default="dark",
        help="Viewer theme",
    )
    add_logging_cli_args(parser)
    return parser


def _plain_negative_numbers(argv):
    """Rewrite ``-1e-6`` as ``-0.000001``.

    argparse before Python 3.14 takes a negative number in exponent notation
    for an unknown option.
    """

    rewritten = []
    for token in argv:
        if re.fullmatch(r"-(\d+\.?\d*|\.\d+)[eE][+-]?\d+", token):
            token = np.format_float_positional(float(token), trim="0")
        rewritten.append(token)
    return rewritten


def main(argv=None) -> int:
    """Parse viewer arguments, validate them, and launch the Qt viewer."""

    parser = _build_arg_parser()
    args = parser.parse_args(_plain_negative_numbers(sys.argv[1:] if argv is None else argv))
    logger = configure_logging_from_args(args, app_name="pyrtc-view", component_name="viewer")

    try:
        from .viewer_core import launch_mosaic_viewer
    except ImportError as exc:
        logger.exception("Viewer dependencies are unavailable")
        raise SystemExit(_INSTALL_HINT) from exc

    try:
        shm_names, static_vmin, static_vmax = _split_targets_and_limits(args.items)
        _resolve_grid(len(shm_names), args.geometry)
    except ValueError as exc:
        logger.error("Invalid viewer arguments: %s", exc)
        raise SystemExit(str(exc)) from exc

    if args.affinity is not None:
        utils.set_affinity(args.affinity)
    logger.info(
        "Launching viewer for streams=%s geometry=%s fps=%s", shm_names, args.geometry, args.fps
    )

    try:
        return launch_mosaic_viewer(
            sys.argv,
            shm_names,
            args.fps,
            args.geometry,
            args.pixel_scale,
            static_vmin,
            static_vmax,
            args.theme,
        )
    except ImportError as exc:
        logger.exception("Viewer dependencies are unavailable")
        raise SystemExit(_INSTALL_HINT) from exc


if __name__ == "__main__":
    raise SystemExit(main())
