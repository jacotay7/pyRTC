"""First steps from a pip install: ``pyrtc-demo`` and ``pyrtc-init``.

Both use the config of ``examples/synthetic_shwfs``, which the wheel installs
as a data file, so there is one copy to maintain.
"""

import argparse
from importlib import metadata
from pathlib import Path
import time

import numpy as np
import yaml

import pyrtc
from pyrtc.manager import RTCManager
from pyrtc.streams import clear_shms, open_stream
from pyrtc.logging_utils import add_logging_cli_args, configure_logging_from_args

EXAMPLE_CONFIG = "examples/synthetic_shwfs/config.yaml"
STREAM_PREFIX = "demo_"

_INIT_HEADER = """\
# pyrtc system config, written by pyrtc-init. It simulates a Shack-Hartmann
# system, so it runs without hardware. To use your own, replace class_name and
# the settings of the wfs, wfc and psf sections.
#
#   pyrtc-validate-config {name}
#   pyrtc-manager-gui {name}
#
# The loop starts without an interaction matrix, so it applies no correction.
# Measure one with the loop's compute_im function, save it with
# save_im("im.npy"), and add "im_file: im.npy" to the loop section.
"""


def load_example_config() -> dict:
    """Return the synthetic SHWFS config, ready to use from any directory."""

    path = Path(pyrtc.__file__).resolve().parents[1] / EXAMPLE_CONFIG  # a checkout
    if not path.is_file():
        files = metadata.files("pyrtcao") or []
        path = next(
            (Path(file.locate()) for file in files if file.as_posix().endswith(EXAMPLE_CONFIG)),
            path,
        )
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    # These name files relative to the example's directory. The classes are
    # built in, and the interaction matrix is measured.
    for section in config.values():
        section.pop("class_file", None)
    config["manager"].pop("component_files", None)
    config["loop"].pop("im_file", None)
    return config


def _prefix_streams(config: dict, prefix: str) -> dict[str, str]:
    """Rename every stream, so that a demo cannot disturb a running system."""

    names = {}
    for section in config.values():
        for direction in ("input_streams", "output_streams"):
            for key, name in section.get(direction, {}).items():
                section[direction][key] = names.setdefault(name, prefix + name)
    return names


def run_demo(duration: float, *, prefix: str = STREAM_PREFIX) -> tuple[float, float]:
    """Calibrate and close the loop of the synthetic system.

    Returns the RMS of the slopes with the loop open and closed. A
    ``duration`` of 0 runs until Ctrl+C.
    """

    config = load_example_config()
    names = _prefix_streams(config, prefix)
    clear_shms(names.values())

    def _residual(signal, samples=100):
        frames = [signal.read_new(timeout=10.0) for _ in range(samples)]
        return float(np.sqrt(np.mean(np.square(frames))))

    try:
        with RTCManager.from_config(config, mode="soft") as manager:
            print("Starting a simulated Shack-Hartmann system ...")
            manager.start()
            loop = manager.get_component("loop")
            loop.stop()
            print(f"Calibrating with {loop.im_method} ...")
            loop.compute_im()

            with open_stream(names["signal"], readonly=True) as signal:
                open_rms = closed_rms = _residual(signal)
                print(f"Loop open:    residual slopes {open_rms:.4f}")
                loop.start()
                streams = " ".join(names[s] for s in ("wfs", "signal_2d", "wfc_2d", "psf_long"))
                print(f"Loop closed.  Watch it in another terminal: pyrtc-view {streams}")
                end = time.monotonic() + duration
                try:
                    while True:
                        time.sleep(1.0 if duration <= 0 else min(1.0, duration))
                        closed_rms = _residual(signal)
                        strehl = float(manager.get_component("psf").strehl_ratio)
                        print(
                            f"Loop closed:  residual slopes {closed_rms:.4f}  Strehl {strehl:.3f}"
                        )
                        if 0 < duration and time.monotonic() >= end:
                            break
                except KeyboardInterrupt:
                    pass
    finally:
        clear_shms(names.values())
    return open_rms, closed_rms


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a simulated adaptive-optics loop; needs no hardware and no files."
    )
    parser.add_argument(
        "--duration", type=float, default=10.0, help="Seconds to run closed loop (0: until Ctrl+C)"
    )
    add_logging_cli_args(parser)
    args = parser.parse_args(argv)
    args.log_level = args.log_level or "WARNING"
    configure_logging_from_args(args, app_name="pyrtc-demo", component_name="demo")

    open_rms, closed_rms = run_demo(args.duration)
    print(f"Residual slopes went from {open_rms:.4f} to {closed_rms:.4f}.")
    print("Next: pyrtc-init my_system.yaml writes this system's config for you to edit.")
    return 0


def init_main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Write a working config of a simulated system to start from."
    )
    parser.add_argument("path", nargs="?", default="config.yaml", help="File to write")
    args = parser.parse_args(argv)

    path = Path(args.path)
    if path.exists():
        parser.error(f"{path} exists; choose another name")
    config = load_example_config()
    config["manager"].pop("graph_layout", None)
    text = _INIT_HEADER.format(name=path) + yaml.safe_dump(config, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}. The comments at its top say what to do next.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
