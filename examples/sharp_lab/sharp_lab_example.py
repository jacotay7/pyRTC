"""Run the SHARP lab bench (XIMEA WFS, ALPAO DM, FLIR science camera).

One script covers both wavefront sensors and both runtime modes::

    python sharp_lab_example.py --wfs shwfs --mode soft
    python sharp_lab_example.py --wfs pywfs --mode hard

In soft mode ``manager.get_component(...)`` returns the live objects, so
parameters are plain attributes. In hard mode each component runs in its own
process and the manager returns a control proxy with ``get_property``,
``set_property`` and ``run``. Calibration files are read from ``calib/`` next
to the config.
"""

# %% Imports
import argparse
import sys
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from pyrtc import RTCManager, clear_shms, open_stream
from pyrtc.logging_utils import add_logging_cli_args, configure_logging_from_args, get_logger
from pyrtc.streams import expected_output_shm_specs_for_config


logger = get_logger("examples.sharp_lab")
CONFIG_PATHS = {
    "shwfs": Path(__file__).with_name("config_shwfs.yaml"),
    "pywfs": Path(__file__).with_name("config_pywfs.yaml"),
}


# %% CLI
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the SHARP lab bench.")
    parser.add_argument("--wfs", choices=sorted(CONFIG_PATHS), default="shwfs")
    parser.add_argument("--mode", choices=("soft", "hard"), default="soft")
    parser.add_argument(
        "--config", type=Path, default=None, help="Use this config instead of the one for --wfs."
    )
    parser.add_argument("--gain", type=float, default=0.1, help="Loop gain to set.")
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Seconds to run before stopping (0 runs until Ctrl+C).",
    )
    parser.add_argument(
        "--status-interval", type=float, default=1.0, help="Seconds between status lines."
    )
    parser.add_argument(
        "--no-clear-shms", action="store_true", help="Reuse any existing SHM blocks."
    )
    add_logging_cli_args(parser)
    return parser


def format_status_line(streams: dict, start_time: float) -> str:
    def _rms(name):
        values = np.asarray(streams[name].read(), dtype=np.float32)
        return float(np.sqrt(np.mean(values**2)))

    def _scalar(name):
        return float(np.asarray(streams[name].read()).ravel()[0])

    return (
        f"t={time.perf_counter() - start_time:5.1f}s "
        f"residual_rms={_rms('signal'):0.4f} "
        f"correction_rms={_rms('wfc'):0.4f} "
        f"strehl={_scalar('strehl'):0.3f} "
        f"tiptilt={_scalar('tiptilt'):0.3f}"
    )


# %% Main walkthrough
def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging_from_args(
        args, app_name="pyrtc-sharp-lab", component_name=f"sharp_lab_{args.wfs}_{args.mode}"
    )

    config_path = args.config or CONFIG_PATHS[args.wfs]
    manager = RTCManager.from_config_file(config_path, mode=args.mode)
    if not args.no_clear_shms:
        clear_shms(list(expected_output_shm_specs_for_config(manager.config)))

    logger.info("SHARP lab bench: config=%s mode=%s", config_path, args.mode)
    logger.info("Viewer: pyrtc-view wfs signal_2d psf_short psf_long --geometry 2x2")

    manager.start()
    try:
        loop = manager.get_component("loop")
        wfc = manager.get_component("wfc")
        if args.mode == "soft":
            loop.gain = args.gain
            logger.info("Loop gain is now %s", loop.gain)
            wfc.flatten()
        else:
            loop.set_property("gain", args.gain)
            logger.info("Remote loop gain is now %s", loop.get_property("gain"))
            wfc.run("flatten")

        config = manager.config
        streams = {
            "signal": open_stream(config["loop"]["input_streams"]["signal"], readonly=True),
            "wfc": open_stream(config["loop"]["output_streams"]["wfc"], readonly=True),
            "strehl": open_stream(config["psf"]["output_streams"]["strehl"], readonly=True),
            "tiptilt": open_stream(config["psf"]["output_streams"]["tiptilt"], readonly=True),
        }
        start_time = time.perf_counter()
        while True:
            logger.info(format_status_line(streams, start_time))
            remaining = args.duration - (time.perf_counter() - start_time)
            if args.duration > 0 and remaining <= 0:
                break
            interval = max(args.status_interval, 0.25)
            time.sleep(min(interval, remaining) if args.duration > 0 else interval)
    except KeyboardInterrupt:
        logger.info("Stopping the SHARP lab example")
    finally:
        # close() also ends the worker threads and releases stream handles.
        manager.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
