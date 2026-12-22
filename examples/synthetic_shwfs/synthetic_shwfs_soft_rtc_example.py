"""Notebook-style synthetic SHWFS soft-RTC example.

This script uses the same YAML file as the hard-RTC example. The only runtime
choice is the manager call itself: ``RTCManager.from_config_file(..., mode="soft")``.
In soft mode, ``manager.get_component(...)`` returns the live Python objects, so
direct syntax like ``loop.gain = 0.1`` is the intended user experience.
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


from pyrtc import Telemetry
from pyrtc.latency import format_latency_report
from pyrtc import RTCManager, clear_shms, open_stream
from pyrtc.calibration import save_calibration
from pyrtc.logging_utils import add_logging_cli_args, configure_logging_from_args, get_logger
from examples.synthetic_shwfs.aotpy_helpers import export_synthetic_session_to_aotpy


logger = get_logger("examples.synthetic_shwfs.soft")
CONFIG_PATH = REPO_ROOT / "examples" / "synthetic_shwfs" / "config.yaml"
DEFAULT_STREAMS = [
    "wfs",
    "wfs_raw",
    "wfc",
    "wfc_2d",
    "signal",
    "signal_2d",
    "psf_short",
    "psf_long",
    "strehl",
    "tiptilt",
    "tiptilt_xy",
]


# %% Command-line interface
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the synthetic SHWFS tutorial in soft-RTC mode."
    )
    parser.add_argument(
        "--duration", type=float, default=15.0, help="Seconds to run before stopping."
    )
    parser.add_argument(
        "--latency-samples",
        type=int,
        default=256,
        help="Number of samples to use for the tutorial manager.latency() example. Set to 0 to disable.",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=1.0,
        help="Seconds between operator-friendly status lines.",
    )
    parser.add_argument(
        "--no-clear-shms",
        action="store_true",
        help="Leave existing pyrtc shared-memory streams in place.",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Skip the IM calibration step and use the analytic starting IM.",
    )
    parser.add_argument(
        "--aotpy",
        action="store_true",
        help="Capture a short telemetry session, export it to AOTPy, and verify readback.",
    )
    add_logging_cli_args(parser)
    return parser


# %% Tutorial helpers
def ensure_synthetic_interaction_matrix(config: dict) -> Path:
    """Write the synthetic system's true response matrix as the loop IM.

    The synthetic WFS generates slopes as ``response @ (disturbance -
    correction)``, so the slopes a DM command produces are ``-response``. With
    that IM the loop converges without a calibration.
    """

    from pyrtc.hardware.synthetic_systems import (
        _default_wfc_layout,
        build_synthetic_shwfs_response_matrix,
    )

    wfs_conf = config["wfs"]
    slopes_conf = config["slopes"]
    output_path = Path(config["loop"]["im_file"])
    num_modes = int(config["wfc"]["num_modes"])

    image_width = int(wfs_conf["width"])
    image_height = int(wfs_conf["height"])
    downsample = int(wfs_conf.get("downsample_factor", 0))
    if downsample > 0:
        image_width //= downsample
        image_height //= downsample

    subap_spacing = int(slopes_conf["sub_ap_spacing"])
    num_regions = min(image_width, image_height) // subap_spacing
    layout = _default_wfc_layout(int(config["wfc"]["num_actuators"]))
    interaction_matrix = -build_synthetic_shwfs_response_matrix(num_regions, num_modes, layout)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(output_path, interaction_matrix.astype(np.float32), "interaction_matrix")
    return output_path


def read_scalar_stream(name: str) -> float:
    stream = open_stream(name)
    return float(np.asarray(stream.read()).ravel()[0])


def format_status_line(start_time: float) -> str:
    signal_stream = open_stream("signal")
    correction_stream = open_stream("wfc")
    residual = np.asarray(signal_stream.read(), dtype=np.float32).ravel()
    correction = np.asarray(correction_stream.read(), dtype=np.float32).ravel()
    residual_rms = float(np.sqrt(np.mean(residual**2))) if residual.size else 0.0
    correction_rms = float(np.sqrt(np.mean(correction**2))) if correction.size else 0.0
    strehl = read_scalar_stream("strehl")
    tiptilt = read_scalar_stream("tiptilt")
    elapsed = time.perf_counter() - start_time
    return (
        f"t={elapsed:5.1f}s "
        f"residual_rms={residual_rms:0.4f} "
        f"correction_rms={correction_rms:0.4f} "
        f"strehl={strehl:0.3f} "
        f"tiptilt={tiptilt:0.3f}"
    )


def log_latency_example(manager: RTCManager, *, samples: int) -> None:
    """Log one formatted manager.latency() example for the tutorial.

    Parameters
    ----------
    manager : RTCManager
        Running manager instance for the tutorial system.
    samples : int
        Number of latency samples to request. Values less than 2 disable the
        example to avoid invalid latency calls.
    """

    if samples < 2:
        logger.info(
            "Skipping manager.latency() tutorial example because latency_samples=%s", samples
        )
        return

    logger.info("Manager latency example: manager.latency(samples=%s)", samples)
    report = manager.latency(samples=samples, show_progress=False)
    for line in format_latency_report(report).splitlines():
        logger.info("%s", line)


# %% Main walkthrough
def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging_from_args(
        args, app_name="pyrtc-synthetic-shwfs", component_name="synthetic_soft_example"
    )

    # Step 1: use the single shared config file and choose soft mode right here.
    manager = RTCManager.from_config_file(CONFIG_PATH, mode="soft")
    config = manager.config

    # Step 2: generate the tiny IM file referenced by that same config.
    im_path = ensure_synthetic_interaction_matrix(config)

    # Step 3: reset the common streams unless the user explicitly wants to reuse them.
    if not args.no_clear_shms:
        clear_shms(DEFAULT_STREAMS)

    logger.info("Synthetic SHWFS soft-RTC tutorial")
    logger.info("Config: %s", CONFIG_PATH)
    logger.info("Manager call: RTCManager.from_config_file(CONFIG_PATH, mode='soft')")
    logger.info("Interaction matrix: %s", im_path)
    logger.info("Viewer: pyrtc-view wfs signal_2d psf_short psf_long --geometry 2x2")

    # Step 4: start the full stack.
    manager.start()

    try:
        # Step 5: in soft mode these are the actual live Python objects.
        loop = manager.get_component("loop")
        wfc = manager.get_component("wfc")

        logger.info(
            "Soft mode returns live objects: loop=%s wfc=%s",
            type(loop).__name__,
            type(wfc).__name__,
        )

        # Methods are also called directly in soft mode.
        wfc.flatten()

        # Step 5b: calibrate the interaction matrix through the live pipeline.
        # The analytic file written above is only a starting point; measuring
        # the IM end-to-end (DOCRIME by default, see loop.im_method) captures
        # the real WFS gain so the integrator actually converges.
        if args.no_calibration:
            logger.info("Skipping IM calibration (--no-calibration)")
        else:
            logger.info(
                "Calibrating IM with %s (%s iterations) — takes a few seconds",
                loop.im_method,
                loop.num_iters_im,
            )
            loop.stop()
            loop.flatten()
            calibration_start = time.perf_counter()
            loop.compute_im()
            logger.info(
                "Calibration finished in %.1fs; closing the loop",
                time.perf_counter() - calibration_start,
            )
            loop.start()

        logger.info("Direct update example: loop.gain = 0.30")
        loop.gain = 0.30
        logger.info("Loop gain is now %0.2f", loop.gain)

        # Give the running system a brief moment to produce stream lineage,
        # then show the manager latency helper once in the tutorial logs.
        time.sleep(1.0)
        log_latency_example(manager, samples=args.latency_samples)

        # Telemetry is an ordinary helper object: capture one or more streams,
        # then reopen the most recent save as NumPy arrays plus timestamps.
        telem = Telemetry(
            {"data_dir": str(REPO_ROOT / "examples" / "synthetic_shwfs" / "telemetry")}
        )
        telem.save(["wfs", "wfc"], 10)
        telemetry_data = telem.read_last_save()
        logger.info(
            "Telemetry example: wfs=%s wfc=%s",
            telemetry_data["wfs"]["frames"].shape,
            telemetry_data["wfc"]["frames"].shape,
        )

        if args.aotpy:
            session_path, exported_path, reopened_system = export_synthetic_session_to_aotpy(
                repo_root=REPO_ROOT,
                config=config,
                config_path=CONFIG_PATH,
                mode_label="soft",
            )
            logger.info(
                "AOTPy export verified: session=%s file=%s wfs=%s loops=%s science_cameras=%s",
                session_path,
                exported_path,
                len(reopened_system.wavefront_sensors),
                len(reopened_system.loops),
                len(reopened_system.scoring_cameras),
            )

        start_time = time.perf_counter()
        next_status = start_time
        while True:
            now = time.perf_counter()
            elapsed = now - start_time
            if now >= next_status:
                logger.info(format_status_line(start_time))
                next_status = now + max(args.status_interval, 0.25)
            if args.duration > 0 and elapsed >= args.duration:
                break
            time.sleep(0.1)
    except KeyboardInterrupt:
        logger.info("Stopping synthetic SHWFS tutorial")
    finally:
        # close() also ends the worker threads and releases stream handles.
        manager.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
