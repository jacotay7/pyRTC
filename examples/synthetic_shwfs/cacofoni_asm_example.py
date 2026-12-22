"""Calibrate a synthetic adaptive secondary mirror "on sky" with CACOFONI.

A convex adaptive secondary mirror (ASM) has no focus for a calibration source,
so its interaction matrix (IM) must be measured through the turbulence.
CACOFONI (Zhang et al., AJ 172, 304, doi:10.3847/1538-3881/aeb01c) modulates
every actuator at once, each at its own frequency, and demodulates the
wavefront-sensor telemetry. This example runs the paper's sequence on a
simulated 97-actuator mirror whose actuators need about 10 ms to respond:

1. measure the transfer function, because the mirror is slow;
2. measure a first IM in open loop with a small modulation;
3. close the loop on it at low gain and repeat with a larger modulation;
4. close the loop on the final IM.

The closed-loop repeat pays off on sky, where turbulence reaches into the
modulation band. The synthetic disturbance stays below 2 Hz, so here steps 2 and
3 should score about the same.

A simulator can also switch its turbulence off, so the example first measures a
reference IM that would not exist on sky, and scores every step against it.

Run from the repository root (one to two minutes, no hardware needed)::

    python examples/synthetic_shwfs/cacofoni_asm_example.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pyrtc import RTCManager
from pyrtc.config_schema import read_system_config
from pyrtc.logging_utils import add_logging_cli_args, configure_logging_from_args, get_logger

logger = get_logger("examples.cacofoni")
CONFIG_PATH = Path(__file__).with_name("config.yaml")


# What turns the synthetic system of config.yaml into this one.
OVERRIDES = {
    "wfs": {"dm_time_constant_s": 0.01},  # slow open-loop actuators
    "loop": {
        "im_method": "cacofoni",
        "poke_amp": 0.05,  # modulation amplitude of each mode
        "num_iters_im": 2000,  # frames recorded: 10 s at 200 Hz
        "im_min_frequency": 5.0,  # Hz, above most of the turbulence
        "im_file": "",  # start without an interaction matrix
    },
}


def load_config():
    """Return the synthetic example's config with ``OVERRIDES`` applied."""

    config = read_system_config(CONFIG_PATH)
    for section, values in OVERRIDES.items():
        config[section].update(values)
    return config


def measure_reference(loop, wfs):
    """Measure the IM without turbulence, waiting for the mirror after each poke."""

    saved = {
        name: getattr(loop, name)
        for name in ("im_method", "num_iters_im", "im_settle_frames", "poke_amp")
    }
    disturbance = wfs.modal_amplitudes
    wfs.modal_amplitudes = np.zeros_like(disturbance)
    loop.im_method = "hadamard"
    loop.num_iters_im = 2
    loop.im_settle_frames = 10
    loop.poke_amp = 0.05
    try:
        loop.compute_im()
    finally:
        wfs.modal_amplitudes = disturbance
        for name, value in saved.items():
            setattr(loop, name, value)
    return loop.im.copy()


def relative_error(im, reference):
    return float(np.linalg.norm(im - reference) / np.linalg.norm(reference))


def residual_rms(loop, frames=400):
    """Return the rms of the measured slopes over ``frames`` frames."""

    signal = loop.signal_shm
    count = signal.read_publication().count
    total = 0.0
    for _ in range(frames):
        publication = signal.read_after_publication(count, timeout=5.0)
        count = publication.count
        total += float(np.mean(np.square(publication.payload)))
    return (total / frames) ** 0.5


def run(manager, *, gain=0.2):
    """Run the calibration sequence and return the results as a dict."""

    loop = manager.get_component("loop")
    wfs = manager.get_component("wfs")
    loop.stop()
    results = {}

    logger.info("Reference IM, turbulence off (not possible on sky)")
    reference = measure_reference(loop, wfs)

    logger.info("Step 1: transfer function")
    table = loop.measure_transfer_function(mode=48)
    for hertz, amplitude, phase in table[:: max(1, len(table) // 6)]:
        logger.info(
            "  %5.1f Hz: amplitude %.2f, phase %4.0f deg", hertz, amplitude, np.degrees(phase)
        )

    logger.info("Step 2: open loop, modulation %.3f per mode", loop.poke_amp)
    loop.im_transfer_function = None
    loop.compute_im()
    results["open loop, delay only"] = relative_error(loop.im, reference)
    loop.im_transfer_function = table
    loop.compute_im()
    results["open loop, with transfer function"] = relative_error(loop.im, reference)

    logger.info("Step 3: closed loop at low gain, twice the modulation")
    loop.im_closed_loop_gain = 0.05
    loop.poke_amp *= 2
    loop.compute_im()
    results["closed loop, with transfer function"] = relative_error(loop.im, reference)

    logger.info("Step 4: close the loop on the final IM")
    loop.flatten()
    time.sleep(0.5)
    results["open-loop residual"] = residual_rms(loop)
    loop.gain = gain
    loop.start()
    time.sleep(3.0)
    results["closed-loop residual"] = residual_rms(loop)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", help="Save the final interaction matrix to this file.")
    add_logging_cli_args(parser)
    args = parser.parse_args(argv)
    configure_logging_from_args(args, app_name="pyrtc-cacofoni", component_name="cacofoni")

    manager = RTCManager.from_config(load_config(), config_path=str(CONFIG_PATH), mode="soft")
    with manager:
        manager.start()
        results = run(manager)
        if args.save:
            manager.get_component("loop").save_im(args.save)

    print("\nIM error relative to the turbulence-free reference")
    for name, value in results.items():
        if "residual" not in name:
            print(f"  {name:38s} {100 * value:5.1f} %")
    print("Slope residual (rms)")
    for name in ("open-loop residual", "closed-loop residual"):
        print(f"  {name:38s} {results[name]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
