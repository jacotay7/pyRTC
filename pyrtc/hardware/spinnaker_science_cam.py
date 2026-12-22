"""FLIR/Spinnaker science-camera adapter.

The implementation in this module connects a Spinnaker-compatible camera to the
pyrtc ``ScienceCamera`` abstraction. It applies runtime configuration such as
ROI, exposure, gain, gamma, and pixel format through the vendor API, then
publishes frames into the normal pyrtc science-camera pipeline.
"""

import numpy as np

from pyrtc.hardware import check_live_setting, release_device
from pyrtc.logging_utils import get_logger
from pyrtc.manager import launch_component
from pyrtc.science_camera import ScienceCamera
from pyrtc.utils import require_optional


logger = get_logger(__name__)

# Seconds to wait for the next frame.
FRAME_TIMEOUT = 5


class SpinnakerScienceCamera(ScienceCamera):
    """Science-camera wrapper for cameras exposed through ``rotpy``.

    This adapter is intended for hardware deployments that use the FLIR
    Spinnaker stack. It owns camera startup and shutdown, mirrors pyrtc camera
    settings into the device node map, and converts acquired frames into the
    numpy arrays expected by downstream pyrtc consumers.
    """

    EXTRA_CONFIG_KEYS = (
        "index",
        "bit_depth",
        "binning",
        "exposure",
        "left",
        "top",
        "gain",
        "gamma",
    )

    _acquiring = False

    def __init__(self, conf):
        try:
            feature = "SpinnakerScienceCamera"
            CameraList = require_optional("rotpy.camera", "spinnaker", feature).CameraList
            SpinSystem = require_optional("rotpy.system", "spinnaker", feature).SpinSystem
            super().__init__(conf)

            system = SpinSystem()
            cameras = CameraList.create_from_system(
                system, update_cams=True, update_interfaces=True
            )

            self.index = conf["index"]
            self.camera = cameras.create_camera_by_index(self.index)
            self.camera.init_cam()

            if "bit_depth" in conf:
                self.set_bit_depth(conf["bit_depth"])
            self.camera.camera_nodes.ExposureAuto.set_node_value_from_str("Off", verify=True)
            self.camera.camera_nodes.GainAuto.set_node_value_from_str("Off", verify=True)
            if "binning" in conf:
                self.set_binning(conf["binning"])
            if "exposure" in conf:
                self.set_exposure(conf["exposure"])
            if "top" in conf and "left" in conf and "width" in conf and "height" in conf:
                roi = [conf["width"], conf["height"], conf["left"], conf["top"]]
                self.set_roi(roi)
            if "gain" in conf:
                self.set_gain(conf["gain"])
            if "gamma" in conf:
                self.set_gamma(conf["gamma"])

            self._deliver_newest_frame()
            self.camera.begin_acquisition()
            self._acquiring = True
            self.logger.info("Initialized Spinnaker science camera index=%s", self.index)
        except Exception:
            logger.exception("Failed to initialize Spinnaker science camera")
            self.close()
            raise

        return

    def _deliver_newest_frame(self):
        """Ask the driver for the newest frame instead of the oldest one queued."""
        try:
            mode = self.camera.tl_stream_nodes.StreamBufferHandlingMode
            mode.set_node_value_from_str("NewestOnly", verify=True)
        except Exception as exc:
            self.logger.warning("Frames may lag after a stall; no NewestOnly buffering: %s", exc)

    def set_roi(self, roi):
        try:
            check_live_setting(self, "the ROI size", roi)
            super().set_roi(roi)
            if not self._acquiring:
                self.camera.camera_nodes.OffsetX.set_node_value(0)
                self.camera.camera_nodes.OffsetY.set_node_value(0)
                self.camera.camera_nodes.Height.set_node_value(self.roi_height)
                self.camera.camera_nodes.Width.set_node_value(self.roi_width)
            self.camera.camera_nodes.OffsetX.set_node_value(self.roi_left)
            self.camera.camera_nodes.OffsetY.set_node_value(self.roi_top)
            self.logger.info("Applied Spinnaker ROI %s", roi)
        except Exception:
            self.logger.exception("Failed to apply Spinnaker ROI %s", roi)
            raise
        return

    def set_exposure(self, exposure):
        try:
            super().set_exposure(exposure)
            self.camera.camera_nodes.ExposureTime.set_node_value(exposure, verify=True)
            self.logger.info("Applied Spinnaker exposure=%s", self.exposure)
        except Exception:
            self.logger.exception("Failed to apply Spinnaker exposure=%s", exposure)
            raise
        return

    def set_binning(self, binning):
        try:
            check_live_setting(self, "the binning")
            super().set_binning(binning)
            self.camera.camera_nodes.BinningHorizontal.set_node_value(int(self.binning))
            self.camera.camera_nodes.BinningVertical.set_node_value(int(self.binning))
            self.logger.info("Applied Spinnaker binning=%s", self.binning)
        except Exception:
            self.logger.exception("Failed to apply Spinnaker binning=%s", binning)
            raise
        return

    def set_gain(self, gain):
        try:
            super().set_gain(gain)
            self.camera.camera_nodes.Gain.set_node_value(self.gain)
            self.logger.info("Applied Spinnaker gain=%s", self.gain)
        except Exception:
            self.logger.exception("Failed to apply Spinnaker gain=%s", gain)
            raise
        return

    def set_gamma(self, gamma):
        try:
            super().set_gamma(gamma)
            self.gamma = np.clip(self.gamma, 0.5, 3.9)
            self.camera.camera_nodes.Gamma.set_node_value(self.gamma)
            self.logger.info("Applied Spinnaker gamma=%s", self.gamma)
        except Exception:
            self.logger.exception("Failed to apply Spinnaker gamma=%s", gamma)
            raise
        return

    def set_bit_depth(self, bit_depth):
        try:
            check_live_setting(self, "the bit depth")
            super().set_bit_depth(bit_depth)
            self.camera.camera_nodes.PixelFormat.set_node_value_from_str(
                f"Mono{int(self.bit_depth)}", verify=True
            )
            self.logger.info("Applied Spinnaker bit_depth=%s", self.bit_depth)
        except Exception:
            self.logger.exception("Failed to apply Spinnaker bit_depth=%s", bit_depth)
            raise

        return

    def _to_frame(self, buffer):
        """Return the row-major (Height, Width) buffer as a uint16 [y, x] frame."""

        num_pixels = int(np.prod(self.image_shape))
        for dtype in (np.uint8, np.uint16):
            if len(buffer) == num_pixels * np.dtype(dtype).itemsize:
                return (
                    np.frombuffer(buffer, dtype=dtype).reshape(self.image_shape).astype(np.uint16)
                )
        raise ValueError(
            f"Spinnaker frame has {len(buffer)} bytes; expected (height, width) = "
            f"{self.image_shape} in an unpacked 8-bit or 16-bit mono format"
        )

    def expose(self):

        image = self.camera.get_next_image(timeout=FRAME_TIMEOUT)
        if image is None:
            raise TimeoutError(f"Spinnaker camera {self.index}: no frame in {FRAME_TIMEOUT} s")
        try:
            buffer = image.get_image_data()  # a copy
        finally:
            # The camera cannot reuse the buffer, or stop, until it is released.
            image.release()
        self.data = self._to_frame(buffer)
        super().expose()

        return

    def close(self, *args, **kwargs):
        if getattr(self, "_closed", False):
            return
        component_logger = getattr(self, "logger", logger)
        try:
            super().close(*args, **kwargs)
        finally:
            camera = getattr(self, "camera", None)
            if camera is not None:
                release_device(
                    component_logger,
                    "the Spinnaker camera",
                    camera.end_acquisition,
                    camera.deinit_cam,
                    camera.release,
                )
                component_logger.info("Closed Spinnaker science camera")

        return


if __name__ == "__main__":
    launch_component(SpinnakerScienceCamera, "psf", start=True)
