from importlib import import_module


_EXPORTS = {
    "ALPAODM": (".alpao_dm", "ALPAODM"),
    "BMCDM": (".bmc_dm", "BMCDM"),
    "SPECULAInterface": (".specula_interface", "SPECULAInterface"),
    "HCIPyInterface": (".hcipy_interface", "HCIPyInterface"),
    "SpinnakerScienceCamera": (".spinnaker_science_cam", "SpinnakerScienceCamera"),
    "XIMEAWFS": (".ximea_wfs", "XIMEAWFS"),
    "GenICamWFS": (".genicam_camera", "GenICamWFS"),
    "GenICamScienceCamera": (".genicam_camera", "GenICamScienceCamera"),
    "MicroManagerWFS": (".micromanager_camera", "MicroManagerWFS"),
    "MicroManagerScienceCamera": (".micromanager_camera", "MicroManagerScienceCamera"),
    "PIModulator": (".pi_modulator", "PIModulator"),
    "NCPAOptimizer": (".ncpa_optimizer", "NCPAOptimizer"),
    "PIDOptimizer": (".pid_optimizer", "PIDOptimizer"),
    "SyntheticSHWFS": (".synthetic_systems", "SyntheticSHWFS"),
    "SyntheticScienceCamera": (".synthetic_systems", "SyntheticScienceCamera"),
    "SyntheticWFC": (".synthetic_systems", "SyntheticWFC"),
    "LoopOptimizer": (".loop_hyperparams_optimizer", "LoopOptimizer"),
}

__all__ = list(_EXPORTS)


def check_live_setting(camera, setting, roi=None):
    """Refuse a change of frame size or format once a camera is acquiring.

    The image streams keep the size they were created with, and cameras lock
    these settings while they acquire. Moving the ROI is fine, so with ``roi``
    ``(width, height, left, top)`` only a change of size is refused.
    """
    if not getattr(camera, "_acquiring", False):
        return
    if roi is not None and (roi[1], roi[0]) == tuple(camera.data.shape):
        return
    raise RuntimeError(
        f"Cannot change {setting} while the camera is acquiring; change it in the config "
        "and rebuild the component"
    )


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    try:
        module = import_module(module_name, __name__)
    except Exception as exc:
        raise ImportError(
            f"Unable to import pyrtc.hardware.{name}. This usually means the required "
            f"vendor SDK or optional dependency is not installed. Original error: {exc}"
        ) from exc

    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def release_device(component_logger, device, *steps):
    """Run each teardown step of a device, even when an earlier one fails.

    A camera whose acquisition never started, or that was unplugged, refuses
    to stop; it must still be closed, or it stays locked until the process
    exits. Failures are logged, not raised.
    """
    for step in steps:
        try:
            step()
        except Exception as exc:
            component_logger.warning(
                "Closing %s: %s failed: %s", device, getattr(step, "__name__", step), exc
            )


def __dir__():
    return sorted(set(globals()) | set(__all__))
