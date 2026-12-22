import importlib
import sys
import types

import numpy as np
import pytest


def test_ximea_wfs_init_and_controls(monkeypatch):
    from testsupport import private_stream

    fake_wfs_module = importlib.import_module("pyrtc.wavefront_sensor")
    monkeypatch.setattr(fake_wfs_module, "create_stream", private_stream)

    class _Camera:
        def __init__(self):
            self.params = {}
            self.opened = None
            self.started = False
            self.stopped = False
            self.closed = False

        def open_device_by(self, mode, serial):
            self.opened = (mode, serial)

        def set_param(self, key, value):
            self.params[key] = value

        def start_acquisition(self):
            self.started = True

        def stop_acquisition(self):
            self.stopped = True

        def close_device(self):
            self.closed = True

        def get_image(self, _img):
            return None

    class _Image:
        def get_image_data_numpy(self):
            return np.ones((8, 8), dtype=np.uint16)

    fake_xiapi = types.SimpleNamespace(Camera=_Camera, Image=_Image)
    fake_ximea = types.SimpleNamespace(xiapi=fake_xiapi)
    monkeypatch.setitem(sys.modules, "ximea", fake_ximea)
    monkeypatch.setitem(sys.modules, "ximea.xiapi", fake_xiapi)

    sys.modules.pop("pyrtc.hardware.ximea_wfs", None)
    module = importlib.import_module("pyrtc.hardware.ximea_wfs")

    conf = {
        "name": "wfs",
        "serial": 123,  # as YAML reads an unquoted serial number
        "width": 8,
        "height": 8,
        "dark_count": 1,
        "functions": [],
        "bit_depth": 16,
        "binning": 4,
        "exposure": 100,
        "left": 1,
        "top": 2,
        "gain": 3,
    }

    cam = module.XIMEAWFS(conf)
    assert cam.cam.opened == ("XI_OPEN_BY_SN", "123")
    assert cam.cam.started is True
    assert cam.cam.params["downsampling"] == "XI_DWN_4x4"
    assert cam.cam.params["width"] == 8
    assert cam.cam.params["height"] == 8
    assert cam.cam.params["offset_x"] == 1
    assert cam.cam.params["offset_y"] == 2
    assert cam.cam.params["gain"] == 3
    assert cam.cam.params["recent_frame"] == 1

    # Once acquiring, the ROI can move but not change size.
    cam.cam.params.clear()
    cam.set_roi([8, 8, 5, 6])
    assert cam.cam.params == {"offset_x": 5, "offset_y": 6}
    for change in (
        lambda: cam.set_roi([4, 8, 0, 0]),
        lambda: cam.set_binning(1),
        lambda: cam.set_bit_depth(8),
    ):
        with pytest.raises(RuntimeError, match="while the camera is acquiring"):
            change()
    assert cam.cam.params == {"offset_x": 5, "offset_y": 6}
    cam.__del__()
    assert cam.cam.stopped is True
    assert cam.cam.closed is True


def test_spinnaker_science_camera_init_and_controls(monkeypatch):
    from testsupport import private_stream

    fake_science_module = importlib.import_module("pyrtc.science_camera")
    monkeypatch.setattr(fake_science_module, "create_stream", private_stream)

    class _Node:
        def __init__(self):
            self.value = None

        def set_node_value(self, value, verify=False):
            self.value = value

        def set_node_value_from_str(self, value, verify=False):
            self.value = value

    class _Camera:
        def __init__(self):
            self.camera_nodes = types.SimpleNamespace(
                ExposureAuto=_Node(),
                GainAuto=_Node(),
                OffsetX=_Node(),
                OffsetY=_Node(),
                Height=_Node(),
                Width=_Node(),
                ExposureTime=_Node(),
                Gain=_Node(),
                Gamma=_Node(),
                PixelFormat=_Node(),
            )
            self.tl_stream_nodes = types.SimpleNamespace(StreamBufferHandlingMode=_Node())
            self.started = False
            self.ended = False
            self.deinited = False
            self.released = False

        def init_cam(self):
            return None

        def begin_acquisition(self):
            self.started = True

        def end_acquisition(self):
            self.ended = True

        def deinit_cam(self):
            self.deinited = True

        def release(self):
            self.released = True

        def get_next_image(self, timeout=5):
            class _Image:
                def get_image_data(self_inner):
                    return np.ones((8, 8), dtype=np.uint16).tobytes()

            return _Image()

    class _CameraList:
        @staticmethod
        def create_from_system(system, update_cams=True, update_interfaces=True):
            class _List:
                def create_camera_by_index(self, index):
                    return _Camera()

            return _List()

    fake_rotpy_camera = types.SimpleNamespace(CameraList=_CameraList)
    fake_rotpy_system = types.SimpleNamespace(SpinSystem=lambda: object())
    monkeypatch.setitem(sys.modules, "rotpy.camera", fake_rotpy_camera)
    monkeypatch.setitem(sys.modules, "rotpy.system", fake_rotpy_system)

    sys.modules.pop("pyrtc.hardware.spinnaker_science_cam", None)
    module = importlib.import_module("pyrtc.hardware.spinnaker_science_cam")

    conf = {
        "name": "psf",
        "index": 0,
        "width": 8,
        "height": 8,
        "dark_count": 1,
        "integration": 1,
        "functions": [],
        "bit_depth": 16,
        "exposure": 10,
        "left": 1,
        "top": 2,
        "gain": 3,
        "gamma": 2.0,
    }

    cam = module.SpinnakerScienceCamera(conf)
    assert cam.camera.started is True
    assert cam.camera.camera_nodes.ExposureAuto.value == "Off"
    assert cam.camera.camera_nodes.GainAuto.value == "Off"
    assert cam.camera.camera_nodes.OffsetX.value == 1
    assert cam.camera.camera_nodes.OffsetY.value == 2
    assert cam.camera.camera_nodes.Gain.value == 3
    assert cam.camera.tl_stream_nodes.StreamBufferHandlingMode.value == "NewestOnly"

    cam.camera.camera_nodes.Width.value = None
    cam.set_roi([8, 8, 5, 6])
    assert cam.camera.camera_nodes.OffsetX.value == 5
    assert cam.camera.camera_nodes.Width.value is None  # locked while acquiring
    for change in (
        lambda: cam.set_roi([4, 8, 0, 0]),
        lambda: cam.set_binning(1),
        lambda: cam.set_bit_depth(8),
    ):
        with pytest.raises(RuntimeError, match="while the camera is acquiring"):
            change()
    cam.__del__()
    assert cam.camera.ended is True
    assert cam.camera.deinited is True
    assert cam.camera.released is True


def test_ximea_and_spinnaker_release_the_camera_when_the_constructor_fails(monkeypatch):
    """A camera refuses to stop before it started acquiring; it must still be closed."""

    from testsupport import private_stream

    monkeypatch.setattr(
        importlib.import_module("pyrtc.wavefront_sensor"), "create_stream", private_stream
    )
    monkeypatch.setattr(
        importlib.import_module("pyrtc.science_camera"), "create_stream", private_stream
    )
    released = []

    def _refuse(*_args, **_kwargs):
        raise RuntimeError("rejected")

    class _XiCamera:
        set_param = stop_acquisition = _refuse

        def open_device_by(self, mode, serial):
            pass

        def close_device(self):
            released.append("ximea")

    fake_xiapi = types.SimpleNamespace(Camera=_XiCamera, Image=object)
    monkeypatch.setitem(sys.modules, "ximea", types.SimpleNamespace(xiapi=fake_xiapi))
    monkeypatch.setitem(sys.modules, "ximea.xiapi", fake_xiapi)
    sys.modules.pop("pyrtc.hardware.ximea_wfs", None)
    ximea = importlib.import_module("pyrtc.hardware.ximea_wfs")
    # Holding the exception keeps the component alive, so __del__ cannot help.
    with pytest.raises(RuntimeError, match="rejected") as ximea_error:
        ximea.XIMEAWFS(
            {"name": "wfs", "serial": "1", "width": 8, "height": 8, "gain": 3, "functions": []}
        )
    assert released == ["ximea"]

    node = types.SimpleNamespace(set_node_value=_refuse, set_node_value_from_str=_refuse)

    class _SpinCamera:
        camera_nodes = types.SimpleNamespace(ExposureAuto=node)
        end_acquisition = _refuse

        def init_cam(self):
            pass

        def deinit_cam(self):
            released.append("deinit")

        def release(self):
            released.append("release")

    class _CameraList:
        @staticmethod
        def create_from_system(system, update_cams=True, update_interfaces=True):
            return types.SimpleNamespace(create_camera_by_index=lambda index: _SpinCamera())

    monkeypatch.setitem(sys.modules, "rotpy.camera", types.SimpleNamespace(CameraList=_CameraList))
    monkeypatch.setitem(sys.modules, "rotpy.system", types.SimpleNamespace(SpinSystem=object))
    sys.modules.pop("pyrtc.hardware.spinnaker_science_cam", None)
    spinnaker = importlib.import_module("pyrtc.hardware.spinnaker_science_cam")
    with pytest.raises(RuntimeError, match="rejected") as spinnaker_error:
        spinnaker.SpinnakerScienceCamera(
            {
                "name": "psf",
                "index": 0,
                "width": 8,
                "height": 8,
                "dark_count": 1,
                "integration": 1,
                "functions": [],
            }
        )
    assert released == ["ximea", "deinit", "release"]
    del ximea_error, spinnaker_error


def test_ximea_and_spinnaker_frames_follow_camera_axes(monkeypatch):
    """#162: (height, width) SDK frames land at [y, x], and a +x spot shift gives +sx."""

    from testsupport import (
        ORIENTATION_FRAME_SHAPE,
        ORIENTATION_HOT_PIXEL,
        assert_wfs_follows_camera_axes,
        hot_pixel_frame,
        private_stream,
    )

    monkeypatch.setattr(
        importlib.import_module("pyrtc.wavefront_sensor"), "create_stream", private_stream
    )
    monkeypatch.setattr(
        importlib.import_module("pyrtc.science_camera"), "create_stream", private_stream
    )
    height, width = ORIENTATION_FRAME_SHAPE
    current = {"frame": hot_pixel_frame()}

    class _XiCamera:
        def open_device_by(self, mode, serial):
            pass

        def set_param(self, key, value):
            pass

        def start_acquisition(self):
            pass

        def stop_acquisition(self):
            pass

        def close_device(self):
            pass

        def get_image(self, _img):
            pass

    class _XiImage:
        def get_image_data_numpy(self):
            return current["frame"]

    fake_xiapi = types.SimpleNamespace(Camera=_XiCamera, Image=_XiImage)
    monkeypatch.setitem(sys.modules, "ximea", types.SimpleNamespace(xiapi=fake_xiapi))
    monkeypatch.setitem(sys.modules, "ximea.xiapi", fake_xiapi)
    sys.modules.pop("pyrtc.hardware.ximea_wfs", None)
    ximea = importlib.import_module("pyrtc.hardware.ximea_wfs")
    wfs = ximea.XIMEAWFS(
        {"name": "wfs", "serial": "1", "width": width, "height": height, "functions": []}
    )
    try:
        assert_wfs_follows_camera_axes(wfs, lambda frame: current.__setitem__("frame", frame))
    finally:
        wfs.close()

    class _Node:
        def set_node_value(self, value, verify=False):
            pass

        def set_node_value_from_str(self, value, verify=False):
            pass

    class _SpinCamera:
        camera_nodes = types.SimpleNamespace(ExposureAuto=_Node(), GainAuto=_Node())

        def init_cam(self):
            pass

        def begin_acquisition(self):
            pass

        def end_acquisition(self):
            pass

        def deinit_cam(self):
            pass

        def release(self):
            pass

        def get_next_image(self, timeout=5):
            # Spinnaker hands over the row-major (Height, Width) buffer.
            data = hot_pixel_frame().tobytes()
            return types.SimpleNamespace(get_image_data=lambda: data, release=lambda: None)

    class _CameraList:
        @staticmethod
        def create_from_system(system, update_cams=True, update_interfaces=True):
            return types.SimpleNamespace(create_camera_by_index=lambda index: _SpinCamera())

    monkeypatch.setitem(sys.modules, "rotpy.camera", types.SimpleNamespace(CameraList=_CameraList))
    monkeypatch.setitem(sys.modules, "rotpy.system", types.SimpleNamespace(SpinSystem=object))
    sys.modules.pop("pyrtc.hardware.spinnaker_science_cam", None)
    spinnaker = importlib.import_module("pyrtc.hardware.spinnaker_science_cam")
    camera = spinnaker.SpinnakerScienceCamera(
        {
            "name": "psf",
            "index": 0,
            "width": width,
            "height": height,
            "dark_count": 1,
            "integration": 1,
            "functions": [],
        }
    )
    try:
        camera.expose()
        short = np.asarray(camera._stream_object("psf_short").read())
        assert short.shape == ORIENTATION_FRAME_SHAPE
        assert np.unravel_index(np.argmax(short), short.shape) == ORIENTATION_HOT_PIXEL
    finally:
        camera.close()


def test_spinnaker_frame_formats_timeout_and_release(monkeypatch):
    from testsupport import private_stream

    monkeypatch.setattr(
        importlib.import_module("pyrtc.science_camera"), "create_stream", private_stream
    )
    nodes, released = {}, []
    current = {"buffer": None}

    class _Nodes:
        def __getattr__(self, name):
            def _set(value, verify=False):
                nodes[name] = value

            return types.SimpleNamespace(set_node_value=_set, set_node_value_from_str=_set)

    class _Camera:
        camera_nodes = _Nodes()

        def init_cam(self):
            pass

        begin_acquisition = end_acquisition = deinit_cam = release = init_cam

        def get_next_image(self, timeout=None):
            if current["buffer"] is None:
                return None  # what rotpy returns on a timeout
            return types.SimpleNamespace(
                get_image_data=lambda: bytearray(current["buffer"]),
                release=lambda: released.append(True),
            )

    class _CameraList:
        @staticmethod
        def create_from_system(system, update_cams=True, update_interfaces=True):
            return types.SimpleNamespace(create_camera_by_index=lambda index: _Camera())

    monkeypatch.setitem(sys.modules, "rotpy.camera", types.SimpleNamespace(CameraList=_CameraList))
    monkeypatch.setitem(sys.modules, "rotpy.system", types.SimpleNamespace(SpinSystem=object))
    sys.modules.pop("pyrtc.hardware.spinnaker_science_cam", None)
    module = importlib.import_module("pyrtc.hardware.spinnaker_science_cam")
    camera = module.SpinnakerScienceCamera(
        {
            "name": "psf",
            "index": 0,
            "width": 4,
            "height": 3,
            "dark_count": 1,
            "integration": 1,
            "bit_depth": 12,
            "binning": 2,
            "functions": [],
        }
    )
    try:
        assert nodes["PixelFormat"] == "Mono12"
        assert nodes["BinningHorizontal"] == nodes["BinningVertical"] == 2

        for count, dtype in enumerate((np.uint8, np.uint16), start=1):
            frame = np.arange(12, dtype=dtype).reshape(3, 4)
            current["buffer"] = frame.tobytes()
            camera.expose()
            np.testing.assert_array_equal(camera.data, frame)
            assert camera.data.dtype == np.uint16
            assert len(released) == count

        current["buffer"] = bytes(18)  # 12-bit packed
        with pytest.raises(ValueError, match="18 bytes"):
            camera.expose()
        assert len(released) == 3
        current["buffer"] = None
        with pytest.raises(TimeoutError, match="no frame"):
            camera.expose()
    finally:
        camera.close()


def test_alpao_dm_init_and_layout(monkeypatch, tmp_path):
    from testsupport import private_stream

    fake_wfc_module = importlib.import_module("pyrtc.wavefront_corrector")
    monkeypatch.setattr(fake_wfc_module, "create_stream", private_stream)

    class _DM:
        def __init__(self, serial):
            self.serial = serial
            self.sent = []
            self.reset = False

        def Get(self, key):
            assert key == "NBOfActuator"
            return 97

        def Send(self, shape):
            self.sent.append(np.asarray(shape))

        def Reset(self):
            self.reset = True

    monkeypatch.setitem(sys.modules, "Lib64.asdk", types.SimpleNamespace(DM=_DM))

    sys.modules.pop("pyrtc.hardware.alpao_dm", None)
    module = importlib.import_module("pyrtc.hardware.alpao_dm")

    floating_file = tmp_path / "floating.npy"
    np.save(floating_file, np.array([0, 2], dtype=np.int32))

    conf = {
        "name": "wfc",
        "serial": "BAX123",
        "num_actuators": 97,
        "num_modes": 4,
        "command_cap": 0.5,
        "floating_actuators_file": str(floating_file),
        "functions": [],
    }

    with pytest.raises(ValueError, match="num_actuators is 100, but .* has 97"):
        module.ALPAODM({**conf, "num_actuators": 100})

    dm = module.ALPAODM(conf)
    assert dm.layout.shape == (11, 11)
    xx, yy = np.meshgrid(np.arange(11), np.arange(11))
    assert np.array_equal(dm.layout, np.sqrt((xx - 5) ** 2 + (yy - 5) ** 2) < 5.5)
    assert dm.dm.serial == "BAX123"
    assert dm.CAP == 0.5
    dm.__del__()
    assert dm.dm.reset is True


def test_alpao_dm_is_reset_when_the_constructor_fails(monkeypatch, tmp_path):
    from testsupport import private_stream

    monkeypatch.setattr(
        importlib.import_module("pyrtc.wavefront_corrector"), "create_stream", private_stream
    )
    resets = []

    class _DM:
        def __init__(self, serial):
            pass

        def Get(self, key):
            return 97

        def Reset(self):
            resets.append(True)

    monkeypatch.setitem(sys.modules, "Lib64.asdk", types.SimpleNamespace(DM=_DM))
    module = importlib.import_module("pyrtc.hardware.alpao_dm")
    layout_file = tmp_path / "layout.npy"
    np.save(layout_file, np.ones((4, 4), dtype=bool))
    with pytest.raises(ValueError, match="layout_file has 16") as error:
        module.ALPAODM(
            {
                "name": "wfc",
                "serial": "BAX123",
                "num_actuators": 97,
                "num_modes": 4,
                "layout_file": str(layout_file),
                "functions": [],
            }
        )
    assert resets == [True]
    del error


@pytest.mark.parametrize("count", [69, 97, 241, 468, 820])
def test_alpao_circular_layout_has_exact_actuator_count(count):
    module = importlib.import_module("pyrtc.hardware.alpao_dm")
    layout = module.circular_actuator_layout(count)
    assert int(layout.sum()) == count
    # Centred disk: symmetric under both flips and transposition.
    assert np.array_equal(layout, layout[::-1, ::-1])
    assert np.array_equal(layout, layout.T)


def test_alpao_module_imports_without_sdk_and_honours_layout_and_sdk_path(monkeypatch, tmp_path):
    from testsupport import private_stream

    sys.modules.pop("pyrtc.hardware.alpao_dm", None)
    monkeypatch.delitem(sys.modules, "Lib64.asdk", raising=False)
    monkeypatch.delitem(sys.modules, "Lib64", raising=False)
    module = importlib.import_module("pyrtc.hardware.alpao_dm")  # no SDK needed

    sdk_dir = tmp_path / "sdk"
    (sdk_dir / "Lib64").mkdir(parents=True)
    (sdk_dir / "Lib64" / "__init__.py").write_text("")
    (sdk_dir / "Lib64" / "asdk.py").write_text(
        "class DM:\n"
        "    def __init__(self, serial):\n"
        "        self.serial = serial\n"
        "    def Get(self, key):\n"
        "        return 12\n"
        "    def Send(self, shape):\n"
        "        pass\n"
        "    def Reset(self):\n"
        "        pass\n"
    )
    layout = np.zeros((4, 4), dtype=bool)
    layout[:3, :] = True
    layout_file = tmp_path / "layout.npy"
    np.save(layout_file, layout)
    monkeypatch.setattr(
        importlib.import_module("pyrtc.wavefront_corrector"), "create_stream", private_stream
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    dm = module.ALPAODM(
        {
            "name": "wfc",
            "serial": "BAX999",
            "num_actuators": 12,
            "num_modes": 4,
            "sdk_path": str(sdk_dir),
            "layout_file": str(layout_file),
            "functions": [],
        }
    )
    try:
        assert np.array_equal(dm.layout, layout)
        # Without command_cap the SDK's full stroke, [-1, 1], is the limit.
        dm.set_m2c(np.eye(12, 4, dtype=np.float32))
        dm.write(np.array([3.0, -3.0, 0.5, 0.0], dtype=np.float32))
        dm.send_to_hardware()
        assert np.allclose(dm.current_shape[:4], [1.0, -1.0, 0.5, 0.0])
        dm.write(np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32))
        dm.send_to_hardware()
        assert np.allclose(dm.current_shape[:4], [1.0, -1.0, 0.5, 0.0])
    finally:
        dm.__del__()
        for name in ("Lib64.asdk", "Lib64"):
            sys.modules.pop(name, None)


def _install_fake_pipython(monkeypatch):
    calls = []

    class _GCSDevice:
        axes = ["1", "2"]

        def EnumerateUSB(self):
            return ["PI E-727 SN 0111", "PI E-727 SN 0222"]

        def HasWSL(self):
            return True

        def __getattr__(self, name):  # record every other GCS command
            return lambda *args, **kwargs: calls.append((name, args, kwargs))

    pitools = types.SimpleNamespace(
        waitonready=lambda *a: None,
        waitontarget=lambda *a: None,
        waitonautozero=lambda *a: calls.append(("waitonautozero", (), {})),
    )
    monkeypatch.setitem(
        sys.modules, "pipython", types.SimpleNamespace(GCSDevice=_GCSDevice, pitools=pitools)
    )
    monkeypatch.setitem(sys.modules, "pipython.pitools", pitools)
    sys.modules.pop("pyrtc.hardware.pi_modulator", None)
    return importlib.import_module("pyrtc.hardware.pi_modulator"), calls


def _pi_conf(tmp_path, **extra):
    return {
        "name": "modulator",
        "lib_folder": str(tmp_path),
        "digital_freq": 20000,
        "frequency": 200,
        "amplitude": 0.9,
        "relative_amplitude": 2.0,
        "offset_x": 10,
        "offset_y": 20,
        "phase_offset": 0,
        "servos_on": True,
        "auto_zero": True,
        **extra,
    }


def test_pi_modulator_circle_position_and_disconnect(monkeypatch, tmp_path):
    module, calls = _install_fake_pipython(monkeypatch)
    modulator = module.PIModulator(_pi_conf(tmp_path, serial="0222"))
    names = [name for name, _args, _kwargs in calls]
    assert ("ConnectUSB", ("PI E-727 SN 0222",), {}) in calls
    # The stage is still moving after ATZ returns; the circle waits for it.
    assert names.index("ATZ") < names.index("waitonautozero") < names.index("WAV_SIN_P")

    # Each wave runs from offset to offset + amplitude, centred on offset_x / offset_y.
    waves = [kwargs for name, _args, kwargs in calls if name == "WAV_SIN_P"]
    centres = [wave["offset"] + wave["amplitude"] / 2 for wave in waves]
    assert centres == pytest.approx([10, 20])
    assert [wave["amplitude"] for wave in waves] == pytest.approx([0.9, 1.8])

    calls.clear()
    modulator.set_position((1.9, 2.9))
    assert [args for name, args, _kwargs in calls if name == "MOV"] == [("1", 1.9), ("2", 2.9)]

    modulator.start()
    modulator.close()
    modulator.close()
    assert calls[-2:] == [("WGO", ((1, 2),), {"mode": [0, 0]}), ("CloseConnection", (), {})]


def test_pi_modulator_disconnects_when_the_constructor_fails(monkeypatch, tmp_path):
    module, calls = _install_fake_pipython(monkeypatch)
    # Holding the exception keeps the component alive, so __del__ cannot help.
    with pytest.raises(KeyError, match="servos_on") as error:
        conf = _pi_conf(tmp_path)
        del conf["servos_on"]
        module.PIModulator(conf)
    assert calls[-1][0] == "CloseConnection"
    del error

    with pytest.raises(RuntimeError, match="serial '0333'"):
        module.PIModulator(_pi_conf(tmp_path, serial="0333"))


@pytest.mark.parametrize(
    ("symbol_name", "module_name", "missing_dependency"),
    [
        ("XIMEAWFS", ".ximea_wfs", "ximea"),
        ("SpinnakerScienceCamera", ".spinnaker_science_cam", "rotpy"),
        ("ALPAODM", ".alpao_dm", "Lib64.asdk"),
        ("PIModulator", ".pi_modulator", "pipython"),
    ],
)
def test_hardware_lazy_import_reports_missing_dependency(
    monkeypatch, symbol_name, module_name, missing_dependency
):
    hardware = importlib.import_module("pyrtc.hardware")
    hardware.__dict__.pop(symbol_name, None)

    original_import_module = hardware.import_module

    def _fake_import_module(requested_module_name, package=None):
        if requested_module_name == module_name and package == hardware.__name__:
            raise ModuleNotFoundError(f"No module named '{missing_dependency}'")
        return original_import_module(requested_module_name, package)

    monkeypatch.setattr(hardware, "import_module", _fake_import_module)

    with pytest.raises(ImportError) as excinfo:
        getattr(hardware, symbol_name)

    message = str(excinfo.value)
    assert f"Unable to import pyrtc.hardware.{symbol_name}" in message
    assert missing_dependency in message


@pytest.mark.parametrize(
    ("symbol_name", "module_name", "sdk", "extra"),
    [
        ("XIMEAWFS", "ximea_wfs", "ximea", "ximea"),
        ("SpinnakerScienceCamera", "spinnaker_science_cam", "rotpy", "spinnaker"),
        ("PIModulator", "pi_modulator", "pipython", "pi"),
    ],
)
def test_vendor_sdk_is_imported_only_when_an_adapter_is_built(
    monkeypatch, symbol_name, module_name, sdk, extra
):
    from testsupport import private_stream

    for core in ("pyrtc.wavefront_sensor", "pyrtc.science_camera"):
        monkeypatch.setattr(importlib.import_module(core), "create_stream", private_stream)
    for name in [name for name in sys.modules if name.split(".")[0] == sdk]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, sdk, None)  # makes the import raise ImportError
    sys.modules.pop(f"pyrtc.hardware.{module_name}", None)
    adapter = getattr(importlib.import_module(f"pyrtc.hardware.{module_name}"), symbol_name)

    conf = {
        "name": "adapter",
        "width": 8,
        "height": 8,
        "dark_count": 1,
        "integration": 1,
        "functions": [],
    }
    with pytest.raises(ImportError, match=rf"{symbol_name} needs .*pyrtcao\[{extra}\]"):
        adapter(conf)


def _oopao_conf():
    return {
        "wfs": {"name": "wfs", "width": 2, "height": 2, "dark_count": 1, "functions": []},
        "wfc": {"name": "wfc", "num_actuators": 4, "num_modes": 4, "functions": []},
        "psf": {
            "name": "psf",
            "width": 2,
            "height": 2,
            "dark_count": 1,
            "integration": 1,
            "functions": [],
        },
    }


def _specula_conf():
    return {
        "wfs": {"name": "wfs", "width": 8, "height": 8, "dark_count": 1, "functions": []},
        "wfc": {"name": "wfc", "num_actuators": 4, "num_modes": 4, "functions": []},
    }


def _specula_param():
    return {
        "speculaInit": {"device_idx": -1, "precision": 1},
        "main": {"pixel_pupil": 16, "pixel_pitch": 0.05, "time_step": 0.001},
        "source": {"polar_coordinates": [0.0, 0.0], "magnitude": 8, "wavelengthInNm": 750},
        "signals": {"seeing": 0.8, "wind_speed": [0.0], "wind_direction": [0.0]},
        "pupilstop": {},
        "atmo": {"L0": [25.0], "heights": [0.0], "Cn2": [1.0], "pixel_phasescreens": 32},
        "propagation": {"wavelengthInNm": 750},
        "pyramid": {
            "wavelengthInNm": 750,
            "fov": 2.0,
            "pup_diam": 4,
            "output_resolution": 8,
            "mod_amp": 0.0,
        },
        "detector": {"size": [8, 8], "dt": 0.001, "bandw": 300},
        "dm": {"height": 0.0, "type_str": "zonal", "geom": "square", "n_act": 2, "obsratio": 0.0},
        "basis": {"type_str": "zernike", "obsratio": 0.0},
    }


def _install_fake_specula(monkeypatch):
    from testsupport import private_stream

    fake_wfs_module = importlib.import_module("pyrtc.wavefront_sensor")
    fake_science_module = importlib.import_module("pyrtc.science_camera")
    fake_wfc_module = importlib.import_module("pyrtc.wavefront_corrector")
    monkeypatch.setattr(fake_wfs_module, "create_stream", private_stream)
    monkeypatch.setattr(fake_science_module, "create_stream", private_stream)
    monkeypatch.setattr(fake_wfc_module, "create_stream", private_stream)

    init_calls = []

    class _Input:
        def __init__(self):
            self.value = None

        def set(self, value):
            self.value = value

        def get(self, target_device_idx=None):
            return self.value

    class _BaseValue:
        def __init__(self, value=None, target_device_idx=None, precision=None):
            self.value = None if value is None else np.asarray(value, dtype=np.float32)
            self.generation_time = -1

        def set_value(self, value):
            self.value = np.asarray(value, dtype=np.float32)

    class _SimulParams:
        def __init__(
            self, pixel_pupil, pixel_pitch, root_dir=".", total_time=0.01, time_step=0.001
        ):
            self.pixel_pupil = pixel_pupil
            self.pixel_pitch = pixel_pitch
            self.root_dir = root_dir
            self.total_time = total_time
            self.time_step = time_step

    class _Source:
        def __init__(
            self,
            polar_coordinates,
            magnitude,
            wavelengthInNm,
            target_device_idx=None,
            precision=None,
        ):
            self.polar_coordinates = polar_coordinates
            self.magnitude = magnitude
            self.wavelengthInNm = wavelengthInNm

    class _Layer:
        def __init__(self):
            self.generation_time = 0
            self.command = np.zeros(4, dtype=np.float32)
            self.shiftXYinPixel = (0.0, 0.0)
            self.magnification = 1.0
            self.size = (4, 4)

    class _Pupilstop(_Layer):
        def __init__(self, simul_params, target_device_idx=None, precision=None, **kwargs):
            super().__init__()
            self.A = np.ones((simul_params.pixel_pupil, simul_params.pixel_pupil), dtype=np.float32)

    class _AtmoEvolution:
        def __init__(self, simul_params, target_device_idx=None, precision=None, **kwargs):
            self.inputs = {"seeing": _Input(), "wind_speed": _Input(), "wind_direction": _Input()}
            self.outputs = {"layer_list": [_Layer()]}
            self.inputs_changed = False

        def setup(self):
            return None

        def check_ready(self, t):
            self.inputs_changed = True
            self.outputs["layer_list"][0].generation_time = t
            return True

        def trigger(self):
            return None

        def post_trigger(self):
            return None

    class _DM:
        def __init__(
            self,
            simul_params,
            n_act=2,
            type_str="zonal",
            target_device_idx=None,
            precision=None,
            **kwargs,
        ):
            ifunc = kwargs.get("ifunc")
            if ifunc is not None and hasattr(ifunc, "influence_function"):
                influence_function = np.asarray(ifunc.influence_function, dtype=np.float32)
                mask_inf_func = np.asarray(ifunc.mask_inf_func, dtype=np.float32)
                self.nmodes = int(influence_function.shape[0])
            else:
                self.nmodes = n_act * n_act
                influence_function = np.eye(self.nmodes, dtype=np.float32)
                mask_inf_func = np.ones((n_act, n_act), dtype=np.float32)
            self.type_str = type_str
            self.inputs = {"in_command": _Input()}
            self.outputs = {"out_layer": _Layer()}
            self.inputs_changed = False
            self.ifunc_obj = types.SimpleNamespace(
                influence_function=influence_function,
                mask_inf_func=mask_inf_func,
            )

        def setup(self):
            return None

        def check_ready(self, t):
            self.inputs_changed = True
            return True

        def trigger(self):
            command = self.inputs["in_command"].get().value
            self.outputs["out_layer"].command = np.asarray(command, dtype=np.float32)
            self.outputs["out_layer"].generation_time = (
                self.inputs["in_command"].get().generation_time
            )

        def post_trigger(self):
            return None

    class _ElectricField:
        def __init__(self):
            self.generation_time = 0
            self.command_sum = 0.0

    class _AtmoPropagation:
        def __init__(
            self, simul_params, source_dict, target_device_idx=None, precision=None, **kwargs
        ):
            self.inputs = {"atmo_layer_list": _Input(), "common_layer_list": _Input()}
            self.outputs = {"out_on_axis_source_ef": _ElectricField()}
            self.inputs_changed = False
            self.local_inputs = {}
            self.doFresnel = False

        def setup(self):
            return None

        def get_all_inputs(self):
            self.local_inputs = {
                "atmo_layer_list": self.inputs["atmo_layer_list"].get(),
                "common_layer_list": self.inputs["common_layer_list"].get(),
            }

        def setup_interpolators(self):
            return None

        def doFresnel_setup(self):
            return None

        def check_ready(self, t):
            self.inputs_changed = True
            return True

        def trigger(self):
            common_layers = self.inputs["common_layer_list"].get()
            dm_layer = common_layers[-1]
            self.outputs["out_on_axis_source_ef"].command_sum = float(np.sum(dm_layer.command))
            self.outputs["out_on_axis_source_ef"].generation_time = dm_layer.generation_time

        def post_trigger(self):
            return None

    class _Intensity:
        def __init__(self, size):
            self.i = np.zeros(size, dtype=np.float32)
            self.generation_time = 0

    class _ModulatedPyramid:
        def __init__(
            self,
            simul_params,
            output_resolution=8,
            target_device_idx=None,
            precision=None,
            **kwargs,
        ):
            self.inputs = {"in_ef": _Input()}
            self.outputs = {"out_i": _Intensity((output_resolution, output_resolution))}
            self.inputs_changed = False

        def setup(self):
            return None

        def check_ready(self, t):
            self.inputs_changed = True
            return True

        def trigger(self):
            ef = self.inputs["in_ef"].get()
            self.outputs["out_i"].i[:] = ef.command_sum
            self.outputs["out_i"].generation_time = ef.generation_time

        def post_trigger(self):
            return None

    class _SH:
        def __init__(
            self,
            wavelengthInNm,
            subap_wanted_fov,
            sensor_pxscale,
            subap_on_diameter,
            subap_npx,
            target_device_idx=None,
            precision=None,
            **kwargs,
        ):
            self.inputs = {"in_ef": _Input()}
            side = int(subap_on_diameter) * int(subap_npx)
            self.outputs = {"out_i": _Intensity((side, side))}
            self.inputs_changed = False
            self.kwargs = {
                "wavelengthInNm": wavelengthInNm,
                "subap_wanted_fov": subap_wanted_fov,
                "sensor_pxscale": sensor_pxscale,
                "subap_on_diameter": subap_on_diameter,
                "subap_npx": subap_npx,
                **kwargs,
            }

        def setup(self):
            return None

        def check_ready(self, t):
            self.inputs_changed = True
            return True

        def trigger(self):
            ef = self.inputs["in_ef"].get()
            self.outputs["out_i"].i[:] = ef.command_sum + 2.0
            self.outputs["out_i"].generation_time = ef.generation_time

        def post_trigger(self):
            return None

    class _Pixels:
        def __init__(self, size):
            self.pixels = np.zeros(size, dtype=np.float32)
            self.generation_time = 0

    class _CCD:
        def __init__(
            self, simul_params, size, dt, bandw, target_device_idx=None, precision=None, **kwargs
        ):
            self.inputs = {"in_i": _Input()}
            self.outputs = {"out_pixels": _Pixels(tuple(size))}
            self.inputs_changed = False

        def setup(self):
            return None

        def check_ready(self, t):
            self.inputs_changed = True
            return True

        def trigger(self):
            intensity = self.inputs["in_i"].get()
            self.outputs["out_pixels"].pixels[:] = intensity.i
            self.outputs["out_pixels"].generation_time = intensity.generation_time

        def post_trigger(self):
            return None

    class _PSF:
        def __init__(self, simul_params, target_device_idx=None, precision=None, **kwargs):
            self.inputs = {"in_ef": _Input()}
            self.outputs = {
                "out_psf": types.SimpleNamespace(value=np.ones((2, 2), dtype=np.float32)),
                "out_sr": types.SimpleNamespace(value=np.array([1.0], dtype=np.float32)),
            }
            self.ref = types.SimpleNamespace(i=np.ones((2, 2), dtype=np.float32))
            self.inputs_changed = False
            self.verbose = kwargs.get("verbose", False)

        def setup(self):
            return None

        def check_ready(self, t):
            self.inputs_changed = True
            return True

        def trigger(self):
            return None

        def post_trigger(self):
            return None

    fake_specula = types.ModuleType("specula")
    fake_specula.init = lambda device_idx=-1, precision=1: init_calls.append(
        (device_idx, precision)
    )
    fake_specula.cpuArray = lambda arr: np.asarray(arr)

    class _IFunc:
        def __init__(
            self,
            type_str,
            mask,
            npixels,
            nmodes=None,
            n_act=None,
            obsratio=0.0,
            diaratio=1.0,
            target_device_idx=None,
            precision=None,
            **kwargs,
        ):
            self.type_str = type_str
            self.mask_inf_func = np.asarray(mask, dtype=np.float32)
            pixel_count = int(np.count_nonzero(self.mask_inf_func))
            if nmodes is None:
                if n_act is None:
                    raise TypeError("fake IFunc requires nmodes or n_act")
                nmodes = int(n_act) * int(n_act)
            self.influence_function = np.zeros((nmodes, pixel_count), dtype=np.float32)
            for index in range(nmodes):
                self.influence_function[index, index % pixel_count] = 1.0

    # Hide any real SPECULA modules cached by earlier tests (e.g. the system
    # convergence test) so the interface only ever sees these fakes.
    for module_name in [m for m in sys.modules if m == "specula" or m.startswith("specula.")]:
        monkeypatch.delitem(sys.modules, module_name)
    monkeypatch.setitem(sys.modules, "specula", fake_specula)
    monkeypatch.setitem(
        sys.modules, "specula.base_value", types.SimpleNamespace(BaseValue=_BaseValue)
    )
    monkeypatch.setitem(
        sys.modules, "specula.data_objects.ifunc", types.SimpleNamespace(IFunc=_IFunc)
    )
    monkeypatch.setitem(
        sys.modules,
        "specula.data_objects.simul_params",
        types.SimpleNamespace(SimulParams=_SimulParams),
    )
    monkeypatch.setitem(
        sys.modules, "specula.data_objects.source", types.SimpleNamespace(Source=_Source)
    )
    monkeypatch.setitem(
        sys.modules, "specula.data_objects.pupilstop", types.SimpleNamespace(Pupilstop=_Pupilstop)
    )
    monkeypatch.setitem(
        sys.modules,
        "specula.processing_objects.atmo_evolution",
        types.SimpleNamespace(AtmoEvolution=_AtmoEvolution),
    )
    monkeypatch.setitem(
        sys.modules,
        "specula.processing_objects.atmo_propagation",
        types.SimpleNamespace(AtmoPropagation=_AtmoPropagation),
    )
    monkeypatch.setitem(
        sys.modules,
        "specula.processing_objects.modulated_pyramid",
        types.SimpleNamespace(ModulatedPyramid=_ModulatedPyramid),
    )
    monkeypatch.setitem(sys.modules, "specula.processing_objects.sh", types.SimpleNamespace(SH=_SH))
    monkeypatch.setitem(
        sys.modules, "specula.processing_objects.ccd", types.SimpleNamespace(CCD=_CCD)
    )
    monkeypatch.setitem(sys.modules, "specula.processing_objects.dm", types.SimpleNamespace(DM=_DM))
    monkeypatch.setitem(
        sys.modules, "specula.processing_objects.psf", types.SimpleNamespace(PSF=_PSF)
    )

    return init_calls


def _install_fake_oopao(monkeypatch):
    from testsupport import private_stream

    fake_wfs_module = importlib.import_module("pyrtc.wavefront_sensor")
    fake_science_module = importlib.import_module("pyrtc.science_camera")
    fake_wfc_module = importlib.import_module("pyrtc.wavefront_corrector")
    monkeypatch.setattr(fake_wfs_module, "create_stream", private_stream)
    monkeypatch.setattr(fake_science_module, "create_stream", private_stream)
    monkeypatch.setattr(fake_wfc_module, "create_stream", private_stream)

    class _FakeSource:
        def __init__(self, optBand="I", magnitude=0, **kwargs):
            self.optBand = optBand
            self.magnitude = magnitude
            self.kwargs = kwargs
            self.mask = 1
            self.OPD = None
            self.OPD_no_pupil = None
            self.optical_path = []

        def __mul__(self, obj):
            obj.relay(self)
            return self

        def __pow__(self, obj):
            if hasattr(obj, "src"):
                obj.src = self
            self.optical_path = []
            self.reset()
            self * obj
            return self

        def reset(self):
            self.mask = 1
            self.OPD = None
            self.OPD_no_pupil = None

    class _FakeTelescope:
        def __init__(self, resolution, diameter, samplingTime, centralObstruction=None, **kwargs):
            self.kwargs = {
                "resolution": resolution,
                "diameter": diameter,
                "samplingTime": samplingTime,
                "centralObstruction": centralObstruction,
                **kwargs,
            }
            self.tag = "telescope"
            self.isPaired = False
            self.pupil = np.ones((2, 2), dtype=bool)
            self.src = None
            self.PSF = np.ones((2, 2), dtype=np.float64)

        def relay(self, src):
            self.src = src
            src.mask = self.pupil.copy()
            if src.OPD_no_pupil is None:
                src.OPD_no_pupil = np.zeros(self.pupil.shape, dtype=np.float64)
            src.OPD = src.OPD_no_pupil * src.mask

        def compute_psf(self, zero_padding_factor=5):
            level = 1.0
            if self.src is not None and getattr(self.src, "OPD_no_pupil", None) is not None:
                level += float(np.sum(self.src.OPD_no_pupil))
            self.PSF = np.full((2, 2), level, dtype=np.float64)

        def __add__(self, atm):
            self.isPaired = True
            return self

        def __sub__(self, atm):
            self.isPaired = False
            return self

    class _FakeDM:
        def __init__(self, telescope, nSubap, mechCoupling, altitude=None, **kwargs):
            self.telescope = telescope
            self.kwargs = {
                "nSubap": nSubap,
                "mechCoupling": mechCoupling,
                "altitude": altitude,
                **kwargs,
            }
            self.tag = "dm"
            self.validAct = np.ones((4,), dtype=bool)
            self.OPD = np.zeros((2, 2), dtype=np.float64)
            self.coefs = 0
            self.flat = None

        def relay(self, src):
            src.OPD_no_pupil = src.OPD_no_pupil + self.OPD
            src.OPD = src.OPD_no_pupil * src.mask

    class _FakeAtmosphere:
        def __init__(
            self, telescope, r0, L0, windSpeed, fractionalR0, windDirection, altitude, **kwargs
        ):
            self.telescope = telescope
            self.kwargs = {
                "r0": r0,
                "L0": L0,
                "windSpeed": windSpeed,
                "fractionalR0": fractionalR0,
                "windDirection": windDirection,
                "altitude": altitude,
                **kwargs,
            }
            self.tag = "atmosphere"
            self.OPD_no_pupil = np.zeros((2, 2), dtype=np.float64)
            self.initialized_with = None

        def initializeAtmosphere(self, telescope):
            self.initialized_with = telescope

        def update(self):
            return None

    class _FakePyramid:
        def __init__(
            self,
            nSubap,
            telescope,
            modulation,
            lightRatio,
            n_pix_separation,
            psfCentering,
            postProcessing,
            **kwargs,
        ):
            self.telescope = telescope
            self.kwargs = {
                "nSubap": nSubap,
                "modulation": modulation,
                "lightRatio": lightRatio,
                "n_pix_separation": n_pix_separation,
                "psfCentering": psfCentering,
                "postProcessing": postProcessing,
                **kwargs,
            }
            self.tag = "wfs"
            self.cam = types.SimpleNamespace(frame=np.zeros((2, 2), dtype=np.float32))

        def relay(self, src):
            level = float(np.sum(src.OPD_no_pupil))
            self.cam.frame = np.full((2, 2), level, dtype=np.float32)

    class _FakeShackHartmann:
        def __init__(
            self, nSubap, telescope, lightRatio, threshold_cog=0.01, is_geometric=False, **kwargs
        ):
            self.telescope = telescope
            self.kwargs = {
                "nSubap": nSubap,
                "lightRatio": lightRatio,
                "threshold_cog": threshold_cog,
                "is_geometric": is_geometric,
                **kwargs,
            }
            self.tag = "wfs"
            self.cam = types.SimpleNamespace(frame=np.zeros((2, 2), dtype=np.float32))

        def relay(self, src):
            level = float(np.sum(src.OPD_no_pupil)) + 1.0
            self.cam.frame = np.full((2, 2), level, dtype=np.float32)

    fake_oopao_pkg = types.ModuleType("OOPAO")
    monkeypatch.setitem(sys.modules, "OOPAO", fake_oopao_pkg)
    monkeypatch.setitem(
        sys.modules, "OOPAO.Atmosphere", types.SimpleNamespace(Atmosphere=_FakeAtmosphere)
    )
    monkeypatch.setitem(
        sys.modules, "OOPAO.DeformableMirror", types.SimpleNamespace(DeformableMirror=_FakeDM)
    )
    monkeypatch.setitem(sys.modules, "OOPAO.Pyramid", types.SimpleNamespace(Pyramid=_FakePyramid))
    monkeypatch.setitem(
        sys.modules, "OOPAO.ShackHartmann", types.SimpleNamespace(ShackHartmann=_FakeShackHartmann)
    )
    monkeypatch.setitem(sys.modules, "OOPAO.Source", types.SimpleNamespace(Source=_FakeSource))
    monkeypatch.setitem(
        sys.modules, "OOPAO.Telescope", types.SimpleNamespace(Telescope=_FakeTelescope)
    )

    sys.modules.pop("pyrtc.hardware.oopao_interface", None)
    module = importlib.import_module("pyrtc.hardware.oopao_interface")
    return module, _FakeTelescope, _FakeSource, _FakeAtmosphere, _FakeDM, _FakePyramid


def test_oopao_interface_selects_shack_hartmann_for_shwfs(monkeypatch):
    module, _, _, _, _, _ = _install_fake_oopao(monkeypatch)

    conf = _oopao_conf()
    conf["slopes"] = {"type": "SHWFS", "signal_type": "slopes"}
    param = {
        "resolution": 40,
        "diameter": 8,
        "samplingTime": 0.001,
        "ngs_band": "R",
        "ngs_magnitude": 9,
        "science_band": "K",
        "science_magnitude": 5,
        "r0": 0.3,
        "L0": 30,
        "fractionalR0": [1.0],
        "windSpeed": [10],
        "windDirection": [0],
        "altitude": [0],
        "nSubap": 10,
        "mechCoupling": 0.45,
        "lightRatio": 0.1,
    }

    sim = module.OOPAOInterface(conf, param=param)

    assert sim.context.wfs.__class__.__name__ == "_FakeShackHartmann"
    assert sim.context.wfs.kwargs["nSubap"] == 10
    assert sim.context.wfs.kwargs["lightRatio"] == 0.1


def test_specula_interface_requires_optional_dependency(monkeypatch):
    sys.modules.pop("specula", None)
    monkeypatch.setitem(sys.modules, "specula", None)
    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    with pytest.raises(
        ImportError, match="SPECULA support requires the optional 'specula' package"
    ):
        module.SPECULAInterface(_specula_conf(), param=_specula_param())


def test_specula_science_camera_writes_strehl_only_from_integrate(monkeypatch):
    # expose() also published SPECULA's instantaneous Strehl (and a constant 0
    # tip-tilt), so the stream alternated with integrate()'s long-exposure
    # estimate; the PID and loop-hyperparameter optimizers read it.
    _install_fake_specula(monkeypatch)
    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")
    conf = {
        **_specula_conf(),
        "psf": {
            "name": "psf",
            "width": 2,
            "height": 2,
            "dark_count": 1,
            "integration": 1,
            "functions": [],
        },
    }
    # pixel_pupil 16 * nd 0.125: a 2 x 2 camera, the fake PSF's frame size.
    param = {**_specula_param(), "psf": {"wavelengthInNm": 1650, "nd": 0.125}}
    sim = module.SPECULAInterface(conf, param=param)
    _wfs, _dm, psf = sim.get_hardware()
    counts = {name: psf._stream_object(name).count for name in ("strehl", "tiptilt")}

    psf.expose()
    assert {name: psf._stream_object(name).count for name in counts} == counts

    psf.integrate()
    for name, count in counts.items():
        assert psf._stream_object(name).count == count + 1


def test_specula_runtime_init_refreshes_globals_cached_by_submodules(monkeypatch):
    # SPECULA submodules import the device globals by value. A process that
    # built a CPU context first kept default_target_device = None in
    # base_processing_obj, and a later GPU context failed in build_stream().
    module = importlib.import_module("pyrtc.hardware.specula_interface")
    device = object()
    root = types.ModuleType("specula")

    def init(device_idx, precision):
        root.default_target_device_idx = device_idx
        root.default_target_device = device
        root.global_precision = precision

    root.init = init
    for attr in module._SPECULA_RUNTIME_GLOBALS:
        setattr(root, attr, None)
    processing = types.ModuleType("specula.base_processing_obj")
    processing.default_target_device = None
    monkeypatch.setitem(sys.modules, "specula.base_processing_obj", processing)

    module._initialize_specula_runtime(root, device_idx=0, precision=1)

    assert processing.default_target_device is device
    assert not hasattr(processing, "default_target_device_idx")


def test_oopao_interface_names_the_oopao_extra_when_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "OOPAO", None)
    monkeypatch.delitem(sys.modules, "pyrtc.hardware.oopao_interface", raising=False)

    with pytest.raises(ImportError, match=r"pip install 'pyrtcao\[oopao\]'"):
        importlib.import_module("pyrtc.hardware.oopao_interface")


def test_expected_output_specs_sync_specula_pywfs_geometry():
    streams = importlib.import_module("pyrtc.streams")

    system_conf = {
        "specula": {
            "class_name": "pyrtc.hardware.specula_interface.SPECULAInterface",
            "param": {
                "main": {"pixel_pupil": 120, "pixel_pitch": 0.05},
                "dm": {"type_str": "zonal", "geom": "square", "n_act": 4, "obsratio": 0.0},
                "pyramid": {
                    "wavelengthInNm": 750,
                    "fov": 2.0,
                    "pup_diam": 12,
                    "pup_dist": 16,
                    "output_resolution": 40,
                    "mod_amp": 0.0,
                },
                "detector": {"size": [80, 80], "dt": 0.001, "bandw": 300},
                "psf": {"wavelengthInNm": 1650, "nd": 4.0},
            },
        },
        "wfs": {
            "name": "wfs",
            "width": 1,
            "height": 1,
            "dark_count": 1,
            "functions": [],
            "resource": "specula",
            "class_name": "pyrtc.hardware.specula_interface.SPECULAWFSensor",
        },
        "slopes": {
            "type": "PYWFS",
            "signal_type": "slopes",
        },
        "wfc": {"name": "wfc", "num_actuators": 4, "num_modes": 4, "functions": []},
        "psf": {
            "name": "psf",
            "width": 1,
            "height": 1,
            "dark_count": 1,
            "integration": 1,
            "functions": [],
        },
    }

    specs = streams.expected_output_shm_specs_for_config(system_conf)

    assert system_conf["wfs"]["width"] == 80
    assert system_conf["wfs"]["height"] == 80
    assert system_conf["slopes"]["pupils"] == ["24,24", "24,56", "56,24", "56,56"]
    assert system_conf["slopes"]["pupils_radius"] == 12
    assert system_conf["wfc"]["display_grid_size"] == 4
    assert system_conf["psf"]["width"] == 480
    assert system_conf["psf"]["height"] == 480
    assert specs["wfs_raw"]["shape"] == (80, 80)
    assert specs["wfs"]["shape"] == (80, 80)
    assert specs["signal_2d"]["shape"] == (24, 48)
    assert specs["wfc_2d"]["shape"] == (4, 4)


def test_expected_output_specs_sync_specula_shwfs_geometry():
    streams = importlib.import_module("pyrtc.streams")

    system_conf = {
        "specula": {
            "class_name": "pyrtc.hardware.specula_interface.SPECULAInterface",
            "param": {
                "main": {"pixel_pupil": 120, "pixel_pitch": 0.05},
                "source": {"polar_coordinates": [0.0, 0.0], "magnitude": 8, "wavelengthInNm": 750},
                "sh": {
                    "wavelengthInNm": 750,
                    "subap_wanted_fov": 1.6,
                    "sensor_pxscale": 0.2,
                    "subap_on_diameter": 10,
                    "subap_npx": 8,
                },
                "detector": {"size": [80, 80], "dt": 0.001, "bandw": 300},
                "dm": {"type_str": "zonal", "geom": "square", "n_act": 4, "obsratio": 0.0},
                "basis": {"type_str": "zernike", "obsratio": 0.0},
            },
        },
        "wfs": {
            "class_name": "pyrtc.hardware.specula_interface.SPECULAWFSensor",
            "resource": "specula",
            "width": 1,
            "height": 1,
            "dark_count": 1,
        },
        "slopes": {
            "type": "SHWFS",
            "signal_type": "slopes",
            "sub_ap_spacing": 1,
            "sub_ap_offset_x": 99,
            "sub_ap_offset_y": 99,
        },
        "wfc": {
            "class_name": "pyrtc.hardware.specula_interface.SPECULAWFCorrector",
            "resource": "specula",
            "num_modes": 10,
        },
    }

    specs = streams.expected_output_shm_specs_for_config(system_conf)

    assert system_conf["wfs"]["width"] == 80
    assert system_conf["wfs"]["height"] == 80
    assert system_conf["slopes"]["sub_ap_spacing"] == 8
    assert system_conf["slopes"]["sub_ap_offset_x"] == 0
    assert system_conf["slopes"]["sub_ap_offset_y"] == 0
    assert specs["signal"]["shape"] == (200,)


def test_specula_interface_selects_sh_sensor_for_shwfs(monkeypatch):
    _install_fake_specula(monkeypatch)

    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    conf = _specula_conf()
    conf["wfs"] = {"name": "wfs", "width": 40, "height": 40, "dark_count": 1, "functions": []}
    conf["slopes"] = {
        "type": "SHWFS",
        "signal_type": "slopes",
        "sub_ap_spacing": 4,
        "sub_ap_offset_x": 0,
        "sub_ap_offset_y": 0,
    }
    param = _specula_param()
    param.pop("pyramid", None)
    param["sh"] = {
        "wavelengthInNm": 750,
        "subap_wanted_fov": 0.8,
        "sensor_pxscale": 0.2,
        "subap_on_diameter": 10,
        "subap_npx": 4,
    }
    param["detector"] = {"size": [40, 40], "dt": 0.001, "bandw": 300}

    sim = module.SPECULAInterface(conf, param=param)
    wfs, _dm, _psf = sim.get_hardware()

    wfs.expose()

    assert sim.context.pyramid.__class__.__name__ == "_SH"
    assert wfs.read(block=False).shape == (40, 40)


def test_specula_standalone_bridge_syncs_pywfs_geometry(monkeypatch):
    _install_fake_specula(monkeypatch)

    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    conf = {
        "wfs": {"name": "wfs", "width": 1, "height": 1, "dark_count": 1, "functions": []},
        "slopes": {"type": "PYWFS", "signal_type": "slopes"},
        "wfc": {"name": "wfc", "num_actuators": 4, "num_modes": 4, "functions": []},
        "psf": {
            "name": "psf",
            "width": 1,
            "height": 1,
            "dark_count": 1,
            "integration": 1,
            "functions": [],
        },
    }
    param = _specula_param()
    param["pyramid"].update({"pup_diam": 6, "pup_dist": 8, "output_resolution": 12})
    param["detector"]["size"] = [12, 12]
    param["psf"] = {"wavelengthInNm": 1650, "nd": 1.0}
    param["psf"]["nd"] = 3.0

    sim = module.SPECULAInterface(conf, param=param)
    wfs, dm, _psf = sim.get_hardware()

    assert conf["wfs"]["width"] == 12
    assert conf["wfs"]["height"] == 12
    assert conf["slopes"]["pupils"] == ["2,2", "2,10", "10,2", "10,10"]
    assert conf["slopes"]["pupils_radius"] == 3
    assert conf["wfc"]["display_grid_size"] == 2
    assert conf["psf"]["width"] == 48
    assert conf["psf"]["height"] == 48
    assert dm.correction_vector_2d.shape == (2, 2)
    assert sim.context.psf.verbose is False

    wfs.expose()
    assert wfs.read(block=False).shape == (12, 12)


_CORNERS_5X5 = np.zeros(25, dtype=bool)
_CORNERS_5X5[[0, 4, 20, 24]] = True


def _weaken_fake_specula_dm(monkeypatch, weak):
    """Make the fake SPECULA DM's ``weak`` actuators barely reach the pupil."""

    dm_module = sys.modules["specula.processing_objects.dm"]
    base = dm_module.DM

    class _WeakEdgeDM(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            influence = np.array(self.ifunc_obj.influence_function, dtype=np.float32)
            influence[weak] *= 0.05
            self.ifunc_obj.influence_function = influence

    monkeypatch.setattr(dm_module, "DM", _WeakEdgeDM)


def test_specula_coupled_actuator_support_uses_in_pupil_influence():
    module = importlib.import_module("pyrtc.hardware.specula_interface")
    ifunc = np.eye(4, dtype=np.float32)
    ifunc[3] *= 0.05  # couples 5 % of the strongest actuator's influence

    support = module._coupled_actuator_support(ifunc)

    np.testing.assert_array_equal(support, [True, True, True, False])
    assert module._coupled_actuator_support(np.zeros((3, 2))).all()


def test_specula_dm_m2c_skips_actuators_that_barely_reach_the_pupil(monkeypatch):
    # A geometric cut at the pupil radius also dropped the edge actuators that
    # shape the pupil rim, which left the rim uncorrectable; the support now
    # comes from each actuator's influence inside the pupil.
    _install_fake_specula(monkeypatch)
    _weaken_fake_specula_dm(monkeypatch, _CORNERS_5X5)

    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    conf = {
        "wfs": {"name": "wfs", "width": 1, "height": 1, "dark_count": 1, "functions": []},
        "slopes": {"type": "PYWFS", "signal_type": "slopes"},
        "wfc": {"name": "wfc", "num_actuators": 25, "num_modes": 4, "functions": []},
    }
    param = _specula_param()
    param["dm"].update({"geom": "square", "circ_geom": False, "n_act": 5, "obsratio": 0.0})
    param["basis"]["obsratio"] = 0.0

    sim = module.SPECULAInterface(conf, param=param)
    _wfs, dm, _psf = sim.get_hardware()

    assert dm.M2C.shape[0] == _CORNERS_5X5.size
    assert np.all(dm.M2C[_CORNERS_5X5] == 0.0)
    assert np.any(dm.M2C[~_CORNERS_5X5] != 0.0)


def test_specula_circular_dm_uses_circular_display_diameter(monkeypatch):
    _install_fake_specula(monkeypatch)

    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    param = _specula_param()
    param["dm"] = {
        "height": 0.0,
        "type_str": "zonal",
        "n_act": 2,
        "circ_geom": True,
        "obsratio": 0.0,
    }

    assert module.derive_specula_wfc_display_geometry(param)["display_grid_size"] == 3
    layout, rows, cols = module._circular_zonal_display_mapping(2, 0.0)
    assert layout.shape == (3, 3)
    assert len(rows) == 7
    assert len(cols) == 7

    larger_layout, larger_rows, larger_cols = module._circular_zonal_display_mapping(8, 0.0)
    assert larger_layout.shape == (12, 12)
    assert len(set(zip(larger_rows.tolist(), larger_cols.tolist()))) == 61


def test_specula_interface_updates_live_atmosphere_controls(monkeypatch):
    _install_fake_specula(monkeypatch)

    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    sim = module.SPECULAInterface(_specula_conf(), param=_specula_param())

    old_atmo = sim.context.atmo
    sim.seeing = 0.35
    sim.wind_speed = [7.5]
    sim.wind_direction = [45.0]
    sim.atmo_L0 = [30.0]
    sim.use_atmosphere = False

    assert sim.seeing == pytest.approx(0.35)
    assert sim.wind_speed == [7.5]
    assert sim.wind_direction == [45.0]
    assert sim.atmo_L0 == [30.0]
    assert sim.context.atmo is not old_atmo
    assert sim.use_atmosphere is False
    assert sim.context.atmosphere_enabled is False


def test_specula_standalone_bridge_exposes_frames_and_updates_dm(monkeypatch):
    init_calls = _install_fake_specula(monkeypatch)

    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    sim = module.SPECULAInterface(_specula_conf(), param=_specula_param())
    wfs, dm, _psf = sim.get_hardware()

    wfs.expose()
    initial = wfs.read(block=False)

    dm.write(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    dm.send_to_hardware()
    wfs.expose()
    updated = wfs.read(block=False)

    assert init_calls == [(-1, 1)]
    assert initial.shape == (8, 8)
    assert updated.shape == (8, 8)
    assert np.any(updated != initial)
    assert np.isclose(sim.context.command.value[0], 1.0)
    assert dm.correction_vector_2d is not None
    assert int(np.count_nonzero(dm.layout)) == dm.num_actuators
    assert dm.M2C.shape == (dm.num_actuators, dm.num_modes)


def test_specula_wfc_2d_is_written_once_per_command_in_actuator_order(monkeypatch):
    _install_fake_specula(monkeypatch)
    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")
    sim = module.SPECULAInterface(_specula_conf(), param=_specula_param())
    _wfs, dm, _psf = sim.get_hardware()
    try:
        # Actuators of a ring-ordered DM do not follow the rows of the layout.
        rows, cols = np.array([1, 0, 1, 0]), np.array([1, 0, 0, 1])
        dm.display_sites = (rows, cols)
        dm.set_m2c(np.eye(4, dtype=np.float32))
        stream = dm._stream_object("wfc_2d")
        count = stream.count
        dm.write(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        dm.send_to_hardware()
        assert stream.count == count + 1
        np.testing.assert_array_equal(stream.read(), [[2.0, 4.0], [3.0, 1.0]])
    finally:
        sim.close()


def test_closing_a_standalone_specula_bridge_closes_its_components(monkeypatch):
    _install_fake_specula(monkeypatch)
    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")
    conf = _specula_conf()
    conf["wfs"]["functions"] = ["expose"]
    sim = module.SPECULAInterface(conf, param=_specula_param())
    wfs, dm, _psf = sim.get_hardware()
    wfs.start()
    sim.close(2.0)
    try:
        assert not any(thread.is_alive() for thread in wfs.work_threads)
        assert wfs._closed and dm._closed
        sim.close()  # idempotent
    finally:
        wfs.close()


def test_specula_standalone_bridge_honours_use_atmosphere(monkeypatch):
    _install_fake_specula(monkeypatch)

    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    default_sim = module.SPECULAInterface(_specula_conf(), param=_specula_param())
    assert default_sim.use_atmosphere is True
    assert default_sim.context.atmosphere_enabled is True

    conf = {**_specula_conf(), "specula": {"use_atmosphere": False}}
    sim = module.SPECULAInterface(conf, param=_specula_param())
    assert sim.use_atmosphere is False
    assert sim.context.atmosphere_enabled is False

    # Toggling the atmosphere must refresh a propagation input so the next
    # frame is re-propagated instead of repeating the stale one (#39).
    sim.context.step_index = 7
    sim.add_atmosphere()
    assert sim.context.pupilstop.generation_time == sim.context.scheduled_time_t()


@pytest.mark.parametrize("specula_1_1", [True, False])
def test_specula_atmosphere_toggle_recaptures_propagation_graph(monkeypatch, specula_1_1):
    # On a GPU, AtmoPropagation replays a CUDA graph captured over the layer
    # list at setup(); without a new capture, attaching the atmosphere later
    # left every frame flat.
    _install_fake_specula(monkeypatch)
    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")
    conf = {**_specula_conf(), "specula": {"use_atmosphere": False}}
    sim = module.SPECULAInterface(conf, param=_specula_param())
    prop = sim.context.prop
    calls = []
    prop.cuda_graph = object()
    if specula_1_1:
        prop.invalidate_graph = lambda: calls.append("invalidate_graph")
    else:
        prop.build_stream = lambda: calls.append("build_stream")

    sim.add_atmosphere()
    sim.remove_atmosphere()

    assert calls == ["invalidate_graph" if specula_1_1 else "build_stream"] * 2


def test_oopao_interface_builds_from_param_dict_and_keeps_source_overrides(monkeypatch):
    module, _, _, _, _, _ = _install_fake_oopao(monkeypatch)

    param = {
        "resolution": 40,
        "diameter": 8,
        "samplingTime": 0.001,
        "centralObstruction": 0.112,
        "ngs_band": "R",
        "ngs_magnitude": 9,
        "science_band": "K",
        "science_magnitude": 5,
        "r0": 0.3,
        "L0": 30,
        "fractionalR0": [0.45, 0.1, 0.1, 0.25, 0.1],
        "windSpeed": [10, 12, 11, 15, 20],
        "windDirection": [0, 72, 144, 216, 288],
        "altitude": [0, 1000, 5000, 10000, 12000],
        "nSubap": 10,
        "mechCoupling": 0.45,
        "modulation": 5,
        "lightRatio": 0.1,
        "n_pix_separation": 4,
        "psfCentering": False,
        "postProcessing": "slopesMaps",
    }

    sim = module.OOPAOInterface(_oopao_conf(), param=param)

    assert sim.context.ngs.optBand == "R"
    assert sim.context.ngs.magnitude == 9
    assert sim.context.src.optBand == "K"
    assert sim.context.src.magnitude == 5
    assert sim.context.tel is not sim.context.tel_psf
    assert sim.context.atm.initialized_with is sim.context.tel
    assert sim.context.dm.kwargs["nSubap"] == 10
    assert sim.context.dm.kwargs["altitude"] is None
    assert sim.context.wfs.kwargs["lightRatio"] == 0.1
    assert sim.context.tel.kwargs["centralObstruction"] == 0.112
    assert sim.context.tel_psf.kwargs["centralObstruction"] == 0.112


def test_oopao_interface_only_passes_optional_object_kwargs_when_present(monkeypatch):
    module, _, _, _, _, _ = _install_fake_oopao(monkeypatch)

    param = {
        "resolution": 40,
        "diameter": 8,
        "samplingTime": 0.001,
        "ngs_band": "R",
        "ngs_magnitude": 9,
        "science_band": "K",
        "science_magnitude": 5,
        "r0": 0.3,
        "L0": 30,
        "fractionalR0": [0.45, 0.1, 0.1, 0.25, 0.1],
        "windSpeed": [10, 12, 11, 15, 20],
        "windDirection": [0, 72, 144, 216, 288],
        "altitude": [0, 1000, 5000, 10000, 12000],
        "nSubap": 10,
        "mechCoupling": 0.45,
        "modulation": 5,
        "lightRatio": 0.1,
        "n_pix_separation": 4,
        "psfCentering": False,
        "postProcessing": "slopesMaps",
    }

    sim = module.OOPAOInterface(_oopao_conf(), param=param)

    assert sim.context.tel.kwargs["centralObstruction"] is None
    assert sim.context.tel_psf.kwargs["centralObstruction"] is None


def test_oopao_interface_accepts_prebuilt_objects(monkeypatch):
    module, FakeTelescope, FakeSource, FakeAtmosphere, FakeDM, FakePyramid = _install_fake_oopao(
        monkeypatch
    )

    tel = FakeTelescope(resolution=40, diameter=8, samplingTime=0.001, centralObstruction=0.112)
    tel_psf = FakeTelescope(resolution=40, diameter=8, samplingTime=0.001, centralObstruction=0.112)
    ngs = FakeSource(optBand="I", magnitude=8)
    src = FakeSource(optBand="K", magnitude=4)
    atm = FakeAtmosphere(
        telescope=tel,
        r0=0.3,
        L0=30,
        windSpeed=[10, 12, 11, 15, 20],
        fractionalR0=[0.45, 0.1, 0.1, 0.25, 0.1],
        windDirection=[0, 72, 144, 216, 288],
        altitude=[0, 1000, 5000, 10000, 12000],
    )
    dm = FakeDM(telescope=tel, nSubap=10, mechCoupling=0.45)
    wfs = FakePyramid(
        nSubap=10,
        telescope=tel,
        modulation=5,
        lightRatio=0.1,
        n_pix_separation=4,
        psfCentering=False,
        postProcessing="slopesMaps",
    )

    sim = module.OOPAOInterface(
        _oopao_conf(),
        tel=tel,
        tel_psf=tel_psf,
        ngs=ngs,
        src=src,
        atm=atm,
        dm=dm,
        wfs=wfs,
    )

    assert sim.context.tel is tel
    assert sim.context.tel_psf is tel_psf
    assert sim.context.ngs is ngs
    assert sim.context.src is src
    assert sim.context.atm is atm
    assert sim.context.dm is dm
    assert sim.context.wfs is wfs

    sim.close()
    assert all(component._closed for component in sim.get_hardware())


def test_oopao_interface_requires_param_or_objects(monkeypatch):
    module, _, _, _, _, _ = _install_fake_oopao(monkeypatch)

    with pytest.raises(
        ValueError, match="requires either param=<mapping> or param_file=<YAML path>"
    ):
        module.OOPAOInterface(_oopao_conf())


def test_oopao_wfs_static_dm_does_not_accumulate_without_atmosphere(monkeypatch):
    from testsupport import private_stream

    fake_wfs_module = importlib.import_module("pyrtc.wavefront_sensor")
    monkeypatch.setattr(fake_wfs_module, "create_stream", private_stream)

    class _FakeSource:
        def __init__(self):
            self.tag = "source"
            self.mask = 1
            self.OPD = None
            self.OPD_no_pupil = None
            self.optical_path = []

        def __mul__(self, obj):
            obj.relay(self)
            return self

        def __pow__(self, obj):
            if hasattr(obj, "src"):
                obj.src = self
            self.optical_path = []
            self.reset()
            self * obj
            return self

        def reset(self):
            self.mask = 1
            self.OPD = None
            self.OPD_no_pupil = None

    class _FakeTelescope:
        def __init__(self, *args, **kwargs):
            self.tag = "telescope"
            self.isPaired = False
            self.pupil = np.ones((2, 2), dtype=bool)
            self.src = None

        def relay(self, src):
            self.src = src
            src.mask = self.pupil.copy()
            if src.OPD is None:
                src.OPD_no_pupil = np.zeros(self.pupil.shape, dtype=np.float64)
            src.OPD = src.OPD_no_pupil * src.mask

    class _FakeDM:
        def __init__(self, *args, **kwargs):
            self.tag = "dm"
            self.validAct = np.ones((4,), dtype=bool)
            self.OPD = np.ones((2, 2), dtype=np.float64) * 2.0
            self.coefs = 0

        def relay(self, src):
            src.OPD_no_pupil = src.OPD_no_pupil + self.OPD
            src.OPD = src.OPD_no_pupil * src.mask

    class _FakeAtmosphere:
        def __init__(self, *args, **kwargs):
            self.tag = "atmosphere"

        def initializeAtmosphere(self, telescope):
            return None

        def update(self):
            return None

    class _FakePyramid:
        def __init__(self, *args, **kwargs):
            self.tag = "wfs"
            self.cam = types.SimpleNamespace(frame=np.zeros((2, 2), dtype=np.float32))

        def relay(self, src):
            level = float(np.sum(src.OPD_no_pupil))
            self.cam.frame = np.full((2, 2), level, dtype=np.float32)

    fake_oopao_pkg = types.ModuleType("OOPAO")
    monkeypatch.setitem(sys.modules, "OOPAO", fake_oopao_pkg)
    monkeypatch.setitem(
        sys.modules, "OOPAO.Atmosphere", types.SimpleNamespace(Atmosphere=_FakeAtmosphere)
    )
    monkeypatch.setitem(
        sys.modules, "OOPAO.DeformableMirror", types.SimpleNamespace(DeformableMirror=_FakeDM)
    )
    monkeypatch.setitem(sys.modules, "OOPAO.Pyramid", types.SimpleNamespace(Pyramid=_FakePyramid))
    monkeypatch.setitem(sys.modules, "OOPAO.Source", types.SimpleNamespace(Source=_FakeSource))
    monkeypatch.setitem(
        sys.modules, "OOPAO.Telescope", types.SimpleNamespace(Telescope=_FakeTelescope)
    )

    sys.modules.pop("pyrtc.hardware.oopao_interface", None)
    module = importlib.import_module("pyrtc.hardware.oopao_interface")

    fake_context = types.SimpleNamespace(
        tel=_FakeTelescope(),
        ngs=_FakeSource(),
        atm=_FakeAtmosphere(),
        dm=_FakeDM(),
        wfs=_FakePyramid(),
        register_component=lambda *args, **kwargs: None,
    )
    sensor = module._OOPAOWFSensor(
        {"name": "wfs", "width": 2, "height": 2, "dark_count": 1, "functions": []},
        fake_context,
    )

    sensor.expose()
    first = sensor.data.copy()
    sensor.expose()
    second = sensor.data.copy()

    assert np.array_equal(first, second)
    assert np.all(first == 8)

    # A frame brighter than uint16 saturates instead of wrapping to a dark one.
    fake_context.dm.OPD = np.full((2, 2), 20000.0)
    sensor.expose()
    assert np.all(sensor.data == 65535)


def test_specula_wfs_frame_saturates_instead_of_wrapping():
    import threading

    module = importlib.import_module("pyrtc.hardware.specula_interface")
    pixels = np.array([[-3.0, 100.0], [65535.0, 70000.0]], dtype=np.float32)
    context = types.SimpleNamespace(
        _lock=threading.Lock(),
        _step_locked=lambda: None,
        _bindings=types.SimpleNamespace(cpu_array=lambda array: array),
        detector=types.SimpleNamespace(
            outputs={"out_pixels": types.SimpleNamespace(pixels=pixels)}
        ),
    )
    owner = next(cls for cls in vars(module).values() if hasattr(cls, "capture_wfs"))

    frame = owner.capture_wfs(context)

    assert frame.dtype == np.uint16
    np.testing.assert_array_equal(frame, [[0, 100], [65535, 65535]])


def _oopao_param():
    return {
        "resolution": 40,
        "diameter": 8,
        "samplingTime": 0.001,
        "r0": 0.3,
        "L0": 30,
        "fractionalR0": [1.0],
        "windSpeed": [10],
        "windDirection": [0],
        "altitude": [0],
        "nSubap": 1,
        "mechCoupling": 0.45,
        "modulation": 5,
        "lightRatio": 0.1,
        "n_pix_separation": 4,
        "psfCentering": False,
        "postProcessing": "slopesMaps",
    }


def test_oopao_wfc_defaults_to_identity_without_basis(monkeypatch):
    module, _, _, _, _, _ = _install_fake_oopao(monkeypatch)

    sim = module.OOPAOInterface(_oopao_conf(), param=_oopao_param())
    _wfs, dm, _psf = sim.get_hardware()

    assert dm.m2c_source == "identity"
    np.testing.assert_allclose(dm.M2C, np.eye(4))


def test_oopao_wfc_builds_basis_from_valid_actuator_layout(monkeypatch):
    from pyrtc.modal_basis import build_m2c, parse_basis_config

    module, _, _, _, _, _ = _install_fake_oopao(monkeypatch)
    conf = _oopao_conf()
    conf["wfc"].update({"num_modes": 2, "basis": {"type": "zernike", "pupil_diameter": 8.0}})

    sim = module.OOPAOInterface(conf, param=_oopao_param())
    _wfs, dm, _psf = sim.get_hardware()

    assert dm.m2c_source == "basis"
    expected = build_m2c(
        parse_basis_config({"type": "zernike", "pupil_diameter": 8.0}),
        num_modes=2,
        layout=np.ones((2, 2), dtype=bool),
    )
    np.testing.assert_allclose(dm.M2C, expected, atol=1e-6)


def test_oopao_wfc_prefers_dm_coordinates_and_telescope_diameter(monkeypatch):
    module, FakeTelescope, _, _, FakeDM, _ = _install_fake_oopao(monkeypatch)
    # OOPAO stores valid-actuator coordinates in metres, row-major like validAct.
    coordinates = np.array([[-2.0, -2.0], [2.0, -2.0], [-2.0, 2.0], [2.0, 2.0]])
    monkeypatch.setattr(FakeDM, "coordinates", coordinates, raising=False)
    monkeypatch.setattr(FakeTelescope, "D", 8.0, raising=False)
    conf = _oopao_conf()
    conf["wfc"].update(
        {
            "num_modes": 2,
            "basis": {"type": "zernike", "normalize": "none", "orthonormalize": False},
        }
    )

    sim = module.OOPAOInterface(conf, param=_oopao_param())
    _wfs, dm, _psf = sim.get_hardware()

    # Tip on those coordinates with the (fake) telescope's 8 m pupil is x / 4 m,
    # times the Noll normalization factor 2.
    np.testing.assert_allclose(dm.M2C[:, 0], 2.0 * coordinates[:, 0] / 4.0, atol=1e-6)


def test_specula_wfc_uses_aobasis_when_wfc_basis_is_set(monkeypatch):
    _install_fake_specula(monkeypatch)
    _weaken_fake_specula_dm(monkeypatch, _CORNERS_5X5)

    sys.modules.pop("pyrtc.hardware.specula_interface", None)
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    conf = {
        "wfs": {"name": "wfs", "width": 1, "height": 1, "dark_count": 1, "functions": []},
        "slopes": {"type": "PYWFS", "signal_type": "slopes"},
        "wfc": {
            "name": "wfc",
            "num_actuators": 25,
            "num_modes": 4,
            "functions": [],
            "basis": {"type": "kl"},
        },
    }
    param = _specula_param()
    param["dm"].update({"geom": "square", "circ_geom": False, "n_act": 5, "obsratio": 0.0})

    sim = module.SPECULAInterface(conf, param=param)
    _wfs, dm, _psf = sim.get_hardware()

    assert dm.m2c_source == "basis"
    assert dm.M2C.shape == (25, 4)
    assert np.all(dm.M2C[_CORNERS_5X5] == 0.0)
    assert np.linalg.matrix_rank(dm.M2C[~_CORNERS_5X5]) == 4
    np.testing.assert_allclose(np.abs(dm.M2C).max(axis=0), 1.0, rtol=1e-6)


def test_specula_zonal_actuator_positions_match_geometry():
    module = importlib.import_module("pyrtc.hardware.specula_interface")

    square = module._zonal_actuator_positions("square", 3, npixels=11, pixel_pitch=0.1)
    # Corners of the pixel grid, 0.5 m from the centre, row-major (x fastest).
    np.testing.assert_allclose(square[0], [-0.5, -0.5])
    np.testing.assert_allclose(square[2], [0.5, -0.5])
    np.testing.assert_allclose(square[4], [0.0, 0.0])

    circular = module._zonal_actuator_positions("circular", 5, npixels=11, pixel_pitch=0.1)
    layout, _rows, _cols = module._circular_zonal_display_mapping(5, 0.0)
    assert circular.shape == (int(layout.sum()), 2)
    np.testing.assert_allclose(circular[0], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.max(np.linalg.norm(circular, axis=1)), 0.5)
