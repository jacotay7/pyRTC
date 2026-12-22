import importlib
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from pyrtc import RTCManager, clear_shms
from pyrtc.config_schema import read_system_config
from pyrtc.streams import expected_output_shm_specs_for_config
from testsupport import private_synthetic_config


CONFIG_PATH = Path(__file__).resolve().parents[1] / "examples" / "synthetic_shwfs" / "config.yaml"


def test_expected_stream_specs_match_example_config():
    specs = expected_output_shm_specs_for_config(read_system_config(CONFIG_PATH))

    assert specs["wfs"]["shape"] == (49, 49)
    assert specs["signal"]["shape"] == (98,)
    assert specs["signal_2d"]["shape"] == (14, 7)
    assert specs["wfc_2d"]["shape"] == (11, 11)
    assert specs["psf_short"]["shape"] == (64, 64)


def test_synthetic_wfc_default_layout_matches_expected_shape():
    from pyrtc.hardware.synthetic_systems import SyntheticWFC

    config = read_system_config(CONFIG_PATH)
    names = {name: f"{name}_{uuid.uuid4().hex[:8]}" for name in ("wfc", "wfc_2d")}
    config["wfc"]["input_streams"] = {"wfc": names["wfc"]}
    config["wfc"]["output_streams"] = dict(names)
    wfc = SyntheticWFC(config["wfc"])

    try:
        assert wfc.layout.shape == (11, 11)
        assert int(np.count_nonzero(wfc.layout)) == 97
        assert wfc.correction_vector_2d.read().shape == (11, 11)
        assert wfc.correction_vector_2d is not None
    finally:
        wfc.close()
        clear_shms(list(names.values()))


def test_hardware_package_import_is_lazy(capsys):
    for module_name in [
        "pyrtc.hardware",
        "pyrtc.hardware.alpao_dm",
        "pyrtc.hardware.synthetic_systems",
    ]:
        sys.modules.pop(module_name, None)

    hardware = importlib.import_module("pyrtc.hardware")
    captured = capsys.readouterr()

    assert captured.out == ""
    assert "pyrtc.hardware.alpao_dm" not in sys.modules
    assert hardware.SyntheticSHWFS.__name__ == "SyntheticSHWFS"


def test_synthetic_example_drives_wfc2d_nonzero(tmp_path):
    config_path, names = private_synthetic_config(tmp_path)
    try:
        with RTCManager.from_config_file(config_path) as manager:
            manager.start()
            wfc = manager.get_component("wfc")
            deadline = time.monotonic() + 10.0
            while not np.any(wfc.correction_vector_2d.read()):
                assert time.monotonic() < deadline, "no command reached wfc_2d"
                time.sleep(0.01)
            assert np.any(wfc.read(block=False))
    finally:
        clear_shms(names.values())
