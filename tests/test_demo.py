from importlib import metadata
from pathlib import Path
import uuid

import pytest

from pyrtc import RTCManager
from pyrtc.config_schema import read_system_config
from pyrtc.scripts import demo


def test_demo_closes_the_loop_on_private_streams(capsys):
    open_rms, closed_rms = demo.run_demo(1.0, prefix=f"t{uuid.uuid4().hex[:8]}_")

    assert closed_rms < 0.5 * open_rms
    assert "Strehl" in capsys.readouterr().out


def test_init_writes_a_config_that_starts_anywhere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert demo.init_main(["my_system.yaml"]) == 0

    # Only the build plan: the config names the default streams, which a real
    # system on this host may use.
    config = read_system_config("my_system.yaml")
    manager = RTCManager.from_config(config)
    assert {"wfs", "slopes", "loop", "wfc", "psf"} <= set(config)
    for section in ("wfs", "slopes", "loop", "wfc", "psf"):
        assert manager._resolve_component_class(section).__name__ == config[section]["class_name"]

    with pytest.raises(SystemExit):  # never overwrites
        demo.init_main(["my_system.yaml"])


def test_config_is_found_in_an_installed_wheel(tmp_path, monkeypatch):
    checkout = Path(demo.pyrtc.__file__).resolve().parents[1]
    expected = demo.load_example_config()

    class _File(type(Path())):
        def locate(self):
            return checkout / demo.EXAMPLE_CONFIG

    recorded = _File("../../../share/pyrtc", demo.EXAMPLE_CONFIG)
    monkeypatch.setattr(metadata, "files", lambda name: [_File("pyrtc/loop.py"), recorded])
    monkeypatch.setattr(demo.pyrtc, "__file__", str(tmp_path / "pyrtc" / "__init__.py"))
    assert demo.load_example_config() == expected
