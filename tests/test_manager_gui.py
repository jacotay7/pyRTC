import copy
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from testsupport import private_synthetic_config
from pyrtc import RTCManager, clear_shms
from pyrtc.config_schema import read_system_config
from pyrtc.gui.manager_adapter import (
    ManagerAdapter,
    _coerce_runtime_value,
    _is_live_runtime_field,
    _ordered_sections,
    format_parameter_value,
)
from pyrtc.scripts import manager_gui


REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CONFIG_PATH = REPO_ROOT / "examples" / "synthetic_shwfs" / "config.yaml"


def _write_config(path, *, mode="hard-rtc"):
    text = SYNTHETIC_CONFIG_PATH.read_text(encoding="utf-8")
    text = text.replace("mode: soft-rtc", f"mode: {mode}")
    text = text.replace("  gain: 0.3\n", "  gain: 0.3  # tuned on sky\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def test_save_keeps_the_selected_mode_and_backs_up_comments(tmp_path):
    path = tmp_path / "config.yaml"
    original = _write_config(path)
    adapter = ManagerAdapter()
    adapter.load_config(str(path))
    assert adapter.selected_mode() == "hard-rtc"

    adapter.set_mode("soft-rtc")
    adapter.save_config()

    assert read_system_config(path, validate=False)["manager"]["mode"] == "soft-rtc"
    assert Path(adapter.backup_path).read_text(encoding="utf-8") == original

    adapter.save_config()  # no comments left, so the backup is not overwritten
    assert adapter.backup_path is None
    assert (tmp_path / "config.yaml.bak").read_text(encoding="utf-8") == original


def _check_save_as_keeps_relative_paths(tmp_path, *, validate_first):
    _write_config(tmp_path / "a" / "config.yaml")
    adapter = ManagerAdapter()
    adapter.load_config(str(tmp_path / "a" / "config.yaml"))
    if validate_first:
        # The class_file entries are relative to the example's directory.
        for section in adapter.config.values():
            section.pop("class_file", None)
        adapter.config["manager"].pop("component_files")
        adapter._rebuild_manager()
        adapter.validate()

    target = tmp_path / "b" / "c" / "config.yaml"
    target.parent.mkdir(parents=True)
    adapter.save_config(str(target))

    saved = read_system_config(target, validate=False)
    assert saved["loop"]["im_file"] == "../../a/synthetic_im.npy"
    assert adapter.manager.config_path == str(target.resolve())


def test_save_as_keeps_relative_paths_pointing_at_the_same_files(tmp_path):
    _check_save_as_keeps_relative_paths(tmp_path, validate_first=False)


def test_save_as_after_validate_keeps_relative_paths(tmp_path):
    _check_save_as_keeps_relative_paths(tmp_path, validate_first=True)


def test_manager_gui_parser_supports_mode_theme_and_refresh():
    parser = manager_gui._build_arg_parser()
    args = parser.parse_args(
        [str(SYNTHETIC_CONFIG_PATH), "--mode", "hard", "--theme", "light", "--refresh-ms", "1500"]
    )

    assert args.config == str(SYNTHETIC_CONFIG_PATH)
    assert args.mode == "hard"
    assert args.theme == "light"
    assert args.refresh_ms == 1500


def test_manager_adapter_builds_graph_snapshot_from_synthetic_config():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))

    snapshot = adapter.build_graph_snapshot()

    section_names = [node.section_name for node in snapshot.nodes]
    edges = {
        (edge.source_section, edge.target_section, edge.source_stream) for edge in snapshot.edges
    }

    assert snapshot.config_path == str(SYNTHETIC_CONFIG_PATH.resolve())
    assert {"wfs", "slopes", "loop", "wfc", "psf"}.issubset(section_names)
    assert ("wfs", "slopes", "wfs") in edges
    assert ("slopes", "loop", "signal") in edges
    assert ("loop", "wfc", "wfc") in edges


def test_graph_snapshot_carries_component_safety_alerts():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))
    status = {
        "state": "running",
        "components": {
            "loop": {
                "state": "running",
                "safety": {"alerts": ["signal stale for 2.0 s (producer exited); action=hold"]},
            },
            "wfc": {"state": "running", "safety": {"alerts": []}},
        },
    }

    snapshot = adapter.build_graph_snapshot(status)
    nodes = {node.section_name: node for node in snapshot.nodes}

    assert nodes["loop"].alerts == ("signal stale for 2.0 s (producer exited); action=hold",)
    assert nodes["wfc"].alerts == ()
    assert nodes["wfs"].alerts == ()


def test_manager_adapter_uses_persisted_graph_positions_from_config():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))
    adapter.set_component_position("loop", 321.5, 654.25)

    snapshot = adapter.build_graph_snapshot()
    loop_node = next(node for node in snapshot.nodes if node.section_name == "loop")

    assert loop_node.x == 321.5
    assert loop_node.y == 654.25
    assert snapshot.metadata["positions"]["loop"] == {"x": 321.5, "y": 654.25}


def test_manager_adapter_can_initialize_empty_config_for_build_mode():
    adapter = ManagerAdapter()

    config = adapter.initialize_empty_config(mode="hard-rtc")

    assert config["manager"]["mode"] == "hard-rtc"
    assert config["streams"] == {}
    assert config["metadata"] == {}
    assert adapter.is_loaded() is True


def test_manager_adapter_set_parameter_updates_loaded_config():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))

    updated = adapter.set_parameter("loop", "gain", "0.55")

    assert updated == 0.55
    assert adapter.config["loop"]["gain"] == 0.55
    assert adapter.get_parameter("loop", "gain") == 0.55


def test_manager_adapter_surfaces_runtime_parameter_hooks_and_applies_live_values():
    class _FakeComponent:
        @staticmethod
        def gui_runtime_parameters(_conf):
            return [
                {
                    "name": "seeing",
                    "type": "float",
                    "description": "Live seeing control",
                    "default": 0.8,
                }
            ]

        def __init__(self):
            self.seeing = 0.8

    class _FakeRuntime:
        mode = "soft-rtc"
        component_class = _FakeComponent

    class _FakeManager:
        def __init__(self, component):
            self.state = "running"
            self.runtimes = {"specula": _FakeRuntime()}
            self.config = {"specula": {"class_name": "fake.Specula"}}
            self._component = component

        def get_component(self, section_name):
            return self._component

        def status(self):
            return {
                "components": {"specula": {"state": "running", "mode": "soft-rtc"}},
                "state": "running",
            }

    adapter = ManagerAdapter()
    adapter.config = {"specula": {"class_name": "fake.Specula"}}
    adapter.manager = _FakeManager(_FakeComponent())

    rows = adapter.get_component_parameters("specula")
    seeing_row = next(row for row in rows if row["name"] == "seeing")
    assert seeing_row["type"] == "float"
    assert seeing_row["value"] == 0.8

    updated = adapter.set_parameter("specula", "seeing", "0.55")

    assert updated == 0.55
    assert adapter.manager.get_component("specula").seeing == 0.55
    assert "seeing" not in adapter.config["specula"]


def test_manager_adapter_build_exposes_built_state(tmp_path):
    adapter = ManagerAdapter()
    config_path, names = private_synthetic_config(tmp_path)

    try:
        adapter.load_config(str(config_path))
        status = adapter.build()

        assert status["state"] == "built"
        assert status["components"]["wfs"]["state"] == "built"
        wfs = adapter.manager.get_component("wfs")
        old_manager = adapter.manager

        # Replacing the manager (config edit, reload) closes the old one.
        adapter.load_config(str(config_path))

        assert old_manager.state == "closed"
        assert wfs.alive is False
        assert adapter.manager is not old_manager
    finally:
        adapter.close()
        clear_shms(sorted(set(names.values())))


def test_manager_adapter_prefers_common_viewer_streams():
    adapter = ManagerAdapter()
    adapter.config = read_system_config(SYNTHETIC_CONFIG_PATH, validate=False)
    adapter.config_path = str(SYNTHETIC_CONFIG_PATH.resolve())
    adapter.manager = RTCManager.from_config(adapter.config, config_path=adapter.config_path)

    streams = adapter.suggested_viewer_streams()

    assert streams == ["wfs_raw", "wfs", "signal_2d", "wfc_2d", "psf_short", "psf_long"]


def test_runtime_field_policy_keeps_functions_config_only():
    assert _is_live_runtime_field("gain") is True
    assert _is_live_runtime_field("functions") is False
    assert _is_live_runtime_field("im_file") is False


def test_manager_adapter_skips_hard_runtime_rpc_for_config_only_fields():
    class _FakeLauncher:
        def __init__(self):
            self.calls = []
            self.last_error = None

        def get_property(self, name):
            self.calls.append(name)
            return -1

    class _FakeRuntime:
        mode = "hard-rtc"

    adapter = ManagerAdapter()
    adapter.config = read_system_config(SYNTHETIC_CONFIG_PATH, validate=False)
    adapter.config_path = str(SYNTHETIC_CONFIG_PATH.resolve())
    adapter.manager = RTCManager.from_config(adapter.config, config_path=adapter.config_path)
    adapter.manager.state = "running"
    launcher = _FakeLauncher()
    adapter.manager.runtimes = {"loop": _FakeRuntime()}
    adapter.manager.get_component = lambda section_name: launcher

    value = adapter.get_parameter("loop", "functions", fallback=["standard_integrator"])

    assert value == ["standard_integrator"]
    assert launcher.calls == []


def test_ordered_sections_excludes_manager_metadata_sections():
    config = read_system_config(SYNTHETIC_CONFIG_PATH, validate=False)

    sections = _ordered_sections(config)

    assert "wfs" in sections
    assert "loop" in sections
    assert "manager" not in sections


def test_manager_adapter_mode_switch_rebuilds_manager_when_stopped():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH), mode="soft-rtc")

    status = adapter.set_mode("hard-rtc")

    assert status["mode"] == "hard-rtc"
    assert adapter.selected_mode() == "hard-rtc"


def test_manager_adapter_rejects_restart_for_non_runtime_section():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))

    try:
        adapter.restart_component("manager")
    except KeyError as exc:
        assert exc.args == ("manager",)
    else:
        raise AssertionError("Expected KeyError for non-runtime section")


def test_manager_adapter_lists_zero_arg_component_functions():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))

    functions = adapter.get_component_functions("wfc")
    names = {row["name"] for row in functions}

    assert "flatten" in names
    assert "send_to_hardware" not in names
    assert "start" not in names


def test_manager_adapter_runs_zero_arg_component_function_on_soft_runtime():
    class _FakeComponent:
        def __init__(self):
            self.flatten_calls = 0

        def flatten(self):
            self.flatten_calls += 1
            return 123

    class _FakeRuntime:
        mode = "soft-rtc"
        component_class = _FakeComponent

    class _FakeManager:
        def __init__(self, component):
            self.runtimes = {"wfc": _FakeRuntime()}
            self._component = component

        def get_component(self, section_name):
            return self._component

        def status(self):
            return {"components": {"wfc": {"state": "running"}}, "state": "running"}

    component = _FakeComponent()
    adapter = ManagerAdapter()
    adapter.config = read_system_config(SYNTHETIC_CONFIG_PATH, validate=False)
    adapter.manager = _FakeManager(component)

    result = adapter.run_component_function("wfc", "flatten")

    assert result == 123
    assert component.flatten_calls == 1


def test_manager_adapter_runs_zero_arg_component_function_on_hard_runtime():
    class _FakeLauncher:
        def __init__(self):
            self.calls = []
            self.last_error = None

        def run(self, function_name, timeout=None):
            self.calls.append((function_name, timeout))
            return 1

    class _FakeComponentClass:
        def flatten(self):
            return None

    class _FakeRuntime:
        mode = "hard-rtc"
        component_class = _FakeComponentClass

    class _FakeManager:
        def __init__(self, launcher):
            self.runtimes = {"wfc": _FakeRuntime()}
            self._launcher = launcher

        def get_component(self, section_name):
            return self._launcher

        def status(self):
            return {"components": {"wfc": {"state": "running"}}, "state": "running"}

    launcher = _FakeLauncher()
    adapter = ManagerAdapter()
    adapter.config = read_system_config(SYNTHETIC_CONFIG_PATH, validate=False)
    adapter.manager = _FakeManager(launcher)

    result = adapter.run_component_function("wfc", "flatten")

    assert result == 1
    assert launcher.calls == [("flatten", math.inf)]  # not the 0.25 s RPC timeout


def test_a_long_function_of_a_hard_component_can_finish_or_be_stopped(tmp_path):
    """compute_im outlasts the RPC timeout, and Stop ends one that hangs (#246)."""
    config_path, names = private_synthetic_config(tmp_path, include_psf=False)
    adapter = ManagerAdapter()
    adapter.load_config(str(config_path))
    adapter.config["manager"]["component_modes"] = {"loop": "hard-rtc"}
    outcome = []

    def _calibrate():
        try:
            outcome.append(adapter.run_component_function("loop", "compute_im"))
        except RuntimeError as exc:
            outcome.append(exc)

    try:
        adapter.start()
        manager = adapter.manager
        loop = manager.get_component("loop")
        loop.set_property("num_iters_im", 400, timeout=10)
        start = time.monotonic()
        _calibrate()
        assert outcome == [1]
        assert time.monotonic() - start > manager.runtimes["loop"].rpc_timeout

        loop.set_property("num_iters_im", 10**9, timeout=10)
        thread = threading.Thread(target=_calibrate, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not loop.busy and time.monotonic() < deadline:
            time.sleep(0.01)
        assert manager.status()["components"]["loop"]["state"] == "running"  # busy, not failed
        adapter.stop()
        thread.join(15)
        assert not thread.is_alive()
        assert isinstance(outcome[1], RuntimeError)
    finally:
        adapter.close()
        clear_shms(names.values())


def test_manager_adapter_adds_custom_component_and_connection():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))

    adapter.add_component("science_copy", template_section="psf")
    adapter.add_connection(
        "science_copy_psf",
        output_component="science_copy",
        input_components=["loop"],
        component_stream="psf_short",
    )

    assert "science_copy" in adapter.config
    assert (
        adapter.config["manager"]["component_classes"]["science_copy"]
        == "pyrtc.science_camera.ScienceCamera"
    )
    assert adapter.config["streams"]["science_copy_psf"]["output_component"] == "science_copy"
    assert adapter.config["streams"]["science_copy_psf"]["component_stream"] == "psf_short"


def test_manager_adapter_snapshot_includes_custom_stream_connections():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))
    adapter.add_component("science_copy", template_section="psf")
    adapter.add_connection(
        "science_copy_psf",
        output_component="science_copy",
        input_components=["loop"],
        component_stream="psf_short",
    )

    snapshot = adapter.build_graph_snapshot(runtime_controls_enabled=False)

    sections = {node.section_name for node in snapshot.nodes}
    edges = {
        (edge.source_section, edge.target_section, edge.source_stream) for edge in snapshot.edges
    }

    assert "science_copy" in sections
    assert ("science_copy", "loop", "science_copy_psf") in edges


def test_manager_adapter_component_start_stop_round_trip():
    class _FakeManager:
        def __init__(self):
            self._status = {"components": {"loop": {"state": "stopped"}}, "state": "stopped"}

        def start_component(self, section_name):
            self._status = {"components": {section_name: {"state": "running"}}, "state": "running"}

        def stop_component(self, section_name):
            self._status = {"components": {section_name: {"state": "stopped"}}, "state": "stopped"}

        def status(self):
            return self._status

    adapter = ManagerAdapter()
    adapter.config = read_system_config(SYNTHETIC_CONFIG_PATH, validate=False)
    adapter.manager = _FakeManager()

    start_status = adapter.start_component("loop")
    stop_status = adapter.stop_component("loop")

    assert start_status["components"]["loop"]["state"] == "running"
    assert stop_status["components"]["loop"]["state"] == "stopped"


def test_coerce_runtime_value_parses_infinite_float_lists():
    value = _coerce_runtime_value("[-inf, inf]", "list[float]")

    assert value[0] == float("-inf")
    assert value[1] == float("inf")


@pytest.mark.parametrize(
    ("value", "field_type"),
    [
        (30.0, "float | None"),
        (None, "float | None"),
        (3, "int | None"),
        (True, "bool"),
        ("gains.npy", "list[float] | str | None"),
        ([0.5, 1.0], "list[float] | str | None"),
        (0.8, "float | list[float] | str | None"),
        ([-0.1, 0.2], "float | list[float] | str | None"),
        ("limits.npy", "float | list[float] | str | None"),
        ([8, 8], "list[int] | None"),
        ([float("-inf"), [1.0, 2.0]], "list"),
        ([{"name": "woofer", "stream": "w", "modes": 2}], "list"),
        (["10,12", "30,12"], "list[str]"),
        ({"type": "kl", "ignore_piston": True, "r0": None}, "dict | None"),
        ({"signal": "signal"}, "dict[str,str]"),
    ],
)
def test_parameter_text_round_trips_for_every_field_type(value, field_type):
    parsed = _coerce_runtime_value(format_parameter_value(value), field_type)

    assert parsed == value
    assert type(parsed) is type(value)


def test_parameter_text_handles_arrays_exponents_and_typos():
    array = np.array([0.5, 1.5])
    assert _coerce_runtime_value(format_parameter_value(array), "list[float] | None") == [0.5, 1.5]
    assert _coerce_runtime_value("[1e-3, inf]", "list") == [1e-3, float("inf")]
    with pytest.raises(ValueError):
        _coerce_runtime_value("[0.1, oops]", "list[float] | str | None")


def test_writing_back_every_displayed_parameter_leaves_the_config_unchanged():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))

    for section in ("wfs", "slopes", "loop", "wfc", "psf"):
        before = copy.deepcopy(adapter.config[section])
        rows = [row for row in adapter.get_component_parameters(section) if row["name"] in before]
        adapter.set_parameters(
            section, {row["name"]: format_parameter_value(row["value"]) for row in rows}
        )
        assert adapter.config[section] == before
    adapter.validate()


def test_set_parameters_changes_nothing_when_one_value_is_invalid():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))
    before = copy.deepcopy(adapter.config["loop"])

    with pytest.raises(ValueError, match="conditioning"):
        adapter.set_parameters("loop", {"gain": "0.5", "conditioning": "high"})

    assert adapter.config["loop"] == before


def test_set_parameter_adds_and_clears_an_optional_field():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))

    adapter.set_parameter("wfc", "command_cap", "0.5")
    assert adapter.config["wfc"]["command_cap"] == 0.5
    assert adapter.manager.config["wfc"]["command_cap"] == 0.5
    adapter.set_parameter("wfc", "command_cap", "")
    assert "command_cap" not in adapter.config["wfc"]

    # null has a meaning of its own where the default is not None.
    adapter.set_parameter("loop", "watchdog_timeout", "")
    assert adapter.config["loop"]["watchdog_timeout"] is None


def test_added_component_leaves_out_optional_fields_without_a_default():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))

    adapter.add_component("slopes_copy", template_section="slopes")

    added = adapter.config["slopes_copy"]
    assert added["type"] == ""  # required, for the user to fill in
    assert not {"pupils_radius", "sub_ap_spacing", "affinity"} & set(added)


def test_mapping_field_shows_the_config_not_the_object_built_from_it():
    adapter = ManagerAdapter()
    adapter.load_config(str(SYNTHETIC_CONFIG_PATH))
    adapter.set_parameter("loop", "predictor", "{type: ar_kalman}")

    class _Loop:
        predictor = object()

    class _Runtime:
        mode = "soft-rtc"
        component_class = _Loop

    adapter.manager.state = "running"
    adapter.manager.runtimes = {"loop": _Runtime()}
    adapter.manager.get_component = lambda _section: _Loop()

    rows = {row["name"]: row["value"] for row in adapter.get_component_parameters("loop")}

    assert rows["predictor"] == {"type": "ar_kalman"}
