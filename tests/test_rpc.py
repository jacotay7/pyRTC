"""Tests for the hard-RTC RPC message protocol (pyrtc.rpc)."""

import os
import socket
import threading
import time

import numpy as np
import pytest

import pyrtc.rpc as rpc
from pyrtc.logging_utils import configure_logging
from pyrtc.manager import _find_free_port
from pyrtc.rpc import Listener, PROTOCOL_VERSION, _coerce_property_value, HardwareLauncher


class _Hardware:
    def __init__(self):
        self.gain = 0.1
        self.enabled = False
        self.label = "dm"
        self.num_modes = 10
        self.modes = [1, 2]
        self.calls = []
        self.unset = None
        self._secret = "hidden"

    def start(self):
        self.calls.append("start")

    def echo(self, value):
        self.calls.append(("echo", value))
        return value

    def measure(self):
        return np.float64(2.5)

    def matrix(self):
        return np.eye(2, dtype=np.float32)

    def opaque(self):
        return object()

    def _private_helper(self):
        self.calls.append("private")

    def boom(self):
        raise RuntimeError("hardware fault")

    def __del__(self):
        self.calls.append("shutdown")


def _listener(hardware=None) -> Listener:
    listener = Listener.__new__(Listener)
    listener.hardware = hardware if hardware is not None else _Hardware()
    listener.running = True
    listener.OKMessage = {"status": "OK", "protocol": PROTOCOL_VERSION}
    listener.BadMessage = {"status": "BAD", "protocol": PROTOCOL_VERSION}
    return listener


# request dispatch


def test_get_returns_property():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "get", "property": "gain", "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "OK"
    assert reply["property"] == 0.1


def test_set_coerces_onto_current_type():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "set", "property": "num_modes", "value": 12.0, "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "OK"
    assert listener.hardware.num_modes == 12
    assert isinstance(listener.hardware.num_modes, int)


def test_set_bool_string_false_is_false():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "set", "property": "enabled", "value": "False", "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "OK"
    assert listener.hardware.enabled is False

    reply = listener.handle_request(
        {"type": "set", "property": "enabled", "value": True, "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "OK"
    assert listener.hardware.enabled is True


def test_set_unknown_property_reports_error():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "set", "property": "missing", "value": 1, "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "BAD"
    assert "missing" in reply["error"]


def test_run_invokes_function_with_args_and_returns_value():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "run", "function": "echo", "args": [42], "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "OK"
    assert reply["property"] == 42
    assert listener.hardware.calls == [("echo", 42)]


def test_run_converts_numpy_results():
    listener = _listener()
    scalar_reply = listener.handle_request(
        {"type": "run", "function": "measure", "protocol": PROTOCOL_VERSION}
    )
    assert scalar_reply["property"] == 2.5

    matrix_reply = listener.handle_request(
        {"type": "run", "function": "matrix", "protocol": PROTOCOL_VERSION}
    )
    assert matrix_reply["property"] == [[1.0, 0.0], [0.0, 1.0]]


def test_run_drops_unserializable_results_but_succeeds():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "run", "function": "opaque", "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "OK"
    assert "property" not in reply


def test_run_failure_carries_error_message():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "run", "function": "boom", "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "BAD"
    assert "hardware fault" in reply["error"]


def test_protocol_mismatch_is_rejected():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "get", "property": "gain", "protocol": PROTOCOL_VERSION + 1}
    )
    assert reply["status"] == "BAD"
    assert "protocol" in reply["error"]


def test_unknown_type_and_missing_type_are_rejected():
    listener = _listener()
    assert (
        listener.handle_request({"type": "noop", "protocol": PROTOCOL_VERSION})["status"] == "BAD"
    )
    assert listener.handle_request({"protocol": PROTOCOL_VERSION})["status"] == "BAD"
    assert listener.handle_request("not a dict")["status"] == "BAD"


@pytest.mark.parametrize("name", ["_secret", "__class__", "__dict__", "__init__", "_"])
def test_get_rejects_private_and_dunder_names(name):
    listener = _listener()
    reply = listener.handle_request({"type": "get", "property": name, "protocol": PROTOCOL_VERSION})
    assert reply["status"] == "BAD"
    assert "private" in reply["error"]
    assert "property" not in reply


@pytest.mark.parametrize("name", ["_secret", "__class__", "__dict__"])
def test_set_rejects_private_and_dunder_names(name):
    hardware = _Hardware()
    original_class = hardware.__class__
    listener = _listener(hardware)
    reply = listener.handle_request(
        {"type": "set", "property": name, "value": "x", "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "BAD"
    assert "private" in reply["error"]
    assert hardware._secret == "hidden"
    assert hardware.__class__ is original_class


@pytest.mark.parametrize("name", ["_private_helper", "__del__", "__init__", "__class__"])
def test_run_rejects_private_and_dunder_names(name):
    hardware = _Hardware()
    listener = _listener(hardware)
    reply = listener.handle_request({"type": "run", "function": name, "protocol": PROTOCOL_VERSION})
    assert reply["status"] == "BAD"
    assert "private" in reply["error"]
    assert hardware.calls == []


@pytest.mark.parametrize(
    "request_type,key", [("get", "property"), ("set", "property"), ("run", "function")]
)
@pytest.mark.parametrize("name", [None, "", 5, ["gain"]])
def test_non_string_names_are_rejected(request_type, key, name):
    listener = _listener()
    reply = listener.handle_request(
        {"type": request_type, key: name, "value": 1, "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "BAD"
    assert "non-empty string" in reply["error"]


def test_run_rejects_non_callable_attribute():
    listener = _listener()
    reply = listener.handle_request(
        {"type": "run", "function": "gain", "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "BAD"
    assert "not callable" in reply["error"]


def test_set_refuses_to_overwrite_methods():
    hardware = _Hardware()
    listener = _listener(hardware)
    reply = listener.handle_request(
        {"type": "set", "property": "start", "value": "x", "protocol": PROTOCOL_VERSION}
    )
    assert reply["status"] == "BAD"
    assert "method" in reply["error"]
    assert callable(hardware.start)


def test_launcher_surfaces_private_name_rejection():
    hardware = _Hardware()
    listener = _listener(hardware)
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.running = True
    launcher.write = lambda message: setattr(launcher, "_pending", listener.handle_request(message))
    launcher.read = lambda: launcher._pending

    assert launcher.get_property("__dict__") == -1
    assert "private" in launcher.last_error
    assert launcher.set_property("_secret", "leak") == -1
    assert "private" in launcher.last_error
    assert launcher.run("__del__") == -1
    assert "private" in launcher.last_error
    assert hardware.calls == []

    # Public access still works and clears the error.
    assert launcher.get_property("gain") == 0.1
    assert launcher.last_error is None
    assert launcher.run("start") == 1
    assert hardware.calls == ["start"]


def test_shutdown_stops_listener():
    listener = _listener()
    reply = listener.handle_request({"type": "shutdown", "protocol": PROTOCOL_VERSION})
    assert reply["status"] == "OK"
    assert listener.running is False
    assert "shutdown" in listener.hardware.calls


# value coercion unit tests


@pytest.mark.parametrize(
    "current, incoming, expected",
    [
        (False, "true", True),
        (True, 0, False),
        (3, 4.0, 4),
        (1.5, "2.5", 2.5),
        ("a", 5, "5"),
        ([1, 2], [3, 4], [3, 4]),
        ((1, 2), [3, 4], (3, 4)),
        (None, {"x": 1}, {"x": 1}),
    ],
)
def test_coerce_property_value(current, incoming, expected):
    assert _coerce_property_value(current, incoming) == expected


def test_coerce_property_value_rejects_ambiguous_bool():
    with pytest.raises(ValueError):
        _coerce_property_value(True, "maybe")


# launcher side


class _FakeSocket:
    def __init__(self):
        self.timeouts = []
        self._timeout = 0.25

    def gettimeout(self):
        return self._timeout

    def settimeout(self, value):
        self._timeout = value
        self.timeouts.append(value)


def test_launcher_run_honors_per_call_timeout(monkeypatch):
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999, timeout=0.25)
    launcher.running = True
    launcher.process_socket = _FakeSocket()
    sent = []
    launcher.write = lambda message: sent.append(message)
    launcher.read = lambda: {"status": "OK", "protocol": PROTOCOL_VERSION}

    assert launcher.run("compute_im", timeout=60.0) == 1

    assert sent[0]["type"] == "run"
    assert sent[0]["args"] == []
    assert sent[0]["protocol"] == PROTOCOL_VERSION
    assert launcher.process_socket.timeouts[-1] == pytest.approx(60.0, abs=1.0)

    # it held for that call only
    launcher.run("start")
    assert launcher.process_socket.timeouts[-1] == pytest.approx(0.25, abs=0.2)


def test_launcher_surfaces_child_error_message():
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.running = True
    launcher.write = lambda message: None
    launcher.read = lambda: {
        "status": "BAD",
        "error": "run 'boom' failed: hardware fault",
        "protocol": PROTOCOL_VERSION,
    }

    assert launcher.run("boom") == -1
    assert "hardware fault" in launcher.last_error


def test_launcher_round_trip_through_listener_dispatch():
    hardware = _Hardware()
    listener = _listener(hardware)
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.running = True
    launcher.write = lambda message: setattr(launcher, "_pending", listener.handle_request(message))
    launcher.read = lambda: launcher._pending

    assert launcher.set_property("gain", 0.3) == 1
    assert hardware.gain == 0.3
    assert launcher.get_property("gain") == 0.3
    assert launcher.run("echo", 7) == 7


# launcher lifecycle / health


class _FakeProcess:
    def __init__(self, exit_code=None):
        self._exit_code = exit_code
        self.terminated = False
        self.killed = False
        self.pid = 4242

    def poll(self):
        return self._exit_code

    def terminate(self):
        self.terminated = True
        self._exit_code = -15

    def wait(self, timeout=None):
        return self._exit_code

    def kill(self):
        self.killed = True


def test_launcher_close_terminates_live_process_when_forced():
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.running = True
    launcher.process_socket = _FakeSocket()
    process = _FakeProcess(exit_code=None)
    launcher.process = process

    launcher.close(force=True)

    assert launcher.running is False
    assert launcher.process_socket is None
    assert launcher.process is None
    assert process.terminated is True


def test_launcher_close_without_force_leaves_process_untouched():
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.running = True
    process = _FakeProcess(exit_code=None)
    launcher.process = process

    launcher.close(force=False)

    assert process.terminated is False
    assert launcher.process is None


def test_health_check_reports_dead_child():
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.process = _FakeProcess(exit_code=3)

    health = launcher.health_check()

    assert health["state"] == "failed"
    assert "exited with code 3" in health["error"]


def test_health_check_degraded_when_rpc_fails():
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.process = _FakeProcess(exit_code=None)
    launcher.running = True
    launcher.process_socket = _FakeSocket()
    launcher.write = lambda message: (_ for _ in ()).throw(ConnectionError("gone"))

    health = launcher.health_check(timeout=0.5)

    assert health["state"] == "degraded"
    assert launcher.process_socket.timeouts == [pytest.approx(0.5, abs=0.2)]


def test_health_check_degraded_when_component_not_running():
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.process = _FakeProcess(exit_code=None)
    launcher.running = True
    launcher.write = lambda message: None
    launcher.read = lambda: {"status": "OK", "property": False, "protocol": PROTOCOL_VERSION}

    health = launcher.health_check()

    assert health["state"] == "degraded"
    assert "running=False" in health["error"]


def test_health_check_running():
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.process = _FakeProcess(exit_code=None)
    launcher.running = True
    launcher.write = lambda message: None
    launcher.read = lambda: {"status": "OK", "property": True, "protocol": PROTOCOL_VERSION}

    health = launcher.health_check()

    assert health["state"] == "running"
    assert health["error"] is None


def test_launcher_shutdown_sends_message_and_closes():
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999)
    launcher.running = True
    sent = []
    launcher.write = lambda message: sent.append(message)
    launcher.read = lambda: {"status": "OK", "protocol": PROTOCOL_VERSION}

    assert launcher.shutdown() == 1
    assert sent[0]["type"] == "shutdown"
    assert launcher.running is False


# listener over a real socket pair


def _connected_listener(hardware):
    import socket as socket_module

    listener = _listener(hardware)
    rtc_side, child_side = socket_module.socketpair()
    listener.RTCsocket = child_side
    listener._reader = rpc._JsonReader()
    return listener, rtc_side


def test_listener_listen_round_trip_over_socket():
    hardware = _Hardware()
    listener, rtc_side = _connected_listener(hardware)
    try:
        rpc._socket_send_json(
            rtc_side, {"type": "get", "property": "gain", "protocol": PROTOCOL_VERSION}
        )
        listener.listen()
        reply = rpc._JsonReader().read(rtc_side)
        assert reply["status"] == "OK"
        assert reply["property"] == 0.1
    finally:
        rtc_side.close()
        listener.RTCsocket.close()


def test_listener_stops_when_rtc_disconnects():
    hardware = _Hardware()
    listener, rtc_side = _connected_listener(hardware)
    try:
        rtc_side.close()
        listener.listen()
        assert listener.running is False
    finally:
        listener.RTCsocket.close()


class _Child(_Hardware):
    def __init__(self):
        super().__init__()
        self.running = True
        self.flat = np.zeros(3, dtype=np.float32)
        self.pixels = np.zeros(2, dtype=np.int32)
        self.stats = {"saturated": np.int64(3), "per_axis": [np.float32(0.5)]}
        self.release = threading.Event()

    def wait_for_release(self):
        self.release.wait(10.0)
        return "late"

    def save(self, count, *, label=""):
        return [count, label]


@pytest.fixture
def connected():
    """A launcher talking to a real listener over a socket pair."""
    hardware = _Child()
    listener, rtc_side = _connected_listener(hardware)
    launcher = HardwareLauncher("dummy.py", "c.yaml", 9999, timeout=5.0)
    launcher.running = True
    launcher.process = _FakeProcess(exit_code=None)
    launcher.process_socket = rtc_side

    def serve():
        while listener.running:
            listener.listen()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield launcher, hardware
    hardware.release.set()
    launcher.close()
    thread.join(5.0)
    listener.RTCsocket.close()
    assert not thread.is_alive()


def test_late_reply_does_not_answer_the_next_request(connected):
    launcher, hardware = connected
    assert launcher.run("wait_for_release", timeout=0.05) == -1
    assert "timed out" in launcher.last_error
    hardware.release.set()

    assert launcher.get_property("gain") == 0.1
    assert launcher.get_property("running") is True


def test_message_split_by_a_timeout_is_not_lost():
    left, right = socket.socketpair()
    try:
        right.settimeout(0.05)
        reader = rpc._JsonReader()
        left.sendall(b'{"status": "O')
        with pytest.raises(TimeoutError):
            reader.read(right)
        left.sendall(b'K"}\n')
        assert reader.read(right) == {"status": "OK"}
    finally:
        left.close()
        right.close()


def test_malformed_line_is_consumed_once():
    listener, rtc_side = _connected_listener(_Hardware())
    try:
        rtc_side.sendall(b'not json\n{"type": "get", "property": "gain", "id": 7}\n')
        listener.listen()
        listener.listen()
        replies = rpc._JsonReader()
        assert replies.read(rtc_side)["status"] == "BAD"
        reply = replies.read(rtc_side)
        assert (reply["id"], reply["property"]) == (7, 0.1)
    finally:
        rtc_side.close()
        listener.RTCsocket.close()


def test_numpy_properties_travel_over_rpc(connected):
    launcher, hardware = connected
    assert launcher.get_property("flat") == [0.0, 0.0, 0.0]
    assert launcher.get_property("stats") == {"saturated": 3, "per_axis": [0.5]}
    # An object JSON cannot carry fails that request only.
    assert launcher.get_property("release") == -1
    assert launcher.get_property("gain") == 0.1

    assert launcher.set_property("flat", np.array([1.0, 2.0, 3.0])) == 1
    assert isinstance(hardware.flat, np.ndarray)
    assert hardware.flat.dtype == np.float32
    assert hardware.flat.tolist() == [1.0, 2.0, 3.0]


def test_run_passes_keyword_arguments(connected):
    launcher, _hardware = connected
    assert launcher.run("save", 3, label="dark", timeout=2.0) == [3, "dark"]


def test_raise_errors_replaces_the_minus_one_result(connected):
    launcher, _hardware = connected
    launcher.raise_errors = True
    with pytest.raises(rpc.RpcError, match="hardware fault"):
        launcher.run("boom")


def test_health_check_leaves_a_long_call_alone(connected):
    """A poll during a long call neither waits for it nor changes its timeout."""
    launcher, hardware = connected
    results = []
    call = threading.Thread(
        target=lambda: results.append(launcher.run("wait_for_release", timeout=600.0))
    )
    call.start()
    while not launcher.busy:
        time.sleep(0.001)
    start = time.monotonic()
    health = launcher.health_check(timeout=0.25)
    assert time.monotonic() - start < 0.2
    assert health["state"] == "running"
    hardware.release.set()
    call.join(5.0)
    assert results == ["late"]

    launcher.timeout = 0.25
    assert launcher.get_property("gain") == 0.1
    assert launcher.process_socket.gettimeout() <= 0.25


@pytest.mark.parametrize(
    "current, incoming",
    [(1, 0.5), (np.int32(1), 0.5), (np.zeros(3), [1.0]), (np.zeros(2, dtype=int), [0.5, 1.0])],
)
def test_coerce_property_value_rejects_lossy_values(current, incoming):
    with pytest.raises(ValueError):
        _coerce_property_value(current, incoming)


def test_child_that_prints_a_lot_does_not_block(tmp_path):
    script = tmp_path / "chatty.py"
    script.write_text(
        "import sys\n"
        "from pyrtc.rpc import Listener\n"
        "class H:\n"
        "    name = 'chatty'\n"
        "    def spam(self):\n"
        "        print('x' * 300_000, flush=True)\n"
        "        return 'done'\n"
        "    def close(self):\n"
        "        pass\n"
        "listener = Listener(H(), int(sys.argv[4]))\n"
        "while listener.running:\n"
        "    listener.listen()\n",
        encoding="utf-8",
    )
    launcher = HardwareLauncher(str(script), "unused.yaml", _find_free_port(), timeout=5.0)
    launcher.launch()
    process = launcher.process
    try:
        assert launcher.run("spam") == "done"
        launcher.shutdown()
        process.wait(10.0)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(10.0)


def test_hardware_launcher_write_and_read():
    hl = HardwareLauncher("dummy.py", "c.yaml", 9999)
    calls = []

    def _write(msg):
        calls.append(msg)

    def _read():
        return {"status": "OK", "property": 42}

    hl.running = True
    hl.write = _write
    hl.read = _read
    assert hl.get_property("x") == 42
    assert calls[0]["type"] == "get"


def test_hardware_launcher_inherits_logging_env(monkeypatch, tmp_path):
    # The single-thread defaults are under test, so a caller's own thread
    # settings (kept on purpose, see the next test) must not leak in.
    for variable in rpc._SINGLE_THREAD_ENV:
        monkeypatch.delenv(variable, raising=False)
    configure_logging(
        app_name="pyrtc-test-launcher",
        component_name="parent",
        level="DEBUG",
        log_dir=tmp_path,
        color=False,
        console=False,
    )

    captured = {}

    class _DummyProcess:
        pass

    class _DummySocket:
        def settimeout(self, timeout):
            pass

        def connect(self, address):
            captured["address"] = address

    def _fake_popen(command, stdin=None, env=None):
        captured["command"] = command
        captured["env"] = env
        return _DummyProcess()

    monkeypatch.setattr(rpc, "Popen", _fake_popen)
    monkeypatch.setattr(rpc.socket, "socket", lambda *args, **kwargs: _DummySocket())
    monkeypatch.setattr(rpc.time, "sleep", lambda _seconds: None)

    launcher = HardwareLauncher("child.py", "config.yaml", 4567, timeout=1.5)
    launcher.launch()

    assert captured["command"][0] == os.sys.executable
    assert captured["address"] == ("127.0.0.1", 4567)
    assert captured["env"]["PYRTC_LOG_LEVEL"] == "DEBUG"
    # Hard-RTC children default to single-threaded numeric libraries...
    assert captured["env"]["OPENBLAS_NUM_THREADS"] == "1"
    assert os.path.basename(captured["env"]["PYRTC_LOG_DIR"]) == os.path.basename(str(tmp_path))


def test_hardware_launcher_keeps_user_thread_settings(monkeypatch):
    captured = {}

    class _DummySocket:
        def settimeout(self, timeout):
            pass

        def connect(self, address):
            pass

    def _fake_popen(command, stdin=None, env=None):
        captured["env"] = env
        return object()

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setattr(rpc, "Popen", _fake_popen)
    monkeypatch.setattr(rpc.socket, "socket", lambda *args, **kwargs: _DummySocket())
    monkeypatch.setattr(rpc.time, "sleep", lambda _seconds: None)

    HardwareLauncher("child.py", "config.yaml", 4568, timeout=1.0).launch()

    # ...but an explicit user choice wins.
    assert captured["env"]["OMP_NUM_THREADS"] == "4"
