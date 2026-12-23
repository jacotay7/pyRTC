import importlib
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from testsupport import bare_component, private_stream
from pyrtc.modulator import Modulator
from pyrtc.optimizer import Optimizer
from pyrtc.component import Component, ComponentClosedError
from pyrtc.manager import work
from pyrtc.streams import open_stream

opt_mod = importlib.import_module("pyrtc.optimizer")


class DummyComponent(Component):
    pass


class DummyModulator(Modulator):
    def __init__(self, conf):
        self.position = None
        self.restarted = False
        super().__init__(conf)

    def set_position(self, position):
        self.position = tuple(position)
        return 1

    def restart(self):
        self.restarted = True
        return 1


def test_pyrtc_component_start_stop():
    c = DummyComponent({"functions": []})
    assert c.running is False
    c.start()
    assert c.running is True
    c.stop()
    assert c.running is False


def _stream_component(input_stream, output_stream):
    comp = DummyComponent({"functions": []})
    comp.register_input_stream("x", input_stream)
    comp.register_output_stream("y", output_stream)
    return comp


def test_read_stream_blocking_reads_consume_and_peeks_do_not():
    source = private_stream("src", (2,), np.float32)
    comp = _stream_component(source, private_stream("dst", (2,), np.float32))

    source.write(np.array([1, 1], dtype=np.float32))
    assert comp.read_stream("x")[0] == 1
    with pytest.raises(TimeoutError):
        comp.read_stream("x", timeout=0.05)

    source.write(np.array([2, 2], dtype=np.float32))
    # A peek sees the new write but must not consume it...
    assert comp.read_stream("x", block=False)[0] == 2
    # ...so the next blocking read still returns it without waiting.
    assert comp.read_stream("x", timeout=0.05)[0] == 2


def test_write_stream_propagates_input_frame_id():
    source = private_stream("src", (2,), np.float32)
    output = private_stream("dst", (2,), np.float32)
    comp = _stream_component(source, output)

    source.write(np.zeros(2, dtype=np.float32), frame_id=41)
    comp.read_stream("x")
    comp.write_stream("y", np.ones(2, dtype=np.float32))

    assert comp.frame_id == 41
    assert output.read_publication().frame_id == 41


class ReadingComponent(Component):
    def __init__(self, conf):
        self.frames = []
        super().__init__(conf)

    def consume(self):
        self.frames.append(self.read_stream("x"))


def test_close_ends_a_worker_blocked_in_read_stream():
    source = private_stream("src", (2,), np.float32)
    source.write(np.zeros(2, dtype=np.float32))
    comp = ReadingComponent({"functions": []})
    comp.register_input_stream("x", source)
    comp.start()
    # Start the worker by hand so the stream is registered before it runs.
    worker = threading.Thread(target=work, args=(comp, "consume", None), daemon=True)
    comp.work_threads.append(worker)
    worker.start()
    deadline = time.monotonic() + 5.0
    while not comp.frames and time.monotonic() < deadline:
        time.sleep(0.01)
    assert comp.frames  # first read returns at once; the next one blocks

    started = time.monotonic()
    comp.close()

    assert time.monotonic() - started < 1.0
    assert not worker.is_alive()
    assert comp.alive is False and comp.running is False
    with pytest.raises(RuntimeError, match="closed shared memory"):
        source.read()
    comp.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        comp.start()


def test_blocking_read_raises_when_component_closes():
    source = private_stream("src", (2,), np.float32)
    source.write(np.zeros(2, dtype=np.float32))
    comp = bare_component(DummyComponent, inputs={"x": source})
    comp.read_stream("x")
    errors = []

    def _reader():
        try:
            comp.read_stream("x")
        except Exception as exc:
            errors.append(exc)

    reader = threading.Thread(target=_reader)
    reader.start()
    time.sleep(0.05)
    comp.alive = False
    reader.join(timeout=2.0)

    assert not reader.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], ComponentClosedError)


def test_stream_helpers_need_registered_streams():
    comp = bare_component(DummyComponent)
    # A ``<name>_shm`` attribute is not a registration (#35).
    comp.x_shm = private_stream("x", (2,), np.float32)

    with pytest.raises(KeyError, match="register"):
        comp.read_stream("x")
    with pytest.raises(KeyError, match="register"):
        comp.write_stream("x", np.zeros(2, dtype=np.float32))


def test_registering_a_new_handle_closes_the_replaced_one():
    first = private_stream("first", (2,), np.float32)
    second = private_stream("second", (2,), np.float32)
    shared = private_stream("shared", (2,), np.float32)
    comp = bare_component(DummyComponent, inputs={"x": first, "y": shared})
    comp.register_output_stream("y", shared)

    comp.register_input_stream("x", second)
    comp.register_output_stream("y", second)

    with pytest.raises(RuntimeError, match="closed shared memory"):
        first.read()
    # Still registered as an input, so it stays open.
    shared.read()
    comp.close()
    for handle in (second, shared):
        with pytest.raises(RuntimeError, match="closed shared memory"):
            handle.read()


def test_modulator_name_default_and_custom():
    with pytest.raises(TypeError):
        Modulator({})

    m1 = DummyModulator({"functions": []})
    assert m1.name == "modulator"
    assert m1.go_to((1, 2)) == 1
    assert m1.position == (1, 2)

    m2 = DummyModulator({"name": "m", "functions": []})
    assert m2.name == "m"


def test_optimizer_apply_next_and_reset_study(monkeypatch):
    class FakeStudy:
        def __init__(self):
            self.asked = False

        def ask(self):
            self.asked = True
            return {"trial": 1}

        def optimize(self, objective, n_trials):
            for _ in range(n_trials):
                objective()

    def fake_create_study(direction, sampler):
        return FakeStudy()

    monkeypatch.setattr(pytest.importorskip("optuna"), "create_study", fake_create_study)

    class TOptimizer(Optimizer):
        def __init__(self, conf):
            self.applied = None
            self.objective_calls = 0
            super().__init__(conf)

        def objective(self):
            self.objective_calls += 1
            return 1.0

        def apply_trial(self, trial):
            self.applied = trial

    opt = TOptimizer({"num_steps": 2, "functions": []})
    assert opt.objective() == 1.0
    opt.optimize()
    assert opt.objective_calls >= 2
    opt.apply_next()
    assert opt.applied == {"trial": 1}
    assert opt.apply_optimum() is None
    assert opt.apply_trial({}) is None
    old = opt.study
    opt.reset_study()
    assert opt.study is not old


def test_pyrtc_component_init_and_lifecycle_error_paths(monkeypatch):
    component_module = importlib.import_module("pyrtc.component")

    def bad_validate(conf, class_names):
        raise RuntimeError("invalid")

    with monkeypatch.context() as mp:
        mp.setattr(component_module, "validate_component_config", bad_validate)
        with pytest.raises(RuntimeError, match="invalid"):
            DummyComponent({"functions": []})

    c = DummyComponent({"functions": []})

    class BadLogger:
        def info(self, message):
            raise RuntimeError("log failed")

        def exception(self, message):
            return None

    c.logger = BadLogger()
    with pytest.raises(RuntimeError, match="log failed"):
        c.start()
    with pytest.raises(RuntimeError, match="log failed"):
        c.stop()

    def bad_stop():
        raise RuntimeError("stop failed")

    c.stop = bad_stop
    c.__del__()
    assert c.alive is False


def test_pyrtc_component_creates_worker_threads(monkeypatch):
    component_module = importlib.import_module("pyrtc.component")
    created = []

    class FakeThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon
            self.started = False
            created.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(component_module.threading, "Thread", FakeThread)
    monkeypatch.setattr(component_module.os, "cpu_count", lambda: 8)

    component = DummyComponent({"affinity": 3, "functions": ["first", "second"]})
    # Construction starts no threads; the first start() does (#155).
    assert created == []
    assert component.work_threads == []

    component.start()

    assert len(component.work_threads) == 2
    assert [thread.args[1] for thread in created] == ["first", "second"]
    assert [thread.args[2] for thread in created] == [3, 4]
    assert all(thread.daemon for thread in created)
    assert all(thread.started for thread in created)

    # Resuming after a pause reuses the threads.
    component.stop()
    component.start()
    assert len(created) == 2


def _work_threads():
    return {thread for thread in threading.enumerate() if thread.name.endswith("(work)")}


class FailingComponent(Component):
    built = []

    def __init__(self, conf):
        super().__init__(conf)
        FailingComponent.built.append(self)
        raise ValueError("bad calibration file")

    def tick(self):
        time.sleep(1e-3)


def test_a_failed_constructor_leaves_no_worker_threads():
    before = _work_threads()

    with pytest.raises(ValueError, match="bad calibration file"):
        FailingComponent({"functions": ["tick", "tick"]})

    assert FailingComponent.built[-1].work_threads == []
    assert _work_threads() == before


def test_slopes_process_with_a_missing_wfs_stream_leaves_no_worker_threads():
    from pyrtc.slopes_process import SlopesProcess

    before = _work_threads()
    conf = {
        "type": "SHWFS",
        "signal_type": "slopes",
        "sub_ap_spacing": 4,
        "functions": ["compute_signal"],
        "input_streams": {"wfs": f"no_such_stream_{time.time_ns()}"},
    }

    with pytest.raises(FileNotFoundError):
        SlopesProcess(conf)

    assert _work_threads() == before


def test_worker_threads_start_once_and_end_on_close():
    comp = DummyComponent({"functions": ["start_marker"]})
    comp.start_marker = lambda: time.sleep(1e-3)
    before = _work_threads()

    comp.start()
    comp.start()
    threads = list(comp.work_threads)
    assert len(threads) == 1 and threads[0].is_alive()
    assert _work_threads() - before == set(threads)

    comp.close()
    assert not threads[0].is_alive()
    with pytest.raises(RuntimeError, match="closed"):
        comp.start()
    assert comp.work_threads == threads


class RelayComponent(Component):
    def __init__(self, source, target, functions=("relay",), delay=0.0):
        super().__init__({"functions": list(functions)})
        self.delay = delay
        self.register_input_stream("x", source)
        self.register_output_stream("y", target)

    def relay(self):
        frame = self.read_stream("x")
        time.sleep(self.delay)
        self.write_stream("y", frame)

    def stop_from_inside(self):
        self.read_stream("x")
        self.stop()


def _relay(**kwargs):
    source = private_stream("src", (2,), np.float32)
    target = private_stream("dst", (2,), np.float32)
    source.write(np.zeros(2, dtype=np.float32))
    return source, target, RelayComponent(source, target, **kwargs)


@pytest.mark.parametrize("coarse_clock", [False, True])
def test_stop_lets_no_later_frame_through(coarse_clock, monkeypatch):
    if coarse_clock:
        # On Windows a frame can carry the same time as stop().
        now = time.time()
        monkeypatch.setattr(time, "time", lambda: now)
        monkeypatch.setattr(time, "time_ns", lambda: int(now * 1e9))
    source, target, comp = _relay()
    comp.start()
    target.wait_for_count(after=0, timeout=5.0)  # the worker now waits for input

    written = target.count
    stopping = threading.Thread(target=comp.stop)
    stopping.start()
    while comp.running:
        time.sleep(1e-4)
    # The worker is still in its blocking read when this frame arrives.
    source.write(np.ones(2, dtype=np.float32))
    stopping.join()
    source.write(np.ones(2, dtype=np.float32))
    time.sleep(0.2)
    assert target.count == written

    comp.start()  # resumes with the newest frame
    assert target.read_after(written, timeout=5.0).tolist() == [1.0, 1.0]
    comp.close()


def test_stop_finishes_a_frame_published_before_it():
    source, target, comp = _relay(delay=0.05)
    comp.start()
    target.wait_for_count(after=0, timeout=5.0)
    time.sleep(0.05)  # back in the blocking read

    source.write(np.ones(2, dtype=np.float32))
    comp.stop()
    assert target.count == 2
    assert target.read().tolist() == [1.0, 1.0]
    comp.close()


def test_reads_outside_the_workers_go_on_after_stop():
    """Calibration reads from the caller's thread while the workers pause."""
    source, target, comp = _relay()
    comp.start()
    target.wait_for_count(after=0, timeout=5.0)
    comp.stop()
    source.write(np.ones(2, dtype=np.float32))
    assert comp.read_stream("x", timeout=1.0).tolist() == [1.0, 1.0]
    comp.close()


def test_worker_can_stop_its_own_component():
    _source, _target, comp = _relay(functions=["stop_from_inside"])
    started = time.monotonic()
    comp.start()
    while comp.running and time.monotonic() - started < 5.0:
        time.sleep(0.005)
    comp.close()
    assert time.monotonic() - started < 1.0


def test_closing_an_unstarted_component_starts_no_threads():
    comp = DummyComponent({"functions": ["anything"]})
    comp.close()
    assert comp.work_threads == []


def test_pyrtc_component_main_invokes_launch_component(monkeypatch):
    manager_module = importlib.import_module("pyrtc.manager")
    component_module = importlib.import_module("pyrtc.component")
    called = {}

    def fake_launch_component(component_class, component_name, start=False):
        called["component_class"] = component_class
        called["component_name"] = component_name
        called["start"] = start

    monkeypatch.setattr(manager_module, "launch_component", fake_launch_component)
    source = Path(component_module.__file__).read_text(encoding="utf-8")
    exec(
        compile(source, component_module.__file__, "exec"),
        {"__name__": "__main__", "__file__": component_module.__file__},
    )

    assert called["component_class"].__name__ == "Component"
    assert called["component_name"] == "component"
    assert called["start"] is True


def test_modulator_start_stop_restart_and_error_paths(monkeypatch):
    modulator_module = importlib.import_module("pyrtc.modulator")

    modulator = DummyModulator({"functions": []})
    modulator.start()
    assert modulator.running is True
    modulator.stop()
    assert modulator.running is False
    assert modulator.restart() == 1
    assert modulator.restarted is True

    def bad_component_init(self, conf):
        raise RuntimeError("mod init failed")

    monkeypatch.setattr(modulator_module.Component, "__init__", bad_component_init)
    with pytest.raises(RuntimeError, match="mod init failed"):
        DummyModulator({"functions": []})


def test_modulator_start_stop_error_paths(monkeypatch):
    modulator_module = importlib.import_module("pyrtc.modulator")
    modulator = DummyModulator({"functions": []})

    class QuietLogger:
        def info(self, *args, **kwargs):
            return None

        def exception(self, *args, **kwargs):
            return None

    modulator.logger = QuietLogger()

    def bad_start(self):
        raise RuntimeError("start failed")

    def bad_stop(self):
        raise RuntimeError("stop failed")

    monkeypatch.setattr(modulator_module.Component, "start", bad_start)
    with pytest.raises(RuntimeError, match="start failed"):
        modulator.start()

    monkeypatch.setattr(modulator_module.Component, "stop", bad_stop)
    with pytest.raises(RuntimeError, match="stop failed"):
        modulator.stop()


def test_optimizer_base_methods_and_error_paths(monkeypatch):
    class FakeStudy:
        def __init__(self):
            self.best_params = {}

        def ask(self):
            return {"trial": 1}

        def optimize(self, objective, n_trials):
            for _ in range(n_trials):
                objective()

    monkeypatch.setattr(
        pytest.importorskip("optuna"), "create_study", lambda direction, sampler: FakeStudy()
    )

    optimizer = Optimizer({"num_steps": 1, "functions": []})
    assert optimizer.objective() is None
    assert optimizer.apply_optimum() is None
    assert optimizer.apply_trial({"trial": 2}) is None

    def bad_optimize(objective, n_trials):
        raise RuntimeError("optimize failed")

    optimizer.study.optimize = bad_optimize
    with pytest.raises(RuntimeError, match="optimize failed"):
        optimizer.optimize()

    def bad_ask():
        raise RuntimeError("ask failed")

    optimizer.study.ask = bad_ask
    with pytest.raises(RuntimeError, match="ask failed"):
        optimizer.apply_next()

    monkeypatch.setattr(
        pytest.importorskip("optuna"),
        "create_study",
        lambda direction, sampler: (_ for _ in ()).throw(RuntimeError("reset failed")),
    )
    with pytest.raises(RuntimeError, match="reset failed"):
        optimizer.reset_study()


def test_optimizer_init_failure_logs_and_raises(monkeypatch):
    monkeypatch.setattr(
        pytest.importorskip("optuna"),
        "create_study",
        lambda direction, sampler: (_ for _ in ()).throw(RuntimeError("study failed")),
    )

    with pytest.raises(RuntimeError, match="study failed"):
        Optimizer({"functions": []})


def test_counters_report_frames_skips_and_failures():
    stream = private_stream("signal", (2,), np.float32)
    comp = bare_component(Component)
    comp.register_input_stream("signal", open_stream(stream.name, readonly=True))
    frame = np.zeros(2, dtype=np.float32)

    def write(times):
        for _ in range(times):
            stream.write(frame)

    comp.start()
    write(3)
    comp.read_stream("signal")  # first read: nothing was skipped yet
    write(4)
    comp.read_stream("signal")
    counts = comp.counters()["inputs"]["signal"]
    assert (counts["frames"], counts["skipped"]) == (2, 3)
    assert 0.0 <= counts["last_frame_age"] < 5.0

    comp.read_stream("signal", block=False)  # a peek consumes nothing
    comp.stop()
    write(10)
    comp.start()
    comp.read_stream("signal")
    counts = comp.counters()["inputs"]["signal"]
    assert (counts["frames"], counts["skipped"]) == (3, 3)
    comp.close()


_CLOSE_WHILE_WRITING = """
import sys, threading
import numpy as np
from testsupport import bare_component
from pyrtc.component import Component
from pyrtc.streams import open_stream

frame = np.ones((1024, 1024), dtype=np.float32)
for _ in range(40):
    component = bare_component(Component)
    component.register_output_stream("wfs", open_stream(sys.argv[1]))
    writing = threading.Event()
    errors = []

    def write():
        try:
            while True:
                component.write_stream("wfs", frame)
                writing.set()
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=write)
    thread.start()
    writing.wait()
    component.close()
    thread.join()
    assert len(errors) == 1
"""


def test_close_while_another_thread_writes_does_not_crash():
    """In a subprocess, because the failure is a segmentation fault (#247)."""
    stream = private_stream("wfs", (1024, 1024), np.float32)
    result = subprocess.run(
        [sys.executable, "-c", _CLOSE_WHILE_WRITING, stream.name],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
