"""Offscreen smoke tests for the Qt6 manager GUI and stream viewer.

These build the real windows on Qt's ``offscreen`` platform and render frames
from a private pyshmem stream. They skip when qtpy or a Qt6 binding (PySide6
or PyQt6) is not installed, as in the default CI test install.
"""

import copy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import pyshmem
import pytest

from pyrtc import clear_shms
from pyrtc.qt_compat import require_qt6, unavailable_qt_class
from testsupport import private_stream, private_synthetic_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CONFIG_PATH = REPO_ROOT / "examples" / "synthetic_shwfs" / "config.yaml"

try:
    QT_BINDING = require_qt6()
except ImportError as exc:  # pragma: no cover - depends on the environment
    QT_BINDING = None
    _QT_SKIP_REASON = f"Qt6 GUI dependencies unavailable: {exc}"
else:
    _QT_SKIP_REASON = ""

requires_qt6 = pytest.mark.skipif(QT_BINDING is None, reason=_QT_SKIP_REASON)


@pytest.fixture(scope="module")
def qapp():
    # Must be set before the QApplication exists; without a display the default
    # platform plugin aborts the process instead of raising.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def _process_events(app, rounds=5):
    for _ in range(rounds):
        app.processEvents()


def test_unavailable_qt_class_imports_but_refuses_to_instantiate():
    cause = ImportError("no binding")
    stand_in = unavailable_qt_class("install the gui extra", cause)

    class Window(stand_in):
        pass

    flags = stand_in.AlignmentFlag.AlignLeft | stand_in.AlignmentFlag.AlignTop
    assert flags is stand_in.AlignmentFlag
    with pytest.raises(ImportError, match="install the gui extra") as excinfo:
        Window()
    assert excinfo.value.__cause__ is cause


@pytest.mark.skipif(
    importlib.util.find_spec("qtpy") is None or importlib.util.find_spec("PyQt5") is None,
    reason="needs qtpy and PyQt5 installed",
)
def test_require_qt6_rejects_qt5_binding():
    env = dict(os.environ, QT_API="pyqt5")
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pyrtc.qt_compat import require_qt6\n"
            "try:\n    require_qt6()\nexcept ImportError as exc:\n    print('rejected', exc)\n",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("rejected"), completed.stdout
    if "qtpy selected" not in completed.stdout:
        pytest.skip(f"qtpy could not load PyQt5: {completed.stdout.strip()}")
    assert "PyQt5" in completed.stdout


@requires_qt6
def test_require_qt6_prefers_a_qt6_binding():
    import qtpy

    assert qtpy.QT6
    assert QT_BINDING in {"PySide6", "PyQt6"}


@requires_qt6
def test_viewer_renders_private_stream_offscreen(qapp):
    from pyrtc.scripts import viewer_core
    from qtpy.QtGui import QAction

    stream = private_stream("qtview", (8, 12), np.float32)
    first = np.arange(8 * 12, dtype=np.float32).reshape(8, 12)
    stream.write(first)

    window = viewer_core.MosaicViewerWindow(
        [stream.name], fps=30, geometry="square", pixel_scale=12.0
    )
    try:
        window.show()
        _process_events(qapp)
        assert window.isVisible()
        assert sorted(window.panels) == [0]
        assert window.placeholders == {}
        panel = window.panels[0]
        assert isinstance(panel.colorbar_action, QAction)
        np.testing.assert_array_equal(np.asarray(panel.image.get_array()), first)

        second = np.flipud(first) * 2.0
        stream.write(second)
        window.refresh_panels()
        panel.canvas.draw()
        np.testing.assert_array_equal(np.asarray(panel.image.get_array()), second)

        pixels = np.asarray(panel.canvas.buffer_rgba())
        assert pixels.shape[0] > 0 and pixels.shape[1] > 0
        assert np.unique(pixels.reshape(-1, 4), axis=0).shape[0] > 10

        # Panel menus, colorbars, and layout growth go through the Qt6 enums.
        panel.colorbar_action.setChecked(True)
        assert panel.colorbar is not None
        window.toggle_theme()
        window.add_column()
        assert window.cols == 2 and sorted(window.placeholders) == [1]
        _process_events(qapp)
        assert not window.grab().isNull()
    finally:
        window.close()
        _process_events(qapp)
    assert window.panels == {}


@requires_qt6
def test_viewer_starts_without_a_stream_and_connects_when_it_appears(qapp):
    from pyrtc.scripts import viewer_core

    present = private_stream("qtpresent", (4, 4), np.float32)
    present.write(np.ones((4, 4), dtype=np.float32))
    late = private_stream("qtlate", (4, 4), np.float32)
    late_name = late.name
    late.close()
    pyshmem.unlink(late_name)

    window = viewer_core.MosaicViewerWindow(
        [present.name, late_name], fps=30, geometry="row", pixel_scale=12.0
    )
    try:
        assert sorted(window.panels) == [0]
        assert sorted(window.placeholders) == [1]
        window.reconnect_missing_streams()
        assert sorted(window.placeholders) == [1]

        late = pyshmem.create(late_name, shape=(4, 4), dtype=np.float32)
        late.write(np.full((4, 4), 3.0, dtype=np.float32))
        window.reconnect_missing_streams()
        assert sorted(window.panels) == [0, 1]
        assert window.placeholders == {}
        np.testing.assert_array_equal(np.asarray(window.panels[1].image.get_array()), 3.0)
    finally:
        window.close()
        _process_events(qapp)
        late.close()
        pyshmem.unlink(late_name)


@requires_qt6
def test_viewer_plots_vectors_and_scalar_histories(qapp):
    from pyrtc.scripts import viewer_core

    vector = private_stream("qtvector", (5,), np.float32)
    scalar = private_stream("qtscalar", (1,), np.float32)
    vector.write(np.arange(5, dtype=np.float32))
    scalar.write(np.array([0.25], dtype=np.float32))
    window = viewer_core.MosaicViewerWindow([vector.name, scalar.name], 30, "row", 12.0)
    try:
        vector_panel, scalar_panel = window.panels[0], window.panels[1]
        assert (vector_panel.display, scalar_panel.display) == ("line", "history")
        np.testing.assert_array_equal(vector_panel.line.get_ydata(), np.arange(5))

        scalar.write(np.array([0.75], dtype=np.float32))
        scalar_panel.refresh()
        scalar_panel.refresh(force_draw=True)  # an unchanged frame adds no point
        np.testing.assert_array_equal(scalar_panel.line.get_ydata(), [0.25, 0.75])
        assert scalar_panel.line.get_xdata()[-1] == 0
        assert "0.25" in scalar_panel.min_label.text()

        # The history of a vector is its RMS, and a bad frame leaves a gap.
        vector_panel.set_display("history")
        vector.write(np.full(5, -2.0, dtype=np.float32))
        vector_panel.refresh()
        vector.write(np.full(5, np.nan, dtype=np.float32))
        vector_panel.refresh()
        history = vector_panel.line.get_ydata()
        assert history[1] == 2.0 and np.isnan(history[2])

        # Old points leave the plot, and a producer with an earlier clock restarts it.
        frame = np.ones((1, 5))
        now = vector_panel._history[-1][0]
        assert len(vector_panel._update_line(frame, now + 2 * vector_panel.HISTORY_SECONDS)) == 1
        assert len(vector_panel._update_line(frame, now)) == 1

        for display in ("image", "line", "history", "image"):
            vector_panel.set_display(display)
            for log_scale in (True, False):
                vector_panel._toggle_log(log_scale)
                window.toggle_theme()
                window.toggle_all_colorbars()
                vector_panel.canvas.draw()
        assert vector_panel.image is not None
    finally:
        window.close()
        _process_events(qapp)


@requires_qt6
@pytest.mark.parametrize("log_scale", [False, True])
@pytest.mark.parametrize("limits", [(None, None), (-1.0, 1.0), (None, -5.0), (5.0, None)])
def test_viewer_color_limits_stay_valid(qapp, log_scale, limits):
    from pyrtc.scripts import viewer_core

    signed = np.linspace(-1.0, 1.0, 16, dtype=np.float32).reshape(4, 4)
    one_nan = signed.copy()
    one_nan[0, 0] = np.nan
    stream = private_stream("qtlimits", (4, 4), np.float32)
    stream.write(signed)
    window = viewer_core.MosaicViewerWindow(
        [stream.name], 30, "square", 12.0, static_vmin=limits[0], static_vmax=limits[1]
    )
    try:
        panel = window.panels[0]
        panel._toggle_colorbar(True)
        panel._toggle_log(log_scale)
        for frame in (signed, one_nan, np.full((4, 4), np.nan), np.zeros((4, 4)), signed * 1e-7):
            stream.write(frame.astype(np.float32))
            panel.refresh()
            panel.canvas.draw()
            vmin, vmax = panel.image.get_clim()
            assert np.isfinite([vmin, vmax]).all() and vmin < vmax
            assert vmin > 0 or not log_scale
            assert ("NaN/Inf" in panel.title_label.text()) == (not np.isfinite(frame).all())
        stream.write(one_nan)
        panel.refresh()
        assert "nan" not in panel.min_label.text()
    finally:
        window.close()
        _process_events(qapp)


@requires_qt6
def test_manager_gui_builds_graph_offscreen(qapp, tmp_path, monkeypatch):
    from pyrtc.gui import main_window
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest

    monkeypatch.chdir(tmp_path)
    window = main_window.ManagerMainWindow(
        config_path=str(SYNTHETIC_CONFIG_PATH), theme_name="light", refresh_ms=60_000
    )
    try:
        window.show()
        _process_events(qapp)
        canvas = window.graph_canvas
        assert {"wfs", "slopes", "loop", "wfc"}.issubset(canvas._items_by_section)

        # Moving and selecting a node drive itemChange (GraphicsItemChange enums).
        loop_item = canvas._items_by_section["loop"]
        loop_item.setPos(loop_item.pos().x() + 40.0, loop_item.pos().y() + 10.0)
        position = window.adapter.build_graph_snapshot().metadata["positions"]["loop"]
        assert position == {"x": loop_item.pos().x(), "y": loop_item.pos().y()}
        loop_item.setSelected(True)
        _process_events(qapp)
        assert window.selected_section == "loop"

        # A click on empty canvas clears the selection (QMouseEvent.position()).
        canvas.centerOn(-10_000.0, -10_000.0)
        canvas.setSceneRect(-20_000.0, -20_000.0, 40_000.0, 40_000.0)
        canvas.centerOn(-10_000.0, -10_000.0)
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(5, 5))
        _process_events(qapp)
        assert window.selected_section is None

        canvas.zoom_in()
        canvas.reset_zoom()
        window._set_theme("dark")
        _process_events(qapp)
        assert not window.grab().isNull()

        dialog = main_window.ComponentSettingsDialog(
            section_name="loop2",
            descriptor=next(iter(main_window.list_component_descriptors())),
            class_name="pyrtc.loop.Loop",
            parent=window,
        )
        assert dialog.values()["section_name"] == "loop2"
        dialog.deleteLater()
    finally:
        window.close()
        _process_events(qapp)


@requires_qt6
def test_load_dialog_uses_the_mode_in_the_file(qapp, tmp_path, monkeypatch):
    from pyrtc.gui import main_window

    path = tmp_path / "config.yaml"
    text = SYNTHETIC_CONFIG_PATH.read_text(encoding="utf-8")
    path.write_text(text.replace("mode: soft-rtc", "mode: hard-rtc"), encoding="utf-8")
    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", staticmethod(lambda *_args: (str(path), ""))
    )
    window = main_window.ManagerMainWindow(refresh_ms=60_000)
    try:
        window.open_config_dialog()
        assert window.adapter.selected_mode() == "hard-rtc"
        assert window.mode_selector.currentData() == "hard-rtc"
    finally:
        window.close()
        _process_events(qapp)


@requires_qt6
def test_launch_manager_gui_runs_event_loop(qapp, tmp_path, monkeypatch):
    from pyrtc.gui import main_window
    from qtpy.QtCore import QTimer

    monkeypatch.chdir(tmp_path)

    def _quit():
        for widget in qapp.topLevelWidgets():
            widget.close()
        qapp.quit()

    QTimer.singleShot(50, _quit)
    assert main_window.launch_manager_gui(refresh_ms=60_000) == 0


@requires_qt6
def test_launch_mosaic_viewer_runs_event_loop(qapp):
    from pyrtc.scripts import viewer_core
    from qtpy.QtCore import QTimer

    stream = private_stream("qtlaunch", (4, 4), np.float32)
    stream.write(np.ones((4, 4), dtype=np.float32))

    def _quit():
        for widget in qapp.topLevelWidgets():
            widget.close()
        qapp.quit()

    QTimer.singleShot(50, _quit)
    result = viewer_core.launch_mosaic_viewer(
        ["pyrtc-view"], [stream.name], 30, "square", 12.0, None, None, "dark"
    )
    assert result == 0


@requires_qt6
def test_graph_node_shows_safety_alerts(qapp):
    from pyrtc.gui.main_window import GraphNodeItem
    from pyrtc.gui.models import GraphNodeModel
    from pyrtc.gui.theme import get_theme

    theme = get_theme("dark")
    alerts = ("signal stale for 2.0 s (producer exited); action=open", "second alert")
    node = GraphNodeModel("loop", "Loop", "loop", 0.0, 0.0, state="running", alerts=alerts)
    item = GraphNodeItem(node, theme, lambda *_: None, lambda *_: None)

    text = item.state_item.text()
    assert text.startswith("RUNNING  ⚠ signal stale")
    assert text.endswith("(+1)") and len(text) < 60
    assert item.toolTip() == "\n".join(alerts)
    assert item.state_item.brush().color().name() == theme.degraded.lower()

    calm = GraphNodeItem(
        GraphNodeModel("wfs", "WFS", "wfs", 0.0, 0.0, state="running"),
        theme,
        lambda *_: None,
        lambda *_: None,
    )
    assert calm.state_item.text() == "RUNNING"
    assert calm.toolTip() == ""


@requires_qt6
def test_manager_gui_apply_sends_only_edited_fields(qapp, tmp_path, monkeypatch):
    from pyrtc.gui import main_window

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        main_window.ManagerMainWindow, "_show_error", lambda _self, title, exc: pytest.fail(title)
    )
    window = main_window.ManagerMainWindow(
        config_path=str(SYNTHETIC_CONFIG_PATH), refresh_ms=60_000
    )
    try:
        before = copy.deepcopy(window.adapter.config)
        for section in ("wfs", "slopes", "loop", "wfc", "psf"):
            window._select_section_from_canvas(section)
            window._apply_selected_component()
        assert window.adapter.config == before
        window.adapter.validate()

        window._select_section_from_canvas("loop")
        window._field_inputs["conditioning"].setText("25")
        window._apply_selected_component()
        assert window.adapter.config["loop"]["conditioning"] == 25.0
    finally:
        window.close()
        _process_events(qapp)


def _wait_until(app, condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        app.processEvents()
        time.sleep(0.005)


@requires_qt6
def test_manager_gui_stops_the_system_while_a_calibration_runs(qapp, tmp_path, monkeypatch):
    from pyrtc.gui import main_window

    errors = []
    main_thread = threading.get_ident()

    def _show_error(_self, title, exc):
        assert threading.get_ident() == main_thread
        errors.append((title, exc))

    monkeypatch.setattr(main_window.ManagerMainWindow, "_show_error", _show_error)
    config_path, names = private_synthetic_config(tmp_path, include_psf=False)
    window = main_window.ManagerMainWindow(config_path=str(config_path), refresh_ms=50)
    try:
        window.build_system()
        assert not window.build_action.isEnabled()  # the call returned; the build goes on
        _wait_until(qapp, window.start_action.isEnabled)
        window.start_system()
        _wait_until(qapp, window.stop_action.isEnabled)

        loop = window.adapter.manager.get_component("loop")
        loop.num_iters_im = 10**9  # a calibration that would never end by itself
        loop.im_round_trip_check = False  # go straight to DOCRIME
        loop.im_timeout = 2.0
        window._select_section_from_canvas("loop")
        window._run_component_function("loop", "compute_im")
        assert "Running loop.compute_im()" in window.summary_label.text()
        assert not window.start_action.isEnabled()
        assert not any(button.isEnabled() for button, _ in window._function_buttons)
        time.sleep(0.5)
        _process_events(qapp)
        assert window._FUNCTION in window._tasks and not errors

        assert window.stop_action.isEnabled()
        window.stop_system()
        _wait_until(qapp, lambda: window._SYSTEM not in window._tasks)
        assert window.adapter.manager.state == "built"

        # Without new frames the calibration gives up, and the system can restart.
        _wait_until(qapp, lambda: errors)
        assert errors[0][0] == "Function 'compute_im' failed"
        assert isinstance(errors[0][1], TimeoutError)
        _wait_until(qapp, window.start_action.isEnabled)
    finally:
        window.close()
        _process_events(qapp)
        clear_shms(names.values())
    assert len(errors) == 1


@requires_qt6
def test_manager_gui_plots_on_the_main_thread(qapp, tmp_path, monkeypatch):
    from pyrtc.gui import main_window

    config_path, names = private_synthetic_config(tmp_path, include_psf=False)
    window = main_window.ManagerMainWindow(config_path=str(config_path), refresh_ms=60_000)
    threads = {}
    monkeypatch.setattr(
        window.adapter,
        "run_component_function",
        lambda _section, name: threads.setdefault(name, threading.get_ident()),
    )
    try:
        for name in ("plot_im", "flatten"):
            window._run_component_function("loop", name)
            _wait_until(qapp, lambda: window._FUNCTION not in window._tasks)
        assert threads["plot_im"] == threading.get_ident() != threads["flatten"]
    finally:
        window.close()
        _process_events(qapp)
        clear_shms(names.values())


@requires_qt6
def test_closing_the_manager_gui_ends_a_calibration_before_its_streams_close(qapp, tmp_path):
    from pyrtc.gui import main_window

    config_path, names = private_synthetic_config(tmp_path, include_psf=False)
    window = main_window.ManagerMainWindow(config_path=str(config_path), refresh_ms=50)
    calibration_alive_at_close = []
    close_adapter = window.adapter.close

    def _close():
        calibration_alive_at_close.append(window._function_thread.is_alive())
        close_adapter()

    try:
        window.start_system()
        _wait_until(qapp, window.stop_action.isEnabled)
        window.adapter.manager.get_component("loop").num_iters_im = 10**9
        window._run_component_function("loop", "compute_im")
        assert window._function_thread.is_alive()
        window.adapter.close = _close
    finally:
        window.close()
        _process_events(qapp)
        clear_shms(names.values())
    assert calibration_alive_at_close == [False]
