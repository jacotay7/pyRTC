"""Qt main window for the pyrtc manager GUI."""

from __future__ import annotations

from collections import deque
from html import escape
import logging
from pathlib import Path
import queue
import threading
import time

from pyrtc.qt_compat import require_qt6, unavailable_qt_class

_GUI_INSTALL_HINT = (
    "pyrtc-manager-gui requires GUI dependencies (qtpy and a Qt6 binding). "
    "Install with: pip install pyrtcao[gui]"
)

try:
    require_qt6()
    from qtpy.QtCore import QPointF, QRectF, Qt, QTimer
    from qtpy.QtGui import (
        QAction,
        QBrush,
        QColor,
        QFont,
        QKeySequence,
        QPainter,
        QPainterPath,
        QPen,
    )
    from qtpy.QtWidgets import (
        QApplication,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDockWidget,
        QInputDialog,
        QFileDialog,
        QFormLayout,
        QFrame,
        QGraphicsItem,
        QGraphicsPathItem,
        QGraphicsRectItem,
        QGraphicsScene,
        QGraphicsSimpleTextItem,
        QGraphicsView,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QPlainTextEdit,
        QScrollArea,
        QSizePolicy,
        QSplitter,
        QStatusBar,
        QTabWidget,
        QToolBar,
        QToolButton,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )

    _GUI_IMPORT_ERROR = None
except ImportError as exc:
    _GUI_IMPORT_ERROR = exc
    _QtUnavailable = unavailable_qt_class(_GUI_INSTALL_HINT, exc)

    QAction = QApplication = QComboBox = QDialog = QDialogButtonBox = QDockWidget = QFileDialog = (
        QFormLayout
    ) = QFrame = QGraphicsItem = QGraphicsPathItem = QGraphicsRectItem = QGraphicsScene = (
        QGraphicsSimpleTextItem
    ) = QGraphicsView = QHBoxLayout = QLabel = QLineEdit = QListWidget = QListWidgetItem = (
        QMainWindow
    ) = QMessageBox = QPushButton = QPlainTextEdit = QScrollArea = QSizePolicy = QSplitter = (
        QStatusBar
    ) = QTabWidget = QToolBar = QToolButton = QTextEdit = QVBoxLayout = QWidget = QTimer = (
        QInputDialog
    ) = _QtUnavailable
    QPointF = QRectF = QBrush = QColor = QFont = QKeySequence = QPainter = QPainterPath = QPen = (
        Qt
    ) = _QtUnavailable

from pyrtc.logging_utils import get_logger
from pyrtc.component_descriptors import list_component_descriptors

from .manager_adapter import ManagerAdapter, format_parameter_value
from .models import GraphEdgeModel, GraphNodeModel, GraphSnapshot
from .theme import build_main_window_stylesheet, get_theme


logger = get_logger(__name__)


def _format_log_line_html(text: str, theme, *, level: int | None = None) -> str:
    level_colors = {
        logging.DEBUG: theme.subtext,
        logging.INFO: theme.running,
        logging.WARNING: theme.degraded,
        logging.ERROR: theme.failed,
        logging.CRITICAL: theme.failed,
    }
    parts = [part.strip() for part in text.split("|")]
    if len(parts) < 5:
        color = level_colors.get(level, theme.text)
        return f'<div><span style="color:{color};">{escape(text)}</span></div>'

    timestamp, level_text, process_name, logger_name = parts[:4]
    message = " | ".join(parts[4:])
    level_color = level_colors.get(level, None)
    if level_color is None:
        normalized = level_text.strip().upper()
        if normalized == "DEBUG":
            level_color = theme.subtext
        elif normalized == "INFO":
            level_color = theme.running
        elif normalized == "WARNING":
            level_color = theme.degraded
        elif normalized in {"ERROR", "CRITICAL"}:
            level_color = theme.failed
        else:
            level_color = theme.text

    return (
        "<div>"
        f'<span style="color:{theme.subtext};">{escape(timestamp)}</span>'
        f'<span style="color:{theme.border};"> | </span>'
        f'<span style="color:{level_color};font-weight:700;">{escape(level_text)}</span>'
        f'<span style="color:{theme.border};"> | </span>'
        f'<span style="color:{theme.accent};">{escape(process_name)}</span>'
        f'<span style="color:{theme.border};"> | </span>'
        f'<span style="color:{theme.subtext};">{escape(logger_name)}</span>'
        f'<span style="color:{theme.border};"> | </span>'
        f'<span style="color:{theme.text};">{escape(message)}</span>'
        "</div>"
    )


class _GuiLogHandler(logging.Handler):
    def __init__(self, max_lines: int = 500) -> None:
        super().__init__()
        self._messages = deque(maxlen=max_lines)
        self.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(processName)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._messages.append({"level": record.levelno, "text": self.format(record)})
        except Exception:
            pass

    def render_html(self, theme) -> str:
        return "".join(
            _format_log_line_html(entry["text"], theme, level=entry["level"])
            for entry in list(self._messages)  # other threads log while this runs
        )


def _build_log_html(lines: list[str], theme, *, title: str | None = None) -> str:
    html_lines = []
    if title:
        html_lines.append(
            f'<div style="margin:8px 0 4px 0;color:{theme.accent};font-weight:700;">{escape(title)}</div>'
        )
    for line in lines:
        html_lines.append(_format_log_line_html(line, theme))
    return "".join(html_lines)


def _require_gui_backend() -> None:
    if _GUI_IMPORT_ERROR is not None:
        raise ImportError(_GUI_INSTALL_HINT) from _GUI_IMPORT_ERROR


class GraphEdgeItem:
    def __init__(self, scene, source_item, target_item, edge: GraphEdgeModel, theme):
        self.scene = scene
        self.source_item = source_item
        self.target_item = target_item
        self.edge = edge
        self.path_item = QGraphicsPathItem()
        self.label_item = QGraphicsSimpleTextItem(edge.label)
        self.path_item.setZValue(0)
        self.label_item.setZValue(0)
        self.scene.addItem(self.path_item)
        self.scene.addItem(self.label_item)
        self.apply_theme(theme)
        self.update_positions()

    def apply_theme(self, theme) -> None:
        self.path_item.setPen(QPen(QColor(theme.edge), 2.0))
        self.label_item.setBrush(QBrush(QColor(theme.subtext)))

    def update_positions(self) -> None:
        source_rect = self.source_item.sceneBoundingRect()
        target_rect = self.target_item.sceneBoundingRect()
        flow_left_to_right = target_rect.center().x() >= source_rect.center().x()
        source_side = "right" if flow_left_to_right else "left"
        target_side = "left" if flow_left_to_right else "right"
        source_point = self.source_item.connection_anchor(source_side)
        target_point = self.target_item.connection_anchor(target_side)
        source_rect = self.source_item.sceneBoundingRect()
        target_rect = self.target_item.sceneBoundingRect()
        lane_seed = (
            abs(hash((self.edge.source_section, self.edge.target_section, self.edge.source_stream)))
            % 3
        )
        lane_offset = 16.0 + lane_seed * 10.0
        stub = 16.0
        path = QPainterPath(source_point)

        horizontal_gap = (
            target_rect.left() - source_rect.right()
            if flow_left_to_right
            else source_rect.left() - target_rect.right()
        )
        if horizontal_gap >= 48.0:
            if flow_left_to_right:
                lane_start_x = source_rect.right() + stub
                lane_end_x = target_rect.left() - stub
            else:
                lane_start_x = source_rect.left() - stub
                lane_end_x = target_rect.right() + stub
            midpoint_x = lane_start_x + (lane_end_x - lane_start_x) / 2.0
            path.lineTo(lane_start_x, source_point.y())
            path.lineTo(midpoint_x, source_point.y())
            path.lineTo(midpoint_x, target_point.y())
            path.lineTo(lane_end_x, target_point.y())
        else:
            route_above = source_rect.center().y() <= target_rect.center().y()
            if route_above:
                lane_y = min(source_rect.top(), target_rect.top()) - lane_offset
            else:
                lane_y = max(source_rect.bottom(), target_rect.bottom()) + lane_offset

            if flow_left_to_right:
                source_stub_x = source_rect.right() + stub
                target_stub_x = target_rect.left() - stub
            else:
                source_stub_x = source_rect.left() - stub
                target_stub_x = target_rect.right() + stub

            path.lineTo(source_stub_x, source_point.y())
            path.lineTo(source_stub_x, lane_y)
            path.lineTo(target_stub_x, lane_y)
            path.lineTo(target_stub_x, target_point.y())
        path.lineTo(target_point)
        self.path_item.setPath(path)
        midpoint = path.pointAtPercent(0.5)
        self.label_item.setPos(midpoint.x() - 24.0, midpoint.y() - 18.0)


class GraphNodeButtonItem(QGraphicsRectItem):
    def __init__(
        self,
        label: str,
        x: float,
        y: float,
        width: float,
        callback,
        *,
        enabled: bool = True,
        parent=None,
    ):
        super().__init__(QRectF(x, y, width, 22.0), parent)
        self._callback = callback
        self._enabled = enabled
        self.label_item = QGraphicsSimpleTextItem(label, self)
        self.label_item.setPos(x + 10.0, y + 3.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setZValue(2)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    def apply_theme(self, theme) -> None:
        if self._enabled:
            fill = QColor(theme.button_bg)
            text = QColor(theme.button_fg)
        else:
            fill = QColor(theme.panel_alt_bg)
            text = QColor(theme.subtext)
        self.setBrush(QBrush(fill))
        self.setPen(QPen(QColor(theme.border), 1.0))
        self.label_item.setBrush(QBrush(text))

    def mousePressEvent(self, event):
        if self._enabled and self._callback is not None:
            self._callback()
            event.accept()
            return
        super().mousePressEvent(event)


class GraphNodeItem(QGraphicsRectItem):
    def __init__(
        self,
        node: GraphNodeModel,
        theme,
        selection_callback,
        action_callback,
        position_callback=None,
    ):
        super().__init__(QRectF(0.0, 0.0, 220.0, 152.0))
        self.node = node
        self.theme = theme
        self._selection_callback = selection_callback
        self._action_callback = action_callback
        self._position_callback = position_callback
        self._edge_items = []
        self._blink_on = False
        self._drag_state_callback = None
        self._selection_guard = None
        self._press_time = 0.0
        self._drag_started = False
        self._drag_activation_delay = 0.12
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(1)

        self.title_item = QGraphicsSimpleTextItem(node.title, self)
        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSize(11)
        self.title_item.setFont(title_font)
        self.title_item.setPos(14.0, 10.0)

        self.subtitle_item = QGraphicsSimpleTextItem(node.subtitle, self)
        self.subtitle_item.setPos(14.0, 34.0)

        self.state_item = QGraphicsSimpleTextItem(self._state_text(), self)
        self.state_item.setPos(14.0, 60.0)
        if node.alerts:
            self.setToolTip("\n".join(node.alerts))

        self.streams_item = QGraphicsSimpleTextItem(self._stream_text(), self)
        self.streams_item.setPos(14.0, 84.0)

        self.start_button = GraphNodeButtonItem(
            "Start",
            14.0,
            118.0,
            76.0,
            lambda: self._action_callback("start", self.node.section_name),
            enabled=self.node.can_start,
            parent=self,
        )
        self.stop_button = GraphNodeButtonItem(
            "Stop",
            102.0,
            118.0,
            76.0,
            lambda: self._action_callback("stop", self.node.section_name),
            enabled=self.node.can_stop,
            parent=self,
        )

        self.setPos(node.x, node.y)
        self.apply_theme(theme)

    def _state_text(self) -> str:
        state = self.node.state.upper()
        if not self.node.alerts:
            return state
        alert = self.node.alerts[0]
        if len(alert) > 34:
            alert = alert[:33] + "\u2026"
        extra = f" (+{len(self.node.alerts) - 1})" if len(self.node.alerts) > 1 else ""
        return f"{state}  \u26a0 {alert}{extra}"

    def _stream_text(self) -> str:
        inputs = ", ".join(self.node.input_streams) or "-"
        outputs = ", ".join(self.node.output_streams) or "-"
        return f"in: {inputs}\nout: {outputs}"

    def apply_theme(self, theme) -> None:
        self.theme = theme
        fill = self._fill_color(theme)
        self.setBrush(QBrush(fill))
        border_color = theme.accent if self.isSelected() else theme.border
        self.setPen(QPen(QColor(border_color), 2.0))
        self.title_item.setBrush(QBrush(QColor(theme.text)))
        self.subtitle_item.setBrush(QBrush(QColor(theme.subtext)))
        self.state_item.setBrush(QBrush(QColor(self._state_color(theme))))
        self.streams_item.setBrush(QBrush(QColor(theme.subtext)))
        self.start_button.set_enabled(self.node.can_start)
        self.stop_button.set_enabled(self.node.can_stop)
        self.start_button.apply_theme(theme)
        self.stop_button.apply_theme(theme)

    def _state_color(self, theme):
        mapping = {
            "running": theme.running,
            "degraded": theme.degraded,
            "failed": theme.failed,
            "stopped": theme.stopped,
            "created": theme.stopped,
            "validated": theme.accent,
            "built": theme.accent,
            "building": theme.accent,
            "starting": theme.accent,
            "stopping": theme.degraded,
        }
        if self.node.alerts and self.node.state == "running":
            return theme.degraded
        return mapping.get(self.node.state, theme.subtext)

    def _fill_color(self, theme):
        if self.node.state == "failed" and self._blink_on:
            return QColor(theme.failed).lighter(140)
        return QColor(theme.panel_bg)

    def set_blink_state(self, blink_on: bool) -> None:
        self._blink_on = blink_on
        self.apply_theme(self.theme)

    def add_edge(self, edge_item: GraphEdgeItem) -> None:
        self._edge_items.append(edge_item)

    def set_drag_state_callback(self, callback) -> None:
        self._drag_state_callback = callback

    def set_selection_guard(self, callback) -> None:
        self._selection_guard = callback

    def connection_anchor(self, side: str):
        rect = self.sceneBoundingRect()
        if side == "right":
            return QPointF(rect.right(), rect.center().y())
        return QPointF(rect.left(), rect.center().y())

    def itemChange(self, change, value):
        result = super().itemChange(change, value)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            for edge_item in self._edge_items:
                edge_item.update_positions()
            if self._position_callback is not None:
                self._position_callback(
                    self.node.section_name, float(self.pos().x()), float(self.pos().y())
                )
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.apply_theme(self.theme)
            if bool(value) and (self._selection_guard is None or self._selection_guard()):
                self._press_time = time.monotonic()
                self._selection_callback(self.node.section_name)
        return result

    def mousePressEvent(self, event):
        self._press_time = time.monotonic()
        self._drag_started = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if time.monotonic() - self._press_time < self._drag_activation_delay:
            event.accept()
            return
        if not self._drag_started and self._drag_state_callback is not None:
            self._drag_state_callback(True)
            self._drag_started = True
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self._drag_state_callback is not None:
            self._drag_state_callback(False)
        self._drag_started = False


class GraphCanvas(QGraphicsView):
    def __init__(
        self, selection_callback, deselection_callback, action_callback, position_callback=None
    ):
        super().__init__()
        self.selection_callback = selection_callback
        self.deselection_callback = deselection_callback
        self.action_callback = action_callback
        self.position_callback = position_callback
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._items_by_section = {}
        self._edge_items = []
        self._dragging = False
        self._suppress_selection_callback = False
        self._persist_positions = True
        self._zoom = 1.0

    @property
    def is_dragging(self) -> bool:
        return self._dragging

    def set_dragging(self, dragging: bool) -> None:
        self._dragging = dragging

    def rebuild(self, snapshot: GraphSnapshot, theme, *, blink_on: bool) -> None:
        positions = {
            section_name: (item.pos().x(), item.pos().y())
            for section_name, item in self._items_by_section.items()
        }
        self._persist_positions = False
        self.scene.clear()
        self._items_by_section = {}
        self._edge_items = []
        self.setBackgroundBrush(QBrush(QColor(theme.canvas_bg)))

        for node in snapshot.nodes:
            item = GraphNodeItem(
                node,
                theme,
                self.selection_callback,
                self.action_callback,
                position_callback=self._handle_item_position_changed,
            )
            item.set_drag_state_callback(self.set_dragging)
            item.set_selection_guard(self.should_emit_selection_callback)
            if node.section_name in positions:
                x, y = positions[node.section_name]
                item.setPos(x, y)
            self.scene.addItem(item)
            item.set_blink_state(blink_on)
            self._items_by_section[node.section_name] = item

        for edge in snapshot.edges:
            source_item = self._items_by_section.get(edge.source_section)
            target_item = self._items_by_section.get(edge.target_section)
            if source_item is None or target_item is None:
                continue
            edge_item = GraphEdgeItem(self.scene, source_item, target_item, edge, theme)
            source_item.add_edge(edge_item)
            target_item.add_edge(edge_item)
            self._edge_items.append(edge_item)

        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-80.0, -80.0, 120.0, 120.0))
        self._persist_positions = True

    def set_blink_state(self, blink_on: bool) -> None:
        for item in self._items_by_section.values():
            item.set_blink_state(blink_on)

    def _handle_item_position_changed(self, section_name: str, x: float, y: float) -> None:
        if self._persist_positions and self.position_callback is not None:
            self.position_callback(section_name, x, y)

    def select_section(self, section_name: str) -> None:
        item = self._items_by_section.get(section_name)
        if item is None:
            return
        self._suppress_selection_callback = True
        try:
            self.scene.clearSelection()
            item.setSelected(True)
        finally:
            self._suppress_selection_callback = False

    def should_emit_selection_callback(self) -> bool:
        return not self._suppress_selection_callback

    def mousePressEvent(self, event):
        if self.itemAt(event.position().toPoint()) is None:
            self.scene.clearSelection()
            self.deselection_callback()
        super().mousePressEvent(event)

    def zoom_in(self) -> None:
        self._apply_zoom(1.15)

    def zoom_out(self) -> None:
        self._apply_zoom(1.0 / 1.15)

    def reset_zoom(self) -> None:
        if self._zoom == 0:
            return
        self.scale(1.0 / self._zoom, 1.0 / self._zoom)
        self._zoom = 1.0

    def _apply_zoom(self, factor: float) -> None:
        new_zoom = self._zoom * factor
        if new_zoom < 0.35 or new_zoom > 4.0:
            return
        self.scale(factor, factor)
        self._zoom = new_zoom

    def wheelEvent(self, event):
        if event.angleDelta().y() > 0:
            self.zoom_in()
        else:
            self.zoom_out()
        event.accept()


class ComponentSettingsDialog(QDialog):
    def __init__(
        self,
        *,
        section_name: str,
        descriptor,
        class_name: str,
        class_file: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Component Settings")
        self._descriptor = descriptor
        self._field_inputs = {}
        self._input_stream_inputs = {}
        self._output_stream_inputs = {}

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        self.section_input = QLineEdit(section_name)
        form.addRow("sectionName", self.section_input)

        self.class_name_input = QLineEdit(class_name)
        form.addRow("class_name", self.class_name_input)

        self.class_file_input = QLineEdit(class_file or "")
        form.addRow("class_file", self.class_file_input)

        for field_descriptor in descriptor.all_fields:
            editor = QLineEdit(
                "" if field_descriptor.default is None else str(field_descriptor.default)
            )
            editor.setToolTip(field_descriptor.description)
            if field_descriptor.required and field_descriptor.default is None:
                editor.setPlaceholderText("required")
            form.addRow(field_descriptor.name, editor)
            self._field_inputs[field_descriptor.name] = editor

        if descriptor.input_streams:
            for stream in descriptor.input_streams:
                if stream.name == "*":
                    continue
                editor = QLineEdit(stream.name)
                editor.setToolTip(f"Input SHM name for semantic stream '{stream.name}'")
                form.addRow(f"input:{stream.name}", editor)
                self._input_stream_inputs[stream.name] = editor

        if descriptor.output_streams:
            for stream in descriptor.output_streams:
                if stream.name == "*":
                    continue
                editor = QLineEdit(stream.name)
                editor.setToolTip(f"Output SHM name for semantic stream '{stream.name}'")
                form.addRow(f"output:{stream.name}", editor)
                self._output_stream_inputs[stream.name] = editor

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict[str, object]:
        field_values = {
            name: editor.text()
            for name, editor in self._field_inputs.items()
            if editor.text() != ""
        }
        return {
            "section_name": self.section_input.text().strip(),
            "class_name": self.class_name_input.text().strip(),
            "class_file": self.class_file_input.text().strip() or None,
            "fields": field_values,
            "input_streams": {
                name: editor.text().strip() or name
                for name, editor in self._input_stream_inputs.items()
            },
            "output_streams": {
                name: editor.text().strip() or name
                for name, editor in self._output_stream_inputs.items()
            },
        }


class ManagerMainWindow(QMainWindow):
    """Main window of the manager GUI.

    Manager calls can take seconds or minutes (hard-RTC start, calibrations),
    so they run in worker threads through :meth:`_run_in_background`. Workers
    use only ``self.adapter``. Their results go through a queue that a timer
    empties on the main thread, the only one that may touch a widget.
    """

    # Task kinds; at most one task of each runs at a time.
    _SYSTEM = "system"  # changes the manager: build, start, stop, restart, ...
    _FUNCTION = "function"  # a component method, e.g. a calibration
    _STATUS = "status"
    _INSPECTOR = "inspector"

    # Seconds to wait for the system to close when the window closes.
    _CLOSE_TIMEOUT = 30.0

    def __init__(
        self,
        *,
        config_path: str | None = None,
        mode: str | None = None,
        theme_name: str = "dark",
        refresh_ms: int = 1000,
    ):
        _require_gui_backend()
        super().__init__()
        self.adapter = ManagerAdapter()
        self.theme_name = theme_name
        self.refresh_ms = refresh_ms
        self.manager_mode = mode or "soft-rtc"
        self.build_mode = False
        self.selected_section: str | None = None
        self._blink_on = False
        self._field_inputs = {}
        self._field_texts = {}
        self._function_buttons = []
        self._inspector_section: str | None = None
        self._updating_mode_selector = False
        self._last_log_html = ""
        self._tasks: dict[str, str] = {}
        self._task_results = queue.SimpleQueue()
        self._status_requested = False
        self._function_thread: threading.Thread | None = None
        self._function_section: str | None = None
        self._gui_log_handler = _GuiLogHandler()
        get_logger().addHandler(self._gui_log_handler)

        self.setWindowTitle("pyrtc Manager GUI")
        self.resize(1500, 920)
        self._build_ui()
        self._build_toolbar(mode)
        self._build_menubar()
        self._update_action_states(None)
        self._apply_theme()

        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self.refresh_view)
        self.refresh_timer.start(self.refresh_ms)

        self.blink_timer = QTimer(self)
        self.blink_timer.timeout.connect(self._toggle_blink)
        self.blink_timer.start(700)

        self.task_timer = QTimer(self)
        self.task_timer.timeout.connect(self._handle_task_results)
        self.task_timer.start(30)

        if config_path:
            self.load_config(config_path, mode=mode)

    def _run_in_background(
        self, kind: str, label: str, work, done, *, error_title: str, inline: bool = False
    ) -> bool:
        """Call ``work()`` in a thread, then ``done(result)`` on the main thread.

        Returns ``False``, without calling anything, while a task of the same
        ``kind`` runs. ``inline`` runs a quick call at once on the main thread.
        """

        if kind in self._tasks:
            if kind in (self._SYSTEM, self._FUNCTION):
                self.statusBar().showMessage(f"Still busy: {self._tasks[kind]}", 3000)
            return False
        self._tasks[kind] = label

        def _work():
            result, error = None, None
            try:
                result = work()
            except Exception as exc:
                error = exc
            self._task_results.put((kind, result, error, done, error_title))

        if inline:
            _work()
            self._handle_task_results()
            return True
        if kind in (self._SYSTEM, self._FUNCTION):
            self.statusBar().showMessage(f"{label} ...")
            self._render_status()
        thread = threading.Thread(target=_work, name=f"pyrtc-gui-{kind}", daemon=True)
        if kind == self._FUNCTION:
            self._function_thread = thread
        thread.start()
        return True

    def _handle_task_results(self) -> None:
        while True:
            try:
                kind, result, error, done, error_title = self._task_results.get_nowait()
            except queue.Empty:
                return
            self._tasks.pop(kind, None)
            if error is None:
                done(result)
                continue
            if kind != self._STATUS:
                self.refresh_view()
            self._show_error(error_title, error)

    def _run_system_action(self, label: str, work, message: str, *, error_title: str) -> None:
        def _done(_result):
            self.statusBar().showMessage(message, 3000)
            self.refresh_view()
            if self.selected_section and not self._edited_fields():
                self._populate_inspector(self.selected_section)

        self._run_in_background(self._SYSTEM, label, work, _done, error_title=error_title)

    def _uses_rpc(self) -> bool:
        """Whether reading or setting a live parameter goes to a child process."""

        manager = self.adapter.manager
        return bool(
            manager is not None and manager.runtimes and self.adapter.selected_mode() == "hard-rtc"
        )

    def _register_window_shortcut(self, action, shortcut) -> None:
        action.setShortcut(shortcut)
        action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.addAction(action)

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        self.catalog_panel = QFrame()
        self.catalog_panel.setObjectName("Panel")
        catalog_layout = QVBoxLayout(self.catalog_panel)
        catalog_layout.setContentsMargins(12, 12, 12, 12)
        catalog_layout.setSpacing(10)
        catalog_title = QLabel("System Components")
        catalog_layout.addWidget(catalog_title)
        self.component_list = QListWidget()
        self.component_list.currentTextChanged.connect(self._handle_component_selected)
        catalog_layout.addWidget(self.component_list)

        center_panel = QFrame()
        center_panel.setObjectName("Panel")
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(12, 12, 12, 12)
        center_layout.setSpacing(10)
        self.summary_label = QLabel("No config loaded")
        self.summary_label.setObjectName("SubtleText")
        center_layout.addWidget(self.summary_label)
        self.graph_canvas = GraphCanvas(
            self._select_section_from_canvas,
            self._clear_selection,
            self._handle_node_action,
            position_callback=self._store_component_position,
        )
        center_layout.addWidget(self.graph_canvas)

        self.inspector_panel = QFrame()
        self.inspector_panel.setObjectName("Panel")
        inspector_layout = QVBoxLayout(self.inspector_panel)
        inspector_layout.setContentsMargins(12, 12, 12, 12)
        inspector_layout.setSpacing(10)
        self.inspector_title = QLabel("Inspector")
        inspector_layout.addWidget(self.inspector_title)
        self.inspector_status = QLabel("Select a component")
        self.inspector_status.setObjectName("SubtleText")
        inspector_layout.addWidget(self.inspector_status)
        self.inspector_empty_state = QLabel(
            "Select a component to inspect its settings and actions."
        )
        self.inspector_empty_state.setObjectName("SubtleText")
        self.inspector_empty_state.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.inspector_empty_state.setWordWrap(True)
        inspector_layout.addWidget(self.inspector_empty_state)
        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setDocumentMode(True)
        self.inspector_tabs.setUsesScrollButtons(False)
        self.properties_section = QWidget()
        properties_layout = QVBoxLayout(self.properties_section)
        properties_layout.setContentsMargins(0, 0, 0, 0)
        properties_layout.setSpacing(8)
        self.form_scroll = QScrollArea()
        self.form_scroll.setWidgetResizable(True)
        self.form_container = QWidget()
        self.form_layout = QFormLayout(self.form_container)
        self.form_scroll.setWidget(self.form_container)
        properties_layout.addWidget(self.form_scroll)
        button_row = QHBoxLayout()
        self.refresh_component_button = QPushButton("Refresh")
        self.refresh_component_button.clicked.connect(self._refresh_selected_component)
        button_row.addWidget(self.refresh_component_button)
        self.apply_button = QPushButton("Apply")
        self.apply_button.clicked.connect(self._apply_selected_component)
        button_row.addWidget(self.apply_button)
        properties_layout.addLayout(button_row)

        self.functions_section = QWidget()
        functions_section_layout = QVBoxLayout(self.functions_section)
        functions_section_layout.setContentsMargins(0, 0, 0, 0)
        functions_section_layout.setSpacing(8)
        self.functions_scroll = QScrollArea()
        self.functions_scroll.setWidgetResizable(True)
        self.functions_container = QWidget()
        self.functions_layout = QVBoxLayout(self.functions_container)
        self.functions_layout.setContentsMargins(0, 0, 0, 0)
        self.functions_layout.setSpacing(8)
        self.functions_empty_state = QLabel("No functions available for this component.")
        self.functions_empty_state.setObjectName("SubtleText")
        self.functions_empty_state.setWordWrap(True)
        self.functions_layout.addWidget(self.functions_empty_state)
        self.functions_layout.addStretch(1)
        self.functions_scroll.setWidget(self.functions_container)
        functions_section_layout.addWidget(self.functions_scroll)

        self.inspector_tabs.addTab(self.properties_section, "Properties")
        self.inspector_tabs.addTab(self.functions_section, "Functions")
        self.inspector_tabs.setVisible(False)
        inspector_layout.addWidget(self.inspector_tabs, stretch=1)

        splitter.addWidget(self.catalog_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(self.inspector_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)

        self.log_dock = QDockWidget("Logs", self)
        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_dock.setWidget(self.log_output)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)

        self.setStatusBar(QStatusBar())

    def _build_toolbar(self, mode: str | None) -> None:
        toolbar = QToolBar("Manager")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.load_action = QAction("Load", self)
        self.load_action.triggered.connect(self.open_config_dialog)
        toolbar.addAction(self.load_action)

        self.validate_action = QAction("Validate", self)
        self.validate_action.triggered.connect(self.validate_config)
        toolbar.addAction(self.validate_action)

        self.build_action = QAction("Build", self)
        self.build_action.triggered.connect(self.build_system)
        toolbar.addAction(self.build_action)

        self.start_action = QAction("Start", self)
        self.start_action.triggered.connect(self.start_system)
        toolbar.addAction(self.start_action)

        self.stop_action = QAction("Stop", self)
        self.stop_action.triggered.connect(self.stop_system)
        toolbar.addAction(self.stop_action)

        self.reset_action = QAction("Reset", self)
        self.reset_action.triggered.connect(self.reset_system)
        toolbar.addAction(self.reset_action)

        self.toolbar_zoom_in_action = QAction("Zoom +", self)
        self.toolbar_zoom_in_action.triggered.connect(self.graph_canvas.zoom_in)
        toolbar.addAction(self.toolbar_zoom_in_action)

        self.toolbar_zoom_out_action = QAction("Zoom -", self)
        self.toolbar_zoom_out_action.triggered.connect(self.graph_canvas.zoom_out)
        toolbar.addAction(self.toolbar_zoom_out_action)

        self.toolbar_zoom_reset_action = QAction("Zoom 1:1", self)
        self.toolbar_zoom_reset_action.triggered.connect(self.graph_canvas.reset_zoom)
        toolbar.addAction(self.toolbar_zoom_reset_action)

        self.viewer_action = QAction("Launch Viewer", self)
        self.viewer_action.triggered.connect(self.launch_viewer)
        self._register_window_shortcut(self.viewer_action, QKeySequence("Ctrl+Shift+V"))
        toolbar.addAction(self.viewer_action)

        toolbar.addSeparator()
        mode_label = QLabel("Mode")
        toolbar.addWidget(mode_label)
        self.mode_selector = QComboBox()
        self.mode_selector.addItem("Soft IOC", "soft-rtc")
        self.mode_selector.addItem("Hard IOC", "hard-rtc")
        self.mode_selector.currentIndexChanged.connect(self._handle_mode_selector_changed)
        toolbar.addWidget(self.mode_selector)
        self._update_mode_selector()

    def _build_menubar(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        self.save_action = QAction("Save", self)
        self.load_action.setShortcut(QKeySequence.StandardKey.Open)
        self.save_action.triggered.connect(self.save_config)
        self.save_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_as_action = QAction("Save As", self)
        self.save_as_action.triggered.connect(self.save_config_as)
        self.save_as_action.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.exit_action = QAction("Exit", self)
        self.exit_action.triggered.connect(self.close)
        self.exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        file_menu.addAction(self.load_action)
        file_menu.addAction(self.save_action)
        file_menu.addAction(self.save_as_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

        edit_menu = self.menuBar().addMenu("Edit")
        self.build_mode_action = QAction("Build Mode", self, checkable=True)
        self.build_mode_action.toggled.connect(self._set_build_mode)
        self._register_window_shortcut(self.build_mode_action, QKeySequence("Ctrl+Shift+B"))
        self.add_component_action = QAction("Add Standard Component", self)
        self.add_component_action.triggered.connect(self.add_standard_component)
        self._register_window_shortcut(self.add_component_action, QKeySequence("Ctrl+Shift+N"))
        self.import_component_action = QAction("Import Component Class", self)
        self.import_component_action.triggered.connect(self.import_component_class)
        self._register_window_shortcut(self.import_component_action, QKeySequence("Ctrl+I"))
        self.import_component_file_action = QAction("Import Component From File", self)
        self.import_component_file_action.triggered.connect(self.import_component_file)
        self._register_window_shortcut(
            self.import_component_file_action, QKeySequence("Ctrl+Shift+I")
        )
        self.remove_component_action = QAction("Remove Selected Component", self)
        self.remove_component_action.triggered.connect(self.remove_selected_component)
        self.remove_component_action.setShortcut(QKeySequence.StandardKey.Delete)
        self.add_connection_action = QAction("Add Connection", self)
        self.add_connection_action.triggered.connect(self.add_connection)
        self._register_window_shortcut(self.add_connection_action, QKeySequence("Ctrl+Shift+C"))
        self.remove_connection_action = QAction("Remove Connection", self)
        self.remove_connection_action.triggered.connect(self.remove_connection)
        self._register_window_shortcut(
            self.remove_connection_action, QKeySequence("Ctrl+Alt+Backspace")
        )
        self.soft_mode_action = QAction("Soft RTC Mode", self, checkable=True)
        self.soft_mode_action.triggered.connect(lambda: self._set_manager_mode("soft-rtc"))
        self.hard_mode_action = QAction("Hard RTC Mode", self, checkable=True)
        self.hard_mode_action.triggered.connect(lambda: self._set_manager_mode("hard-rtc"))
        edit_menu.addAction(self.build_mode_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.add_component_action)
        edit_menu.addAction(self.import_component_action)
        edit_menu.addAction(self.import_component_file_action)
        edit_menu.addAction(self.remove_component_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.add_connection_action)
        edit_menu.addAction(self.remove_connection_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.soft_mode_action)
        edit_menu.addAction(self.hard_mode_action)

        view_menu = self.menuBar().addMenu("View")
        self.refresh_action = QAction("Refresh", self)
        self.refresh_action.triggered.connect(self.refresh_view)
        self.refresh_action.setShortcut(QKeySequence.StandardKey.Refresh)
        self.restart_action = QAction("Restart Selected", self)
        self.restart_action.triggered.connect(self.restart_selected_component)
        self._register_window_shortcut(self.restart_action, QKeySequence("Ctrl+Shift+R"))
        self.toggle_logs_action = self.log_dock.toggleViewAction()
        self.toggle_logs_action.setText("Show Logs")
        self._register_window_shortcut(self.toggle_logs_action, QKeySequence("Ctrl+Shift+L"))
        self.zoom_in_action = QAction("Zoom In", self)
        self.zoom_in_action.triggered.connect(self.graph_canvas.zoom_in)
        self.zoom_in_action.setShortcut(QKeySequence.StandardKey.ZoomIn)
        self.zoom_out_action = QAction("Zoom Out", self)
        self.zoom_out_action.triggered.connect(self.graph_canvas.zoom_out)
        self.zoom_out_action.setShortcut(QKeySequence.StandardKey.ZoomOut)
        self.zoom_reset_action = QAction("Reset Zoom", self)
        self.zoom_reset_action.triggered.connect(self.graph_canvas.reset_zoom)
        self.zoom_reset_action.setShortcut(QKeySequence("Ctrl+0"))
        self.dark_theme_action = QAction("Dark Theme", self, checkable=True)
        self.dark_theme_action.triggered.connect(lambda: self._set_theme("dark"))
        self._register_window_shortcut(self.dark_theme_action, QKeySequence("Ctrl+Alt+D"))
        self.light_theme_action = QAction("Light Theme", self, checkable=True)
        self.light_theme_action.triggered.connect(lambda: self._set_theme("light"))
        self._register_window_shortcut(self.light_theme_action, QKeySequence("Ctrl+Alt+L"))
        view_menu.addAction(self.viewer_action)
        view_menu.addAction(self.refresh_action)
        view_menu.addAction(self.restart_action)
        view_menu.addAction(self.toggle_logs_action)
        view_menu.addSeparator()
        view_menu.addAction(self.zoom_in_action)
        view_menu.addAction(self.zoom_out_action)
        view_menu.addAction(self.zoom_reset_action)
        view_menu.addSeparator()
        view_menu.addAction(self.dark_theme_action)
        view_menu.addAction(self.light_theme_action)
        self._update_mode_actions()
        self._update_theme_actions()

    def _apply_theme(self) -> None:
        theme = get_theme(self.theme_name)
        self.setStyleSheet(build_main_window_stylesheet(theme))

    def _update_theme_actions(self) -> None:
        if hasattr(self, "dark_theme_action"):
            self.dark_theme_action.setChecked(self.theme_name == "dark")
        if hasattr(self, "light_theme_action"):
            self.light_theme_action.setChecked(self.theme_name == "light")

    def _update_mode_actions(self) -> None:
        if hasattr(self, "soft_mode_action"):
            self.soft_mode_action.setChecked(self.manager_mode == "soft-rtc")
        if hasattr(self, "hard_mode_action"):
            self.hard_mode_action.setChecked(self.manager_mode == "hard-rtc")
        self._update_mode_selector()

    def _update_mode_selector(self) -> None:
        if not hasattr(self, "mode_selector"):
            return
        self._updating_mode_selector = True
        try:
            index = self.mode_selector.findData(self.manager_mode)
            if index >= 0 and self.mode_selector.currentIndex() != index:
                self.mode_selector.setCurrentIndex(index)
        finally:
            self._updating_mode_selector = False

    def _handle_mode_selector_changed(self, index: int) -> None:
        if self._updating_mode_selector or index < 0:
            return
        mode = self.mode_selector.itemData(index)
        if isinstance(mode, str):
            self._set_manager_mode(mode)

    def _set_theme(self, theme_name: str) -> None:
        self.theme_name = theme_name
        self._apply_theme()
        self._update_theme_actions()
        self.refresh_view()

    def _set_manager_mode(self, mode: str) -> None:
        self.manager_mode = mode
        self._update_mode_actions()
        if not self.adapter.is_loaded():
            return
        try:
            self.adapter.set_mode(mode)
        except Exception as exc:
            self.manager_mode = self.adapter.selected_mode()
            self._update_mode_actions()
            self.statusBar().showMessage(str(exc), 4000)
            return
        self.statusBar().showMessage(f"Manager mode set to {mode}", 3000)
        self.refresh_view()

    def _set_build_mode(self, enabled: bool) -> None:
        if enabled and not self.adapter.is_loaded():
            self.adapter.initialize_empty_config(mode=self.manager_mode)
        self.build_mode = enabled
        self.statusBar().showMessage(
            "Build mode enabled" if enabled else "Build mode disabled", 3000
        )
        self.refresh_view()
        if self.selected_section:
            self._populate_inspector(self.selected_section)

    def _toggle_blink(self) -> None:
        self._blink_on = not self._blink_on
        if not self.graph_canvas.is_dragging:
            self.graph_canvas.set_blink_state(self._blink_on)

    def open_config_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load pyrtc Config", "", "YAML Files (*.yaml *.yml)"
        )
        if path:
            self.load_config(path)

    def load_config(self, config_path: str, *, mode: str | None = None) -> None:
        try:
            self.adapter.load_config(config_path, mode=mode)
        except Exception as exc:
            self._show_error("Load failed", exc)
            return
        self.manager_mode = self.adapter.selected_mode()
        self._update_mode_actions()
        self.statusBar().showMessage(f"Loaded {config_path}", 3000)
        self.refresh_view()

    def save_config(self) -> None:
        if not self.adapter.config_path:
            self.save_config_as()
            return
        try:
            path = self.adapter.save_config()
        except Exception as exc:
            self._show_error("Save failed", exc)
            return
        self._report_saved(path)

    def save_config_as(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save pyrtc Config", self.adapter.config_path or "", "YAML Files (*.yaml *.yml)"
        )
        if not path:
            return
        try:
            saved_path = self.adapter.save_config(path)
        except Exception as exc:
            self._show_error("Save failed", exc)
            return
        self._report_saved(saved_path)

    def _report_saved(self, path: str) -> None:
        message = f"Saved {path}"
        if self.adapter.backup_path:
            message += f" without its comments; original in {self.adapter.backup_path}"
        self.statusBar().showMessage(message, 8000)

    def _store_component_position(self, section_name: str, x: float, y: float) -> None:
        try:
            self.adapter.set_component_position(section_name, x, y)
        except Exception:
            return

    def validate_config(self) -> None:
        self._run_system_action(
            "Validating",
            self.adapter.validate,
            "Configuration is valid",
            error_title="Validation failed",
        )

    def start_system(self) -> None:
        self._run_system_action(
            "Starting the system", self.adapter.start, "System started", error_title="Start failed"
        )

    def build_system(self) -> None:
        self._run_system_action(
            "Building the system", self.adapter.build, "System built", error_title="Build failed"
        )

    def stop_system(self) -> None:
        self._run_system_action(
            "Stopping the system", self.adapter.stop, "System stopped", error_title="Stop failed"
        )

    def reset_system(self) -> None:
        self._run_system_action(
            "Resetting the system", self.adapter.reset, "System reset", error_title="Reset failed"
        )

    def restart_selected_component(self) -> None:
        section_name = self.selected_section
        if not section_name:
            self.statusBar().showMessage("Select a component first", 2500)
            return
        self._run_system_action(
            f"Restarting {section_name}",
            lambda: self.adapter.restart_component(section_name),
            f"Restarted {section_name}",
            error_title="Component restart failed",
        )

    def _handle_node_action(self, action: str, section_name: str) -> None:
        if self.build_mode:
            self.statusBar().showMessage("Disable build mode to start or stop components", 3000)
            return
        self.selected_section = section_name
        if action == "start":
            if self._FUNCTION in self._tasks:
                self.statusBar().showMessage(f"Still busy: {self._tasks[self._FUNCTION]}", 3000)
                return
            self._run_system_action(
                f"Starting {section_name}",
                lambda: self.adapter.start_component(section_name),
                f"Started {section_name}",
                error_title="Component start failed",
            )
        elif action == "stop":
            self._run_system_action(
                f"Stopping {section_name}",
                lambda: self.adapter.stop_component(section_name),
                f"Stopped {section_name}",
                error_title="Component stop failed",
            )

    def launch_viewer(self) -> None:
        try:
            self.adapter.launch_viewer()
        except Exception as exc:
            self._show_error("Viewer launch failed", exc)
            return
        self.statusBar().showMessage("Viewer launched", 3000)

    def refresh_view(self) -> None:
        """Redraw from the last known status and ask for a new one."""

        self._render_status()
        self._request_status()

    def _request_status(self) -> None:
        # A system action holds the manager's lock, and refreshes when done.
        if not self.adapter.is_loaded() or self._SYSTEM in self._tasks:
            return
        if self._STATUS in self._tasks:
            self._status_requested = True
            return
        self._status_requested = False

        def _work():
            try:
                return self.adapter.status()
            except Exception:
                return self.adapter.refresh()

        def _done(_status):
            self._render_status()
            if self._status_requested:
                self._request_status()

        self._run_in_background(
            self._STATUS, "Reading status", _work, _done, error_title="Status refresh failed"
        )

    def _task_text(self) -> str:
        labels = [
            self._tasks[kind] for kind in (self._SYSTEM, self._FUNCTION) if kind in self._tasks
        ]
        return f"  [{', '.join(labels)} ...]" if labels else ""

    def _render_status(self) -> None:
        if not self.adapter.is_loaded():
            return
        status = self.adapter._last_status or {}
        self._update_action_states(status)
        if self.graph_canvas.is_dragging:
            self.summary_label.setText(
                f"state={status.get('state', '-')}  mode={status.get('mode', '-')}  config={self.adapter.config_path or '-'}{self._task_text()}"
            )
            self._refresh_logs()
            return
        snapshot = self.adapter.build_graph_snapshot(
            status, runtime_controls_enabled=not self.build_mode
        )
        self.summary_label.setText(
            f"state={snapshot.state}  mode={snapshot.mode}  config={snapshot.config_path or '-'}{self._task_text()}"
        )
        self._populate_component_list(snapshot)
        self.graph_canvas.rebuild(snapshot, get_theme(self.theme_name), blink_on=self._blink_on)
        if self.selected_section:
            self.graph_canvas.select_section(self.selected_section)
        self._refresh_logs()

    def _update_action_states(self, status: dict | None) -> None:
        is_loaded = self.adapter.is_loaded()
        state = None if status is None else status.get("state")
        is_running = state in {"running", "degraded", "failed"}
        is_built = state == "built"
        runtime_sections = set() if status is None else set(status.get("components", {}))

        # Stop stays available while a component function (a calibration) runs.
        idle = self._SYSTEM not in self._tasks
        free = idle and self._FUNCTION not in self._tasks

        self.load_action.setEnabled(free)
        self.build_mode_action.setEnabled(free)
        self.validate_action.setEnabled(free and is_loaded and not is_running and not is_built)
        self.build_action.setEnabled(
            free and is_loaded and not is_running and not is_built and not self.build_mode
        )
        self.start_action.setEnabled(free and is_loaded and is_built and not self.build_mode)
        self.stop_action.setEnabled(idle and is_running and not self.build_mode)
        self.reset_action.setEnabled(free and is_running and not self.build_mode)
        self.refresh_action.setEnabled(is_running)
        self.restart_action.setEnabled(
            free
            and is_running
            and not self.build_mode
            and bool(self.selected_section)
            and self.selected_section in runtime_sections
        )
        self.viewer_action.setEnabled(True)
        self.save_action.setEnabled(is_loaded)
        self.save_as_action.setEnabled(is_loaded)
        build_enabled = free and is_loaded and self.build_mode
        self.add_component_action.setEnabled(build_enabled)
        self.import_component_action.setEnabled(build_enabled)
        self.import_component_file_action.setEnabled(build_enabled)
        self.remove_component_action.setEnabled(build_enabled and bool(self.selected_section))
        self.add_connection_action.setEnabled(build_enabled)
        self.remove_connection_action.setEnabled(
            build_enabled and bool(self.adapter.connection_names())
        )
        mode_enabled = free and not self.build_mode and not is_running and not is_built
        self.soft_mode_action.setEnabled(mode_enabled)
        self.hard_mode_action.setEnabled(mode_enabled)
        if hasattr(self, "mode_selector"):
            self.mode_selector.setEnabled(mode_enabled)
        for button, available in self._function_buttons:
            button.setEnabled(available and free and not self.build_mode)

    def _populate_component_list(self, snapshot: GraphSnapshot) -> None:
        selected = self.selected_section
        self.component_list.blockSignals(True)
        self.component_list.clear()
        for node in snapshot.nodes:
            item = QListWidgetItem(f"{node.section_name} [{node.state}]")
            item.setData(Qt.ItemDataRole.UserRole, node.section_name)
            self.component_list.addItem(item)
            if node.section_name == selected:
                self.component_list.setCurrentItem(item)
        self.component_list.blockSignals(False)

    def _handle_component_selected(self, _text: str) -> None:
        item = self.component_list.currentItem()
        if item is None:
            return
        section_name = item.data(Qt.ItemDataRole.UserRole)
        self.selected_section = section_name
        self.graph_canvas.select_section(section_name)
        self._populate_inspector(section_name)

    def _select_section_from_canvas(self, section_name: str) -> None:
        self.selected_section = section_name
        for index in range(self.component_list.count()):
            item = self.component_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == section_name:
                self.component_list.setCurrentItem(item)
                break
        self._populate_inspector(section_name)

    def _clear_selection(self) -> None:
        self.selected_section = None
        self._inspector_section = None
        self.component_list.blockSignals(True)
        self.component_list.clearSelection()
        self.component_list.setCurrentItem(None)
        self.component_list.blockSignals(False)
        self.inspector_title.setText("Inspector")
        self.inspector_status.setText("Select a component")
        self.inspector_empty_state.setVisible(True)
        self.inspector_tabs.setVisible(False)
        self._clear_form()
        self._clear_function_buttons()
        self.inspector_tabs.setTabEnabled(0, True)
        self.inspector_tabs.setTabEnabled(1, False)
        self.inspector_tabs.setCurrentIndex(0)
        self._update_action_states(self.adapter._last_status)

    def _clear_form(self) -> None:
        while self.form_layout.rowCount():
            self.form_layout.removeRow(0)
        self._field_inputs = {}
        self._field_texts = {}

    def _clear_function_buttons(self) -> None:
        while self.functions_layout.count():
            item = self.functions_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.functions_empty_state = QLabel("No functions available for this component.")
        self.functions_empty_state.setObjectName("SubtleText")
        self.functions_empty_state.setWordWrap(True)
        self.functions_layout.addWidget(self.functions_empty_state)
        self.functions_layout.addStretch(1)
        self._function_buttons = []

    def _populate_inspector(self, section_name: str) -> None:
        self._clear_form()
        self._clear_function_buttons()
        self._inspector_section = section_name
        self.inspector_title.setText(f"Inspector: {section_name}")
        self.inspector_empty_state.setVisible(False)
        self.inspector_tabs.setVisible(True)

        def _work():
            try:
                rows = self.adapter.get_component_parameters(section_name)
                return section_name, rows, self.adapter.get_component_functions(section_name), None
            except Exception as exc:
                return section_name, [], [], exc

        # When a read is already running, its result handler starts this one.
        self._run_in_background(
            self._INSPECTOR,
            f"Reading {section_name}",
            _work,
            self._fill_inspector,
            error_title="Inspector refresh failed",
            inline=not self._uses_rpc(),
        )

    def _fill_inspector(self, result) -> None:
        section_name, rows, functions, error = result
        if self._inspector_section != section_name:
            if self._inspector_section is not None:
                self._populate_inspector(self._inspector_section)
            return
        self._clear_form()
        self._clear_function_buttons()
        if error is not None:
            self.inspector_status.setText(str(error))
            return
        cached_status = self.adapter._last_status or {}
        status = cached_status.get("components", {}).get(section_name, {})
        self.inspector_status.setText(
            f"state={status.get('state', '-')}  mode={status.get('mode', '-')}  restart={status.get('restart_policy', '-')}"
        )
        for row in rows:
            text = format_parameter_value(row["value"])
            editor = QLineEdit(text)
            editor.setToolTip(row["description"])
            self.form_layout.addRow(f"{row['name']} ({row['type']})", editor)
            self._field_inputs[row["name"]] = editor
            self._field_texts[row["name"]] = text

        self.functions_empty_state.setVisible(not functions)
        self.inspector_tabs.setTabEnabled(0, True)
        if functions:
            self.inspector_tabs.setTabEnabled(1, True)
            for function in functions:
                button = QPushButton(function["name"])
                button.setToolTip(function["description"])
                available = bool(function["enabled"])
                button.setEnabled(
                    available
                    and not self.build_mode
                    and self._SYSTEM not in self._tasks
                    and self._FUNCTION not in self._tasks
                )
                button.clicked.connect(
                    lambda _checked=False, name=function["name"], section=section_name: (
                        self._run_component_function(section, name)
                    )
                )
                self.functions_layout.addWidget(button)
                self._function_buttons.append((button, available))
        else:
            self.inspector_tabs.setTabEnabled(1, False)
            if self.inspector_tabs.currentIndex() == 1:
                self.inspector_tabs.setCurrentIndex(0)

    def _refresh_selected_component(self) -> None:
        if self.selected_section:
            self._run_system_action(
                "Checking the components",
                self.adapter.refresh,
                "Status refreshed",
                error_title="Inspector refresh failed",
            )

    def _edited_fields(self) -> dict[str, str]:
        return {
            name: editor.text()
            for name, editor in self._field_inputs.items()
            if editor.text() != self._field_texts[name]
        }

    def _apply_selected_component(self) -> None:
        if not self.selected_section:
            return
        edited = self._edited_fields()
        if not edited:
            self.statusBar().showMessage("No changes to apply", 3000)
            return
        section_name = self.selected_section

        def _done(_result):
            self.statusBar().showMessage(f"Updated {section_name}", 3000)
            if self.selected_section == section_name:
                self._populate_inspector(section_name)
            self.refresh_view()

        self._run_in_background(
            self._SYSTEM,
            f"Updating {section_name}",
            lambda: self.adapter.set_parameters(section_name, edited),
            _done,
            error_title="Parameter update failed",
            inline=not self._uses_rpc(),
        )

    def _run_component_function(self, section_name: str, function_name: str) -> None:
        if self.build_mode:
            self.statusBar().showMessage("Disable build mode to run component functions", 3000)
            return
        if self._SYSTEM in self._tasks:
            self.statusBar().showMessage(f"Still busy: {self._tasks[self._SYSTEM]}", 3000)
            return

        def _done(_result):
            self.statusBar().showMessage(f"Ran {section_name}.{function_name}()", 3000)
            self.refresh_view()
            if self.selected_section == section_name:
                self._populate_inspector(section_name)

        if self._FUNCTION not in self._tasks:
            self._function_section = section_name
        self._run_in_background(
            self._FUNCTION,
            f"Running {section_name}.{function_name}()",
            lambda: self.adapter.run_component_function(section_name, function_name),
            _done,
            error_title=f"Function '{function_name}' failed",
            # Plots open matplotlib windows, which need the main thread.
            inline=function_name.startswith("plot") and not self._uses_rpc(),
        )

    def _create_component_with_dialog(
        self,
        *,
        descriptor,
        class_name: str,
        class_file: str | None = None,
        suggested_section: str | None = None,
    ) -> None:
        dialog = ComponentSettingsDialog(
            section_name=suggested_section or descriptor.section_name,
            descriptor=descriptor,
            class_name=class_name,
            class_file=class_file,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        section_name = values["section_name"]
        if not section_name:
            self.statusBar().showMessage("Section name is required", 3000)
            return
        try:
            self.adapter.add_component(
                section_name,
                class_path=values["class_name"],
                component_file=values["class_file"],
                config_overrides=values["fields"],
                input_streams=values["input_streams"],
                output_streams=values["output_streams"],
            )
        except Exception as exc:
            self._show_error("Add component failed", exc)
            return
        self.statusBar().showMessage(f"Added component {section_name}", 3000)
        self.refresh_view()

    def add_standard_component(self) -> None:
        templates = self.adapter.available_component_templates()
        labels = [template["label"] for template in templates]
        choice, ok = QInputDialog.getItem(
            self, "Add Standard Component", "Component type:", labels, 0, False
        )
        if not ok or not choice:
            return
        selected = templates[labels.index(choice)]
        descriptor = next(
            descriptor
            for descriptor in list_component_descriptors()
            if descriptor.section_name == selected["section_name"]
        )
        self._create_component_with_dialog(
            descriptor=descriptor,
            class_name=selected["class_path"],
            suggested_section=selected["section_name"],
        )

    def import_component_class(self) -> None:
        class_path, ok = QInputDialog.getText(
            self, "Import Component Class", "Class path (module.Class):"
        )
        if not ok or not class_path.strip():
            return
        try:
            from pyrtc.gui.manager_adapter import _import_component_class

            imported_class = _import_component_class(class_path.strip())
            descriptor = imported_class.describe() if hasattr(imported_class, "describe") else None
            if descriptor is None:
                from pyrtc.component_descriptors import describe_component_class

                descriptor = describe_component_class(imported_class)
        except Exception as exc:
            self._show_error("Import component failed", exc)
            return
        self._create_component_with_dialog(
            descriptor=descriptor,
            class_name=class_path.strip(),
            suggested_section=descriptor.section_name,
        )

    def import_component_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Import Component From File", "", "Python Files (*.py)"
        )
        if not file_path:
            return
        class_name, ok = QInputDialog.getText(self, "Import Component From File", "Class name:")
        if not ok or not class_name.strip():
            return
        try:
            from pyrtc.gui.manager_adapter import _import_component_class

            imported_class = _import_component_class(class_name.strip(), file_path)
            descriptor = imported_class.describe() if hasattr(imported_class, "describe") else None
            if descriptor is None:
                from pyrtc.component_descriptors import describe_component_class

                descriptor = describe_component_class(imported_class)
        except Exception as exc:
            self._show_error("Import component failed", exc)
            return
        self._create_component_with_dialog(
            descriptor=descriptor,
            class_name=class_name.strip(),
            class_file=file_path,
            suggested_section=descriptor.section_name,
        )

    def remove_selected_component(self) -> None:
        if not self.selected_section:
            self.statusBar().showMessage("Select a component first", 2500)
            return
        try:
            self.adapter.remove_component(self.selected_section)
        except Exception as exc:
            self._show_error("Remove component failed", exc)
            return
        removed = self.selected_section
        self._clear_selection()
        self.statusBar().showMessage(f"Removed {removed}", 3000)
        self.refresh_view()

    def add_connection(self) -> None:
        sections = [
            section
            for section in self.adapter.runtime_sections()
            if section in (self.adapter.config or {})
        ]
        if not sections:
            self.statusBar().showMessage("No components are available", 2500)
            return
        output_component, ok = QInputDialog.getItem(
            self, "Add Connection", "Output component:", sections, 0, False
        )
        if not ok or not output_component:
            return
        input_choices = [section for section in sections if section != output_component]
        if not input_choices:
            self.statusBar().showMessage("No target components are available", 2500)
            return
        input_component, ok = QInputDialog.getItem(
            self, "Add Connection", "Input component:", input_choices, 0, False
        )
        if not ok or not input_component:
            return
        stream_name, ok = QInputDialog.getText(self, "Add Connection", "Shared-memory stream name:")
        if not ok or not stream_name.strip():
            return
        output_role, ok = QInputDialog.getText(self, "Add Connection", "Output stream role:")
        if not ok:
            return
        input_role, ok = QInputDialog.getText(
            self, "Add Connection", "Input stream role:", text=output_role.strip()
        )
        if not ok:
            return
        try:
            self.adapter.add_connection(
                stream_name.strip(),
                output_component=output_component,
                input_components=[input_component],
                output_role=output_role.strip() or None,
                input_role=input_role.strip() or None,
            )
        except Exception as exc:
            self._show_error("Add connection failed", exc)
            return
        self.statusBar().showMessage(f"Added connection {stream_name.strip()}", 3000)
        self.refresh_view()

    def remove_connection(self) -> None:
        names = self.adapter.connection_names()
        if not names:
            self.statusBar().showMessage("No connections are defined", 2500)
            return
        stream_name, ok = QInputDialog.getItem(
            self, "Remove Connection", "Connection:", names, 0, False
        )
        if not ok or not stream_name:
            return
        try:
            self.adapter.remove_connection(stream_name)
        except Exception as exc:
            self._show_error("Remove connection failed", exc)
            return
        self.statusBar().showMessage(f"Removed connection {stream_name}", 3000)
        self.refresh_view()

    def _refresh_logs(self) -> None:
        theme = get_theme(self.theme_name)
        chunks = ['<div style="font-family: Menlo, Consolas, monospace; white-space: pre-wrap;">']
        in_process_logs = self._gui_log_handler.render_html(theme)
        if in_process_logs:
            chunks.append(in_process_logs)
        for log_file in self.adapter.log_files():
            path = Path(log_file)
            if not path.exists():
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception:
                continue
            tail = lines[-30:]
            if tail:
                chunks.append(_build_log_html(tail, theme, title=path.name))
        if len(chunks) == 1:
            chunks.append(
                f'<div><span style="color:{theme.subtext};">No component log files available yet.</span></div>'
            )
        chunks.append("</div>")
        html = "".join(chunks)
        if self._last_log_html != html:
            self._last_log_html = html
            self.log_output.setHtml(html)
            scrollbar = self.log_output.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def _end_running_function(self) -> bool:
        """End a calibration running in a worker thread; return whether none is left.

        Closing the component's streams while the calibration writes to one
        can crash the process, so it must end first. Its next read raises once
        ``alive`` is false.
        """

        thread = self._function_thread
        if thread is None or not thread.is_alive():
            return True
        component = self.adapter.manager.get_component(self._function_section)
        if hasattr(component, "alive"):
            component.alive = False
            thread.join(self._CLOSE_TIMEOUT / 2)
            return not thread.is_alive()
        return True  # a hard-RTC child holds its own streams

    def closeEvent(self, event):
        # Release the running system (threads, stream handles, hard-RTC
        # children) instead of leaving it to process exit. This waits for a
        # running start or stop, which may never return, so not for ever.
        for timer in (self.refresh_timer, self.blink_timer, self.task_timer):
            timer.stop()

        def _close():
            try:
                if self._end_running_function():
                    self.adapter.close()
                else:
                    self.adapter.stop()
            except Exception:
                logger.exception("Failed to close the RTC manager on exit")

        closer = threading.Thread(target=_close, name="pyrtc-gui-close", daemon=True)
        closer.start()
        closer.join(self._CLOSE_TIMEOUT)
        if closer.is_alive():
            logger.error("The RTC manager did not close in %.0f s", self._CLOSE_TIMEOUT)
        try:
            get_logger().removeHandler(self._gui_log_handler)
        except Exception:
            pass
        super().closeEvent(event)

    def _show_error(self, title: str, exc: Exception) -> None:
        logger.error("%s", title, exc_info=exc)
        QMessageBox.critical(self, title, str(exc))
        self.statusBar().showMessage(f"{title}: {exc}", 5000)


def launch_manager_gui(
    *,
    config_path: str | None = None,
    mode: str | None = None,
    theme_name: str = "dark",
    refresh_ms: int = 1000,
) -> int:
    _require_gui_backend()
    app = QApplication.instance() or QApplication([])
    window = ManagerMainWindow(
        config_path=config_path, mode=mode, theme_name=theme_name, refresh_ms=refresh_ms
    )
    window.show()
    return app.exec()
