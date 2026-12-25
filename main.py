import os
import math
import signal
import sqlite3
import sys
import time
from collections import deque


from sqlalchemy import select
from sqlalchemy.orm import (
    Session,
)
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QToolBar,
    QFileDialog,
    QGraphicsView,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsLineItem,
    QGraphicsPolygonItem,
    QGraphicsPathItem,
    QGraphicsTextItem,
    QDockWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QTreeView,
    QAbstractItemView,
    QStyle,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QCheckBox,
    QLabel,
    QMessageBox,
    QProgressBar,
    QInputDialog,
    QDialogButtonBox,
    QFrame,
    QDialog,
    QListWidget,
    QListWidgetItem,
)
from PyQt6.QtGui import (
    QAction,
    QPixmap,
    QImage,
    QPen,
    QBrush,
    QColor,
    QIcon,
    QImageReader,
    QPolygonF,
    QPainterPath,
    QCursor,
    QDesktopServices,
)
from PyQt6.QtCore import (
    Qt,
    QRectF,
    QSize,
    QObject,
    QPointF,
    QModelIndex,
    QAbstractItemModel,
    pyqtSignal,
    QThread,
    QThreadPool,
    QTimer,
    QUrl,
    QEvent,
    QStandardPaths,
)

if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORMTHEME"] = "xdgdesktopportal"

from models import (
    Base,
    Drawing,
    Page,
    LegendEntry,
    Sample,
    Section,
    ProjectState,
    _make_engine,
    _init_project_state,
    _upgrade_project,
)
from imaging import (
    qpixmap_to_bgr,
    bgr_to_qpixmap,
    render_pdf_clip,
)


from project import Project
from tasks import (
    Task,
    Command,
    ExtractLegend,
    SetLegendSample,
    AddLegendEntryFromSample,
    RemoveLegendEntry,
    RemoveSample,
    RenameLegendEntry,
    LoadProject,
    SwitchPage,
    SwitchDrawing,
    RenameDrawing,
    RemoveDrawing,
    TogglePageFinished,
    ImportDrawing,
    RemoveBackground,
    ExportProject,
    AddMarker,
    DeleteMarker,
    AddZone,
    DeleteZone,
    AddSectionNode,
    AddSectionBox,
    RenameSection,
    AssignSection,
    AssignBoxToGroup,
    DeleteSection,
    TaskWorker,
    error_text,
    CountSymbols,
    _box_assignment,
    _section_counts,
    _section_groups,
    _untracked_count,
)
from tiles import (
    PX_PER_PT,
    TILE,
    PREFETCH,
    level_for,
    tile_rect,
    tile_cache,
    PageSource,
    TileSignals,
    TileWorker,
    close_all,
)


class RectGesture:
    cursor = Qt.CursorShape.CrossCursor

    def __init__(self, on_complete):
        self._on_complete = on_complete
        self._anchor: QPointF | None = None
        self._canvas = None

    def activate(self, canvas):
        self._canvas = canvas

    def deactivate(self):
        self._anchor = None
        if self._canvas:
            self._canvas.clear_preview()
        self._canvas = None

    @property
    def is_started(self):
        return self._anchor is not None

    def on_press(self, pos: QPointF):
        self._anchor = pos

    def on_move(self, pos: QPointF):
        if self._anchor is None:
            return
        self._canvas.show_rect_preview(QRectF(self._anchor, pos).normalized())

    def on_release(self, pos: QPointF):
        if self._anchor is None:
            return
        rect = QRectF(self._anchor, pos).normalized()
        self._anchor = None
        self._canvas.clear_preview()
        self._on_complete(rect)


def start_legend_select(controller):
    def on_complete(rect):
        crop = controller.canvas.crop(rect)
        if not crop.isNull():
            controller.dispatch_async(
                ExtractLegend(qpixmap_to_bgr(crop)), "Extracting legend…"
            )
        controller.set_tool(None)

    controller.set_tool(RectGesture(on_complete=on_complete), name="legend_select")


def _entry_color(legend_entry_id: int) -> QColor:
    hue = (legend_entry_id * 0.618033988749895) % 1.0
    return QColor.fromHsvF(hue, 0.9, 0.85)


def _marker_counts(page) -> dict:
    counts = {}
    if page:
        for marker in page.markers:
            counts[marker.legend_entry_id] = counts.get(marker.legend_entry_id, 0) + 1
    return counts


class PolygonGesture:
    cursor = Qt.CursorShape.CrossCursor

    def __init__(self, on_complete):
        self._on_complete = on_complete
        self._points: list[QPointF] = []
        self._canvas = None

    @property
    def is_started(self):
        return len(self._points) > 0

    def activate(self, canvas):
        self._canvas = canvas
        self._points = []

    def deactivate(self):
        if self._canvas:
            self._canvas.clear_polygon_preview()
        self._canvas = None

    def on_press(self, pos: QPointF):
        self._points.append(pos)
        self._canvas.update_polygon_preview(self._points, pos)

    def on_move(self, pos: QPointF):
        if self._points:
            self._canvas.update_polygon_preview(self._points, pos)

    def on_release(self, pos: QPointF):
        pass

    def on_double_click(self, pos: QPointF):
        if self._points:
            self._points.pop()
        if len(self._points) >= 3:
            self._canvas.clear_polygon_preview()
            self._on_complete([[p.x(), p.y()] for p in self._points])

    def on_key_return(self):
        if len(self._points) >= 3:
            self._canvas.clear_polygon_preview()
            self._on_complete([[p.x(), p.y()] for p in self._points])


def _prompt_zone_name(parent) -> str | None:
    name, ok = QInputDialog.getText(parent, "Zone Name", "Name:")
    return name.strip() if ok and name.strip() else None


def start_draw_zone_polygon(controller, parent):
    def on_complete(points):
        page = controller.project.active_page
        if not page:
            return
        name = _prompt_zone_name(parent)
        if name:
            controller.dispatch(AddZone(page, name, points))
        controller.set_tool(None)

    controller.set_tool(
        PolygonGesture(on_complete=on_complete), name="draw_zone_polygon"
    )


def start_draw_zone_rect(controller, parent):
    def on_complete(rect: QRectF):
        page = controller.project.active_page
        if not page:
            return
        name = _prompt_zone_name(parent)
        if name:
            points = [
                [rect.left(), rect.top()],
                [rect.right(), rect.top()],
                [rect.right(), rect.bottom()],
                [rect.left(), rect.bottom()],
            ]
            controller.dispatch(AddZone(page, name, points))
        controller.set_tool(None)

    controller.set_tool(RectGesture(on_complete=on_complete), name="draw_zone_rect")


def _box_group_label(box) -> str:
    building, floor = _box_assignment(box)
    if not building:
        return "Unassigned"
    return f"{building} / {floor}" if floor else building


def edit_section(controller, box, parent_widget):
    dialog = SectionEditDialog(controller, box, parent_widget)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return
    building, floor = dialog.values()
    if building and (building, floor) != _box_assignment(box):
        controller.dispatch(AssignBoxToGroup(box, building, floor))


def start_draw_section(controller, parent):
    def on_complete(rect: QRectF):
        page = controller.project.active_page
        if not page:
            return
        points = [
            [rect.left(), rect.top()],
            [rect.right(), rect.top()],
            [rect.right(), rect.bottom()],
            [rect.left(), rect.bottom()],
        ]
        cmd = AddSectionBox(page, points)
        added = controller.dispatch(cmd)
        controller.set_tool(None)
        if added:
            edit_section(controller, cmd.section, parent)

    controller.set_tool(RectGesture(on_complete=on_complete), name="draw_section")


def start_delete_zone(controller):
    def on_click(pos: QPointF):
        page = controller.project.active_page
        if not page:
            return
        zone_id = controller.canvas.zone_id_at(pos)
        if zone_id is None:
            return
        zone = next((z for z in page.zones if z.id == zone_id), None)
        if zone:
            controller.dispatch(DeleteZone(zone, page))

    controller.set_tool(PointGesture(on_click), name="delete_zone")


class PointGesture:
    cursor = Qt.CursorShape.CrossCursor
    is_started = False

    def __init__(self, on_click):
        self._on_click = on_click

    def activate(self, canvas):
        pass

    def deactivate(self):
        pass

    def on_press(self, pos: QPointF):
        self._on_click(pos)

    def on_move(self, pos: QPointF):
        pass

    def on_release(self, pos: QPointF):
        pass


def start_add_marker(controller):
    def on_click(pos: QPointF):
        page = controller.project.active_page
        entry = controller.project.active_legend_entry
        if page is None or entry is None:
            return
        img = entry.samples[0].image if entry.samples else entry.image
        th, tw = img.shape[:2]
        x = round(pos.x() - tw / 2)
        y = round(pos.y() - th / 2)
        controller.dispatch(AddMarker(entry, page, x, y, tw, th))

    controller.set_tool(PointGesture(on_click), name="add_marker")


def start_delete_marker(controller):
    def on_click(pos: QPointF):
        page = controller.project.active_page
        if page is None:
            return
        marker_id = controller.canvas.marker_id_at(pos)
        if marker_id is None:
            return
        marker = next((m for m in page.markers if m.id == marker_id), None)
        if marker:
            controller.dispatch(DeleteMarker(marker, page))

    controller.set_tool(PointGesture(on_click), name="delete_marker")


def _rect_to_box(rect):
    return (
        round(rect.x()),
        round(rect.y()),
        round(rect.width()),
        round(rect.height()),
    )


def start_set_symbol(controller):
    def on_complete(rect):
        entry = controller.project.active_legend_entry
        if entry is None:
            return
        crop = controller.canvas.crop(rect)
        if not crop.isNull():
            controller.dispatch_async(
                SetLegendSample(
                    entry,
                    qpixmap_to_bgr(crop),
                    _rect_to_box(rect),
                    controller.canvas.bg_on,
                ),
                "Reading symbol…",
            )

    controller.set_tool(RectGesture(on_complete=on_complete), name="set_symbol")


def start_add_legend_entry(controller, parent):
    def on_complete(rect):
        crop = controller.canvas.crop(rect)
        if crop.isNull():
            controller.set_tool(None)
            return
        label, ok = QInputDialog.getText(parent, "New Entry", "Label:")
        if ok and label.strip():
            controller.dispatch_async(
                AddLegendEntryFromSample(
                    label.strip(),
                    qpixmap_to_bgr(crop),
                    _rect_to_box(rect),
                    controller.canvas.bg_on,
                ),
                "Reading symbol…",
            )
        controller.set_tool(None)

    controller.set_tool(RectGesture(on_complete=on_complete), name="add_legend_entry")


class AppController(QObject):
    task_started = pyqtSignal(str)
    task_finished = pyqtSignal()
    task_failed = pyqtSignal(str, str)
    tool_changed = pyqtSignal(object)

    def __init__(self, project: Project, session: Session | None = None):
        super().__init__()
        self._project = project
        self._session = session
        self._engine = None
        self._canvas = None
        self._thread: QThread | None = None
        self._worker: QObject | None = None
        self._active_tool_name: str | None = None
        project.active_drawing_changed.connect(self._on_active_drawing_changed)

    @property
    def project(self) -> Project:
        return self._project

    @property
    def canvas(self):
        return self._canvas

    def set_canvas(self, canvas):
        self._canvas = canvas

    def set_session(self, session: Session, engine):
        self._session = session
        self._engine = engine

    @property
    def active_tool_name(self) -> str | None:
        return self._active_tool_name

    def set_tool(self, tool, name=None):
        self._canvas.set_tool(tool)
        self._active_tool_name = name
        self.tool_changed.emit(name)

    def _run(self, step, failure: str):
        project = self._project
        page = project.active_page
        drawing = project.active_drawing
        entry = project.active_legend_entry
        loaded = list(self._session.identity_map.values())
        try:
            result = step()
            self._session.commit()
            return True, result
        except Exception as e:
            self._recover(page, drawing, entry)
            self.task_failed.emit(failure, error_text(e))
            return False, None
        finally:
            loaded.clear()

    def _recover(self, page, drawing, entry):
        project, session = self._project, self._session
        session.rollback()
        session.expire_all()
        project.drawings[:] = session.scalars(select(Drawing))
        project.legend_entries[:] = session.scalars(select(LegendEntry))
        project.sections[:] = session.scalars(select(Section))
        project.notify_legend_reset()
        project.active_legend_entry = entry if entry in project.legend_entries else None
        if drawing not in project.drawings:
            drawing = None
        if project.active_drawing is not drawing:
            project.active_drawing = drawing
        if page is not None and page not in session:
            page = None
        if project.active_page is not page:
            project.active_page = page
        project.notify_drawings_changed()
        project.notify_markers_changed()
        project.notify_zones_changed()
        project.notify_sections_changed()

    def dispatch(self, task: Task) -> bool:
        page = self._project.active_page

        def step():
            if hasattr(task, "pre_notify"):
                task.pre_notify(self._project)
            task.execute(self._project, self._session)

        ok, _ = self._run(step, task.failure)
        if not ok:
            return False
        if isinstance(task, Command) and page:
            page.undo_stack.append(task)
            page.redo_stack.clear()
        if hasattr(task, "notify"):
            task.notify(self._project)
        return True

    def dispatch_async(self, task, label):
        if self._thread is not None:
            return
        failure = f"{label.rstrip('…')} failed."
        ok, payload = self._run(
            lambda: task.prepare(self._project, self._session), failure
        )
        if not ok:
            return
        worker = TaskWorker(task, payload, self._engine)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._on_async_done(task, worker, failure))
        self._thread = thread
        self._worker = worker
        self.task_started.emit(label)
        thread.start()

    def _on_async_done(self, task, worker, failure):
        if worker.error is not None:
            self.task_failed.emit(failure, worker.error)
        else:
            _, follow_up = self._run(
                lambda: task.apply(self._project, self._session, worker.result),
                failure,
            )
            if isinstance(follow_up, Command):
                self.dispatch(follow_up)
        worker.deleteLater()
        self._thread = None
        self._worker = None
        self.task_finished.emit()

    @property
    def task_state(self):
        return self._worker.state if self._worker else None

    def undo(self):
        page = self._project.active_page
        if page and page.undo_stack:
            cmd = page.undo_stack.pop()
            ok, _ = self._run(
                lambda: cmd.undo(self._project, self._session),
                "That step couldn't be undone, so it was skipped.",
            )
            if not ok:
                return
            page.redo_stack.append(cmd)
            if hasattr(cmd, "undo_notify"):
                cmd.undo_notify(self._project)
            else:
                cmd.notify(self._project)

    def redo(self):
        page = self._project.active_page
        if page and page.redo_stack:
            cmd = page.redo_stack.pop()
            ok, _ = self._run(
                lambda: cmd.execute(self._project, self._session),
                "That step couldn't be redone, so it was skipped.",
            )
            if not ok:
                return
            page.undo_stack.append(cmd)
            cmd.notify(self._project)

    def cancel_tool(self):
        self.set_tool(None)

    def shutdown(self):
        QThreadPool.globalInstance().waitForDone(2000)
        close_all()
        if self._session:
            self._session.commit()
            self._session.close()
        if self._engine:
            self._engine.dispose()

    def _on_active_drawing_changed(self):
        if not self._session or not self._project.active_drawing:
            return
        state = self._session.scalar(select(ProjectState))
        if state:
            state.last_opened_drawing_id = self._project.active_drawing.id


class PDFViewer(QGraphicsView):
    escape_pressed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._scene = QGraphicsScene()
        self.setScene(self._scene)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._source: PageSource | None = None
        self._page = None
        self._bg_on = False
        self._base = QImage()
        self._inflight: set = set()
        self._req_level = None
        self._pending = None
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(400)
        self._settle_timer.timeout.connect(self._on_settle)
        self._tile_signals = TileSignals()
        self._tile_signals.done.connect(self._tile_ready)
        self._rect_item: QGraphicsRectItem | None = None
        self._overlay_items: list[QGraphicsRectItem] = []
        self._markers: list = []
        self._focused_ids: set[int] = set()
        self._zone_items: list = []
        self._section_items: list = []
        self._poly_preview_items: list = []
        self._template_flash_items: list = []
        self._pan_last = None
        self._active_tool = None
        self._preview_item: QGraphicsPixmapItem | None = None
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

    def set_tool(self, tool):
        if self._active_tool:
            self._active_tool.deactivate()
        self._active_tool = tool
        if tool:
            tool.activate(self)
        self._reset_cursor()

    def _reset_cursor(self):
        if self._active_tool is None:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self._active_tool.cursor is not None:
            self.setCursor(self._active_tool.cursor)
        else:
            self.unsetCursor()

    def _begin_pan(self, pos):
        self._pan_last = pos
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _pan_held(self, event):
        buttons = event.buttons()
        return bool(buttons & Qt.MouseButton.MiddleButton) or (
            bool(buttons & Qt.MouseButton.LeftButton) and self._active_tool is None
        )

    @property
    def bg_on(self) -> bool:
        return self._bg_on

    def show_page(self, page, bg_on: bool = False):
        self._bg_on = bg_on
        self.load_source(page)
        self.set_markers(page.markers)
        self.set_zones(page.zones)
        self.set_sections(page.sections)

    def load_source(self, page):
        self._scene.clear()
        self._rect_item = None
        self._overlay_items = []
        self._zone_items = []
        self._section_items = []
        self._poly_preview_items = []
        self._template_flash_items = []
        self._preview_item = None
        self._page = page
        self._build_source(page)
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.viewport().update()

    def clear(self):
        self._scene.clear()
        self._rect_item = None
        self._overlay_items = []
        self._zone_items = []
        self._section_items = []
        self._poly_preview_items = []
        self._template_flash_items = []
        self._preview_item = None
        self._page = None
        self._source = None
        self._inflight = set()
        self._req_level = None
        self._pending = None
        self._settle_timer.stop()
        self._base = QImage()
        self._scene.setSceneRect(0, 0, 0, 0)
        self.viewport().update()

    def flash_template(self, inside, edge):
        self._clear_template_flash()
        for segs, color in ((edge, QColor(220, 60, 60)), (inside, QColor(40, 200, 90))):
            pen = QPen(color)
            pen.setWidth(3)
            pen.setCosmetic(True)
            for s in segs:
                hx = math.cos(s.angle) * s.length / 2
                hy = math.sin(s.angle) * s.length / 2
                item = QGraphicsLineItem(
                    (s.mid_x - hx) * PX_PER_PT,
                    (s.mid_y - hy) * PX_PER_PT,
                    (s.mid_x + hx) * PX_PER_PT,
                    (s.mid_y + hy) * PX_PER_PT,
                )
                item.setPen(pen)
                item.setZValue(1000)
                self._scene.addItem(item)
                self._template_flash_items.append(item)
        self.viewport().update()

    def _clear_template_flash(self):
        for item in self._template_flash_items:
            self._scene.removeItem(item)
        self._template_flash_items = []

    def _build_source(self, page):
        drawing = page.drawing
        if self._bg_on and drawing.pdf_nobg_data is not None:
            pdf_bytes, bg_on = drawing.pdf_nobg_data, True
            preview = page.preview_nobg_data or page.preview_data
        else:
            pdf_bytes, bg_on = drawing.pdf_data, False
            preview = page.preview_data
        self._inflight = set()
        self._req_level = None
        self._pending = None
        self._settle_timer.stop()
        self._base = QImage()
        self._base.loadFromData(preview)
        self._source = PageSource(
            page.id, drawing.id, page.page_index, pdf_bytes, bg_on
        )
        self._scene.setSceneRect(0, 0, self._source.scene_w, self._source.scene_h)

    def set_bg(self, on):
        self._bg_on = on
        if self._page is not None:
            self._build_source(self._page)
            self.viewport().update()

    def drawBackground(self, painter, rect):
        src = self._source
        if src is None:
            return
        if not self._base.isNull():
            painter.drawImage(QRectF(0, 0, src.scene_w, src.scene_h), self._base)
        level = level_for(self.transform().m11() * PX_PER_PT)
        c0, c1, r0, r1 = self._visible_range(src, level, PREFETCH)
        any_missing = False
        for col in range(c0, c1 + 1):
            for row in range(r0, r1 + 1):
                key = (src.page_id, src.bg_on, level, col, row)
                img = tile_cache.get(key)
                if img is not None:
                    painter.drawImage(
                        tile_rect(src.page_w, src.page_h, level, col, row), img
                    )
                else:
                    any_missing = True
                    self._blit_ancestor(painter, src, level, col, row)
        if not any_missing:
            return
        if level == self._req_level:
            self._request_missing(src, level)
        else:
            self._pending = (src, level)
            self._settle_timer.start()

    def _request_missing(self, src, level):
        self._req_level = level
        c0, c1, r0, r1 = self._visible_range(src, level, PREFETCH)
        for col in range(c0, c1 + 1):
            for row in range(r0, r1 + 1):
                key = (src.page_id, src.bg_on, level, col, row)
                if tile_cache.get(key) is None:
                    self._request(src, key)

    def _on_settle(self):
        if self._pending is None or self._source is None:
            return
        src, level = self._pending
        self._pending = None
        cur = level_for(self.transform().m11() * PX_PER_PT)
        if level != cur:
            return
        self._request_missing(src, level)

    def _visible_range(self, src, level, prefetch):
        tp = TILE / level
        ncols = math.ceil(src.page_w / tp)
        nrows = math.ceil(src.page_h / tp)
        visible = self.mapToScene(self.viewport().rect()).boundingRect()
        c0 = max(0, int(visible.left() / PX_PER_PT / tp) - prefetch)
        c1 = min(ncols - 1, int(visible.right() / PX_PER_PT / tp) + prefetch)
        r0 = max(0, int(visible.top() / PX_PER_PT / tp) - prefetch)
        r1 = min(nrows - 1, int(visible.bottom() / PX_PER_PT / tp) + prefetch)
        return c0, c1, r0, r1

    def _blit_ancestor(self, painter, src, level, col, row):
        target = tile_rect(src.page_w, src.page_h, level, col, row)
        lv = level / 2
        while lv >= 1:
            step = int(level / lv)
            acol, arow = col // step, row // step
            img = tile_cache.get((src.page_id, src.bg_on, lv, acol, arow))
            if img is not None:
                painter.save()
                painter.setClipRect(target, Qt.ClipOperation.IntersectClip)
                painter.drawImage(
                    tile_rect(src.page_w, src.page_h, lv, acol, arow), img
                )
                painter.restore()
                return
            lv /= 2

    def _request(self, source, key):
        if key in self._inflight:
            return
        self._inflight.add(key)
        QThreadPool.globalInstance().start(TileWorker(source, key, self._tile_signals))

    def _tile_ready(self, key, img):
        self._inflight.discard(key)
        if not img.isNull():
            tile_cache.put(key, img)
        self.viewport().update()

    def set_markers(self, markers: list):
        self._markers = markers
        self._draw_markers()

    def set_focused_ids(self, ids):
        self._focused_ids = set(ids)
        self._draw_markers()

    def _marker_style(self, marker):
        if not self._focused_ids or marker.legend_entry_id in self._focused_ids:
            return _entry_color(marker.legend_entry_id), 1.0
        return QColor(150, 150, 150), 0.35

    def _draw_markers(self):
        for item in self._overlay_items:
            self._scene.removeItem(item)
        self._overlay_items = []
        for marker in self._markers:
            color, opacity = self._marker_style(marker)
            pen = QPen(color)
            pen.setWidth(3)
            pen.setCosmetic(True)
            item = QGraphicsRectItem(QRectF(marker.x, marker.y, marker.w, marker.h))
            if marker.angle:
                item.setTransformOriginPoint(
                    marker.x + marker.w / 2, marker.y + marker.h / 2
                )
                item.setRotation(marker.angle)
            item.setPen(pen)
            item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            item.setOpacity(opacity)
            item.setData(0, marker.id)
            self._scene.addItem(item)
            self._overlay_items.append(item)

    def set_zones(self, zones: list):
        for item in self._zone_items:
            self._scene.removeItem(item)
        self._zone_items = []
        color = QColor(80, 200, 120)
        pen = QPen(color)
        pen.setWidth(3)
        pen.setCosmetic(True)
        fill = QColor(color)
        fill.setAlpha(25)
        for zone in zones:
            poly = QPolygonF([QPointF(p[0], p[1]) for p in zone.points])
            item = QGraphicsPolygonItem(poly)
            item.setPen(pen)
            item.setBrush(fill)
            item.setData(0, zone.id)
            self._scene.addItem(item)
            self._zone_items.append(item)
            cx = sum(p[0] for p in zone.points) / len(zone.points)
            cy = sum(p[1] for p in zone.points) / len(zone.points)
            label = QGraphicsTextItem(zone.name)
            label.setDefaultTextColor(color)
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            label.setPos(cx, cy)
            self._scene.addItem(label)
            self._zone_items.append(label)

    def set_sections(self, sections: list):
        for item in self._section_items:
            self._scene.removeItem(item)
        self._section_items = []
        color = QColor(70, 110, 240)
        pen = QPen(color)
        pen.setWidth(3)
        pen.setCosmetic(True)
        for section in sections:
            pts = section.points
            if not pts:
                continue
            poly = QPolygonF([QPointF(p[0], p[1]) for p in pts])
            item = QGraphicsPolygonItem(poly)
            item.setPen(pen)
            item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            item.setData(0, section.id)
            self._scene.addItem(item)
            self._section_items.append(item)
            x = min(p[0] for p in pts)
            y = min(p[1] for p in pts)
            chip = QGraphicsTextItem(_box_group_label(section))
            chip.setDefaultTextColor(color)
            chip.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            chip.setPos(x, y)
            self._scene.addItem(chip)
            self._section_items.append(chip)

    def zone_id_at(self, pos: QPointF) -> int | None:
        zones = set(self._zone_items)
        for item in self._scene.items(pos):
            if item in zones and item.data(0) is not None:
                return item.data(0)
        return None

    def update_polygon_preview(self, points: list[QPointF], cursor: QPointF):
        for item in self._poly_preview_items:
            self._scene.removeItem(item)
        self._poly_preview_items = []
        pen = QPen(QColor(255, 160, 0))
        pen.setWidth(2)
        pen.setCosmetic(True)
        pen.setStyle(Qt.PenStyle.DashLine)
        for i in range(len(points) - 1):
            path = QPainterPath()
            path.moveTo(points[i])
            path.lineTo(points[i + 1])
            item = QGraphicsPathItem(path)
            item.setPen(pen)
            self._scene.addItem(item)
            self._poly_preview_items.append(item)
        if points:
            path = QPainterPath()
            path.moveTo(points[-1])
            path.lineTo(cursor)
            item = QGraphicsPathItem(path)
            item.setPen(pen)
            self._scene.addItem(item)
            self._poly_preview_items.append(item)

    def clear_polygon_preview(self):
        for item in self._poly_preview_items:
            self._scene.removeItem(item)
        self._poly_preview_items = []

    def marker_id_at(self, pos: QPointF) -> int | None:
        overlay = set(self._overlay_items)
        for item in self._scene.items(pos):
            if item in overlay and item.data(0) is not None:
                return item.data(0)
        return None

    def crop(self, rect: QRectF) -> QPixmap:
        src = self._source
        if src is None:
            return QPixmap()
        r = rect.normalized()
        if r.width() < 1 or r.height() < 1:
            return QPixmap()
        return render_pdf_clip(
            src.pdf_bytes,
            src.page_index,
            r.left() / PX_PER_PT,
            r.top() / PX_PER_PT,
            r.right() / PX_PER_PT,
            r.bottom() / PX_PER_PT,
        )

    def show_rect_preview(self, rect: QRectF):
        if self._rect_item is None:
            pen = QPen(QColor(0, 120, 255))
            pen.setWidth(2)
            pen.setStyle(Qt.PenStyle.DashLine)
            self._rect_item = QGraphicsRectItem()
            self._rect_item.setPen(pen)
            self._rect_item.setBrush(QColor(0, 120, 255, 30))
            self._scene.addItem(self._rect_item)
        self._rect_item.setRect(rect)

    def clear_preview(self):
        if self._rect_item:
            self._scene.removeItem(self._rect_item)
            self._rect_item = None

    def show_ghost(self, pixmap: QPixmap | None):
        if pixmap is None or pixmap.isNull():
            self.clear_cursor_preview()
            return
        item = QGraphicsPixmapItem(pixmap)
        item.setOffset(-pixmap.width() / 2, -pixmap.height() / 2)
        item.setOpacity(0.5)
        self._set_preview(item)

    def show_badge(self, pixmap: QPixmap | None):
        if pixmap is None or pixmap.isNull():
            self.clear_cursor_preview()
            return
        pixmap = pixmap.scaled(
            56,
            56,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        item = QGraphicsPixmapItem(pixmap)
        item.setFlag(
            QGraphicsPixmapItem.GraphicsItemFlag.ItemIgnoresTransformations, True
        )
        item.setOffset(16, 16)
        item.setOpacity(0.9)
        self._set_preview(item)

    def _set_preview(self, item: QGraphicsPixmapItem):
        self.clear_cursor_preview()
        item.setZValue(1000)
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._scene.addItem(item)
        self._preview_item = item
        self._move_cursor_preview(self.mapToScene(self.mapFromGlobal(QCursor.pos())))

    def clear_cursor_preview(self):
        if self._preview_item is not None:
            self._scene.removeItem(self._preview_item)
            self._preview_item = None

    def _move_cursor_preview(self, scene_pos: QPointF):
        if self._preview_item is not None:
            self._preview_item.setPos(scene_pos)

    def zoom(self, delta: int):
        factor = 1.15 if delta > 0 else 1 / 1.15
        self.scale(factor, factor)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.escape_pressed.emit()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._active_tool and hasattr(self._active_tool, "on_key_return"):
                self._active_tool.on_key_return()
        else:
            super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._active_tool:
            if hasattr(self._active_tool, "on_double_click"):
                self._active_tool.on_double_click(self.mapToScene(event.pos()))
        else:
            super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if self._template_flash_items:
            self._clear_template_flash()
        if event.button() == Qt.MouseButton.MiddleButton:
            if not (self._active_tool and self._active_tool.is_started):
                self._begin_pan(event.pos())
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self._active_tool:
                self._active_tool.on_press(self.mapToScene(event.pos()))
            else:
                self._begin_pan(event.pos())
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan_last is not None:
            if self._pan_held(event):
                delta = event.pos() - self._pan_last
                self._pan_last = event.pos()
                self.horizontalScrollBar().setValue(
                    self.horizontalScrollBar().value() - delta.x()
                )
                self.verticalScrollBar().setValue(
                    self.verticalScrollBar().value() - delta.y()
                )
                return
            self._pan_last = None
            self._reset_cursor()
        if self._active_tool:
            self._active_tool.on_move(self.mapToScene(event.pos()))
        if self._preview_item is not None:
            self._move_cursor_preview(self.mapToScene(event.pos()))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pan_last is not None:
            if not self._pan_held(event):
                self._pan_last = None
                self._reset_cursor()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._active_tool:
            self._active_tool.on_release(self.mapToScene(event.pos()))
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        self.zoom(event.angleDelta().y())
        if self._preview_item is not None:
            self._move_cursor_preview(self.mapToScene(event.position().toPoint()))


class DrawingsPanel(QDockWidget):
    def __init__(self, controller: "AppController"):
        super().__init__("Drawings")
        self._controller = controller
        self._project = controller.project
        self._tree = QTreeWidget()
        self._tree.setHeaderHidden(True)
        self._tree.itemClicked.connect(self._on_click)
        self._tree.itemChanged.connect(self._on_item_changed)
        self._warn_icon = self.style().standardIcon(
            QStyle.StandardPixmap.SP_MessageBoxWarning
        )

        self._remove_btn = QPushButton("Remove")
        self._rename_btn = QPushButton("Rename")
        self._remove_btn.clicked.connect(self._on_remove)
        self._rename_btn.clicked.connect(self._on_rename)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self._remove_btn)
        btn_row.addWidget(self._rename_btn)
        layout = QVBoxLayout()
        layout.addWidget(self._tree)
        layout.addLayout(btn_row)
        container = QWidget()
        container.setLayout(layout)
        self.setWidget(container)

        self._project.drawings_changed.connect(self._rebuild)
        self._project.active_page_changed.connect(self._rebuild)
        self._project.sections_changed.connect(self._rebuild)
        self._project.markers_changed.connect(self._rebuild)
        self._project.pages_changed.connect(self._rebuild)
        self._rebuild()

    def _add_boxes(self, parent_item, page):
        for box in page.sections:
            b_item = QTreeWidgetItem([f"▸ {_box_group_label(box)}"])
            b_item.setData(0, Qt.ItemDataRole.UserRole, box)
            parent_item.addChild(b_item)

    def _mark_page(self, item, page):
        item.setData(0, Qt.ItemDataRole.UserRole + 1, page)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(
            0,
            Qt.CheckState.Checked if page.finished_at else Qt.CheckState.Unchecked,
        )
        untracked = _untracked_count(page)
        if untracked:
            item.setIcon(0, self._warn_icon)
            item.setToolTip(0, f"{untracked} markers outside every area")

    def _rebuild(self):
        self._tree.blockSignals(True)
        self._tree.clear()
        active_page = self._project.active_page
        for drawing in self._project.drawings:
            d_item = QTreeWidgetItem([drawing.name])
            d_item.setData(0, Qt.ItemDataRole.UserRole, drawing)
            if len(drawing.pages) > 1:
                for page in drawing.pages:
                    p_item = QTreeWidgetItem([f"Page {page.page_index + 1}"])
                    p_item.setData(0, Qt.ItemDataRole.UserRole, page)
                    self._mark_page(p_item, page)
                    self._add_boxes(p_item, page)
                    d_item.addChild(p_item)
                self._tree.addTopLevelItem(d_item)
                d_item.setExpanded(True)
                for i in range(d_item.childCount()):
                    p_item = d_item.child(i)
                    p_item.setExpanded(True)
                    if p_item.data(0, Qt.ItemDataRole.UserRole) is active_page:
                        self._tree.setCurrentItem(p_item)
            else:
                if drawing.pages:
                    self._mark_page(d_item, drawing.pages[0])
                    self._add_boxes(d_item, drawing.pages[0])
                self._tree.addTopLevelItem(d_item)
                d_item.setExpanded(True)
                if drawing.pages and drawing.pages[0] is active_page:
                    self._tree.setCurrentItem(d_item)
        self._tree.blockSignals(False)

    def _on_item_changed(self, item, _column):
        page = item.data(0, Qt.ItemDataRole.UserRole + 1)
        if page is None:
            return
        want_finished = item.checkState(0) == Qt.CheckState.Checked
        if want_finished != (page.finished_at is not None):
            self._controller.dispatch(TogglePageFinished(page))

    def _on_click(self, item, _column):
        if item is None:
            return
        obj = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(obj, Section):
            if obj.page is not None:
                self._controller.dispatch(SwitchPage(obj.page))
        elif isinstance(obj, Page):
            self._controller.dispatch(SwitchPage(obj))
        elif isinstance(obj, Drawing):
            self._controller.dispatch(SwitchDrawing(obj))

    def _selected_drawing(self) -> "Drawing | None":
        item = self._tree.currentItem()
        if item is None:
            return None
        obj = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(obj, Section):
            return obj.page.drawing if obj.page is not None else None
        if isinstance(obj, Page):
            return obj.drawing
        if isinstance(obj, Drawing):
            return obj
        return None

    def _on_rename(self):
        drawing = self._selected_drawing()
        if drawing is None:
            return
        name, ok = QInputDialog.getText(
            self, "Rename Drawing", "Name:", text=drawing.name
        )
        if ok and name:
            self._controller.dispatch(RenameDrawing(drawing, name))

    def _on_remove(self):
        drawing = self._selected_drawing()
        if drawing is None:
            return
        if (
            QMessageBox.question(
                self,
                "Remove Drawing",
                f"Remove “{drawing.name}” and all its pages, counts, and sections?"
                "\n\nThis cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self._controller.dispatch(RemoveDrawing(drawing))


class LegendModel(QAbstractItemModel):
    focus_changed = pyqtSignal()

    def __init__(self, project: "Project"):
        super().__init__()
        self._project = project
        self._soloed: set[int] = set()
        self._removing = False
        project.legend_reset.connect(self._on_reset)
        project.legend_entry_inserted.connect(self._on_entry_inserted)
        project.legend_entry_about_to_be_removed.connect(
            self._on_entry_about_to_be_removed
        )
        project.legend_entry_removed.connect(self._on_entry_removed)
        project.legend_sample_inserted.connect(self._on_sample_inserted)
        project.legend_sample_about_to_be_removed.connect(
            self._on_sample_about_to_be_removed
        )
        project.legend_sample_removed.connect(self._on_sample_removed)
        project.legend_entry_renamed.connect(self._on_entry_renamed)
        project.markers_changed.connect(self._on_markers_changed)
        project.active_page_changed.connect(self._on_markers_changed)

    def soloed_ids(self) -> set[int]:
        return set(self._soloed)

    def toggle_solo(self, entry):
        if entry is None or entry.id is None:
            return
        if entry.id in self._soloed:
            self._soloed.discard(entry.id)
        else:
            self._soloed.add(entry.id)
        row = self._project.legend_entries.index(entry)
        idx = self.index(row, 0)
        self.dataChanged.emit(idx, idx, [Qt.ItemDataRole.CheckStateRole])
        self.focus_changed.emit()

    def _on_reset(self):
        if self._removing:
            self._removing = False
            self.endRemoveRows()
        self.beginResetModel()
        self._soloed.clear()
        self.endResetModel()
        self.focus_changed.emit()

    def _on_entry_inserted(self, row):
        self.beginInsertRows(QModelIndex(), row, row)
        self.endInsertRows()

    def _on_entry_about_to_be_removed(self, row):
        entry = self._project.legend_entries[row]
        self._removed_solo = entry.id in self._soloed
        self._soloed.discard(entry.id)
        self._removing = True
        self.beginRemoveRows(QModelIndex(), row, row)

    def _on_entry_removed(self):
        self._removing = False
        self.endRemoveRows()
        if getattr(self, "_removed_solo", False):
            self.focus_changed.emit()
        self._removed_solo = False

    def _on_sample_inserted(self, entry, row):
        parent = self.index(self._project.legend_entries.index(entry), 0)
        self.beginInsertRows(parent, row, row)
        self.endInsertRows()

    def _on_sample_about_to_be_removed(self, entry, row):
        parent = self.index(self._project.legend_entries.index(entry), 0)
        self._removing = True
        self.beginRemoveRows(parent, row, row)

    def _on_sample_removed(self):
        self._removing = False
        self.endRemoveRows()

    def _on_entry_renamed(self, entry):
        idx = self.index(self._project.legend_entries.index(entry), 0)
        self.dataChanged.emit(idx, idx, [Qt.ItemDataRole.DisplayRole])

    def _on_markers_changed(self):
        entries = self._project.legend_entries
        if entries:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(entries) - 1, 0),
                [Qt.ItemDataRole.DisplayRole],
            )

    def index(self, row, col, parent=QModelIndex()):
        if not self.hasIndex(row, col, parent):
            return QModelIndex()
        if not parent.isValid():
            return self.createIndex(row, col, self._project.legend_entries[row])
        entry = parent.internalPointer()
        return self.createIndex(row, col, entry.samples[row])

    def parent(self, index):
        if not index.isValid():
            return QModelIndex()
        obj = index.internalPointer()
        if isinstance(obj, LegendEntry):
            return QModelIndex()
        entry = obj.legend_entry
        row = self._project.legend_entries.index(entry)
        return self.createIndex(row, 0, entry)

    def rowCount(self, parent=QModelIndex()):
        if not parent.isValid():
            return len(self._project.legend_entries)
        obj = parent.internalPointer()
        if isinstance(obj, LegendEntry):
            return len(obj.samples)
        return 0

    def columnCount(self, parent=QModelIndex()):
        return 1

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        obj = index.internalPointer()
        if role == Qt.ItemDataRole.DisplayRole:
            if isinstance(obj, LegendEntry):
                count = _marker_counts(self._project.active_page).get(obj.id, 0)
                return f"{obj.label}  ({count})"
            if isinstance(obj, Sample):
                i = obj.legend_entry.samples.index(obj)
                return f"Sample {i + 1}"
        if role == Qt.ItemDataRole.DecorationRole:
            if isinstance(obj, LegendEntry) and obj.pixmap:
                return QIcon(obj.pixmap)
            if isinstance(obj, Sample) and obj.pixmap:
                return QIcon(obj.pixmap)
        if role == Qt.ItemDataRole.CheckStateRole and isinstance(obj, LegendEntry):
            return (
                Qt.CheckState.Checked
                if obj.id in self._soloed
                else Qt.CheckState.Unchecked
            )
        if role == Qt.ItemDataRole.UserRole:
            return obj
        return None

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role == Qt.ItemDataRole.CheckStateRole and index.isValid():
            obj = index.internalPointer()
            if isinstance(obj, LegendEntry):
                self.toggle_solo(obj)
                return True
        return False

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if isinstance(index.internalPointer(), LegendEntry):
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags


class LegendPanel(QDockWidget):
    ICON_SIZE = 80

    def __init__(self, controller: "AppController"):
        super().__init__("Legend")
        self._controller = controller
        self._project = controller.project

        self._model = LegendModel(self._project)

        self._tree = QTreeView()
        self._tree.setHeaderHidden(True)
        self._tree.setIconSize(QSize(self.ICON_SIZE, self.ICON_SIZE))
        self._tree.setWordWrap(True)
        font = self._tree.font()
        font.setPointSize(11)
        self._tree.setFont(font)
        self._tree.setModel(self._model)
        self._tree.selectionModel().currentChanged.connect(self._on_selection_changed)
        self._project.active_legend_entry_changed.connect(self._sync_selection)

        self._remove_btn = QPushButton("Remove")
        self._rename_btn = QPushButton("Rename")
        self._remove_btn.clicked.connect(self._on_remove)
        self._rename_btn.clicked.connect(self._on_rename)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self._remove_btn)
        btn_row.addWidget(self._rename_btn)

        layout = QVBoxLayout()
        layout.addWidget(self._tree)
        layout.addLayout(btn_row)

        container = QWidget()
        container.setLayout(layout)
        self.setWidget(container)

    @property
    def model(self) -> LegendModel:
        return self._model

    def selected_entry(self) -> "LegendEntry | None":
        index = self._tree.currentIndex()
        if not index.isValid():
            return None
        obj = index.data(Qt.ItemDataRole.UserRole)
        if isinstance(obj, LegendEntry):
            return obj
        if isinstance(obj, Sample):
            return index.parent().data(Qt.ItemDataRole.UserRole)
        return None

    def _selected_obj(self):
        index = self._tree.currentIndex()
        return index.data(Qt.ItemDataRole.UserRole) if index.isValid() else None

    def _on_selection_changed(self):
        self._project.active_legend_entry = self.selected_entry()

    def _sync_selection(self):
        entry = self._project.active_legend_entry
        if entry is None or entry is self.selected_entry():
            return
        row = self._project.legend_entries.index(entry)
        self._tree.setCurrentIndex(self._model.index(row, 0))

    def _on_remove(self):
        obj = self._selected_obj()
        if isinstance(obj, LegendEntry):
            count = len(obj.markers)
            msg = f"Remove legend entry “{obj.label}”?"
            if count:
                msg += f"\n\nThis also deletes its {count} placed marker(s). This cannot be undone."
            else:
                msg += "\n\nThis cannot be undone."
            if (
                QMessageBox.question(
                    self,
                    "Remove Legend Entry",
                    msg,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
            self._controller.dispatch(RemoveLegendEntry(obj))
        elif isinstance(obj, Sample):
            entry = self._tree.currentIndex().parent().data(Qt.ItemDataRole.UserRole)
            self._controller.dispatch(RemoveSample(entry, obj))

    def _on_rename(self):
        obj = self._selected_obj()
        if not isinstance(obj, LegendEntry):
            return
        label, ok = QInputDialog.getText(self, "Rename Entry", "Label:", text=obj.label)
        if ok and label.strip():
            self._controller.dispatch(RenameLegendEntry(obj, label.strip()))


class LegendSwitcher(QWidget):
    ICON_SIZE = 56
    WIDTH = 340
    MAX_ROWS = 8

    def __init__(self, controller: "AppController"):
        super().__init__(None, Qt.WindowType.Popup)
        self._controller = controller
        self._project = controller.project

        self._list = QListWidget(self)
        self._list.setIconSize(QSize(self.ICON_SIZE, self.ICON_SIZE))
        self._list.setUniformItemSizes(True)
        self._list.itemClicked.connect(self._accept_item)
        self._list.installEventFilter(self)
        self._list.viewport().installEventFilter(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._list)

    def popup(self):
        entries = self._project.legend_entries
        if not entries:
            return
        counts = _marker_counts(self._project.active_page)
        self._list.clear()
        for entry in entries:
            item = QListWidgetItem(f"{entry.label}  ({counts.get(entry.id, 0)})")
            if entry.pixmap:
                item.setIcon(QIcon(entry.pixmap))
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self._list.addItem(item)
        self._list.setCurrentRow(0)

        row_h = self.ICON_SIZE + 8
        visible = min(self._list.count(), self.MAX_ROWS)
        self._list.setFixedHeight(row_h * visible + 4)
        self.setFixedWidth(self.WIDTH)
        self.adjustSize()

        pos = QCursor.pos()
        screen = QApplication.screenAt(pos) or QApplication.primaryScreen()
        geo = screen.availableGeometry()
        x = min(pos.x(), geo.right() - self.width())
        y = min(pos.y(), geo.bottom() - self.height())
        self.move(max(geo.left(), x), max(geo.top(), y))
        self.show()
        self._list.setFocus()

    def eventFilter(self, obj, event):
        if obj is self._list and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                item = self._list.currentItem()
                if item:
                    self._accept_item(item)
                return True
            if key == Qt.Key.Key_Escape:
                self.close()
                return True
        if obj is self._list.viewport() and event.type() == QEvent.Type.Wheel:
            count = self._list.count()
            if count:
                row = self._list.currentRow()
                if event.angleDelta().y() < 0:
                    self._list.setCurrentRow(min(row + 1, count - 1))
                else:
                    self._list.setCurrentRow(max(row - 1, 0))
            return True
        return super().eventFilter(obj, event)

    def _accept_item(self, item):
        entry = item.data(Qt.ItemDataRole.UserRole)
        self.close()
        if entry is not None:
            self._project.active_legend_entry = entry


class CountsPanel(QDockWidget):
    def __init__(self, controller: "AppController"):
        super().__init__("Counts")
        self._project = controller.project
        self._tree = QTreeWidget()
        self._tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setWidget(self._tree)
        self._project.active_page_changed.connect(self._rebuild)
        self._project.markers_changed.connect(self._rebuild)
        self._project.zones_changed.connect(self._rebuild)
        self._project.sections_changed.connect(self._rebuild)
        self._project.legend_entries_changed.connect(self._rebuild)
        self._rebuild()

    def _rebuild(self):
        self._tree.clear()
        page = self._project.active_page
        entries = self._project.legend_entries
        self._tree.setColumnCount(1 + len(entries))
        self._tree.setHeaderLabels([""] + [e.label for e in entries])
        if not page or not entries:
            return
        counts = _section_counts(page)
        for section, zones in _section_groups(page):
            total = {
                e.id: counts.get(("section", section.id, e.id), 0) for e in entries
            }
            for zone in zones:
                for e in entries:
                    total[e.id] += counts.get(("zone", zone.id, e.id), 0)
            s_item = QTreeWidgetItem(
                [_box_group_label(section)] + [str(total[e.id]) for e in entries]
            )
            for zone in zones:
                s_item.addChild(
                    QTreeWidgetItem(
                        [zone.name]
                        + [str(counts.get(("zone", zone.id, e.id), 0)) for e in entries]
                    )
                )
            if zones and any(
                counts.get(("section", section.id, e.id), 0) for e in entries
            ):
                s_item.addChild(
                    QTreeWidgetItem(
                        ["(unzoned)"]
                        + [
                            str(counts.get(("section", section.id, e.id), 0))
                            for e in entries
                        ]
                    )
                )
            self._tree.addTopLevelItem(s_item)
            s_item.setExpanded(True)


class SectionEditDialog(QDialog):
    def __init__(self, controller: "AppController", box, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Assign Section")
        self._controller = controller
        self._project = controller.project

        self._buildings = QListWidget()
        self._floors = QListWidget()
        for listw in (self._buildings, self._floors):
            listw.setEditTriggers(
                QAbstractItemView.EditTrigger.DoubleClicked
                | QAbstractItemView.EditTrigger.EditKeyPressed
            )
            listw.itemChanged.connect(self._on_renamed)
        self._buildings.currentItemChanged.connect(self._on_building_changed)

        new_b = QPushButton("New Building…")
        new_f = QPushButton("New Floor…")
        new_b.clicked.connect(self._new_building)
        new_f.clicked.connect(self._new_floor)

        cols = QHBoxLayout()
        cols.addLayout(self._column("Building", self._buildings, new_b))
        cols.addLayout(self._column("Floor", self._floors, new_f))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout()
        layout.addLayout(cols)
        layout.addWidget(buttons)
        self.setLayout(layout)

        self._load_buildings()
        building, floor = _box_assignment(box)
        if building:
            self._select(self._buildings, building)
            if floor:
                self._select(self._floors, floor)

    def _column(self, title, listw, new_btn):
        col = QVBoxLayout()
        col.addWidget(QLabel(title))
        col.addWidget(listw)
        col.addWidget(new_btn)
        return col

    def _add_item(self, listw, name, node=None):
        item = QListWidgetItem(name)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
        item.setData(Qt.ItemDataRole.UserRole, node)
        listw.blockSignals(True)
        listw.addItem(item)
        listw.blockSignals(False)

    def _clear(self, listw):
        listw.blockSignals(True)
        listw.clear()
        listw.blockSignals(False)

    def _groups(self, parent) -> list:
        if parent is None:
            return [
                s
                for s in self._project.sections
                if s.parent_id is None and not s.is_box
            ]
        return [c for c in parent.children if not c.is_box]

    def _node(self, parent, name):
        for s in self._groups(parent):
            if s.name == name:
                return s
        return None

    def _current(self, listw) -> str:
        item = listw.currentItem()
        return item.text() if item is not None else ""

    def _select(self, listw, name):
        items = listw.findItems(name, Qt.MatchFlag.MatchExactly)
        if items:
            listw.setCurrentItem(items[0])

    def _load_buildings(self):
        self._clear(self._buildings)
        for s in self._groups(None):
            self._add_item(self._buildings, s.name, s)

    def _on_building_changed(self, *_):
        self._clear(self._floors)
        node = self._node(None, self._current(self._buildings))
        if node is not None:
            for f in self._groups(node):
                self._add_item(self._floors, f.name, f)

    def _new_building(self):
        name, ok = QInputDialog.getText(self, "New Building", "Name:")
        name = name.strip() if ok else ""
        if not name:
            return
        if not self._buildings.findItems(name, Qt.MatchFlag.MatchExactly):
            self._add_item(self._buildings, name)
        self._select(self._buildings, name)

    def _new_floor(self):
        if self._current(self._buildings) == "":
            QMessageBox.information(
                self, "Pick a Building", "Select or create a building first."
            )
            return
        name, ok = QInputDialog.getText(self, "New Floor", "Name:")
        name = name.strip() if ok else ""
        if not name:
            return
        if not self._floors.findItems(name, Qt.MatchFlag.MatchExactly):
            self._add_item(self._floors, name)
        self._select(self._floors, name)

    def _on_renamed(self, item):
        node = item.data(Qt.ItemDataRole.UserRole)
        listw = item.listWidget()
        new = item.text().strip()
        if node is None:
            if new != item.text():
                listw.blockSignals(True)
                item.setText(new)
                listw.blockSignals(False)
            return
        if new == node.name:
            return
        dup = any(
            listw.item(i) is not item and listw.item(i).text() == new
            for i in range(listw.count())
        )
        if not new or dup:
            listw.blockSignals(True)
            item.setText(node.name)
            listw.blockSignals(False)
            return
        self._controller.dispatch(RenameSection(node, new))

    def values(self) -> tuple[str, str]:
        return (
            self._current(self._buildings),
            self._current(self._floors),
        )


class SectionsPanel(QDockWidget):
    def __init__(self, controller: "AppController"):
        super().__init__("Sections")
        self._controller = controller
        self._project = controller.project

        self._tree = QTreeWidget()
        self._tree.setHeaderHidden(True)
        self._tree.itemClicked.connect(self._on_click)

        self._remove_btn = QPushButton("Remove")
        self._edit_btn = QPushButton("Edit…")
        self._remove_btn.clicked.connect(self._on_remove)
        self._edit_btn.clicked.connect(self._on_edit)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self._remove_btn)
        btn_row.addWidget(self._edit_btn)

        layout = QVBoxLayout()
        layout.addWidget(self._tree)
        layout.addLayout(btn_row)
        container = QWidget()
        container.setLayout(layout)
        self.setWidget(container)

        self._project.sections_changed.connect(self._rebuild)
        self._rebuild()

    def _selected(self) -> "Section | None":
        item = self._tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def _rebuild(self):
        tree = self._tree
        tree.clear()
        for section in self._project.sections:
            if section.parent_id is None and not section.is_box:
                tree.addTopLevelItem(self._section_item(section))
        unassigned = [
            s for s in self._project.sections if s.parent_id is None and s.is_box
        ]
        if unassigned:
            bucket = QTreeWidgetItem(["Unassigned"])
            for box in unassigned:
                bucket.addChild(self._box_item(box))
            tree.addTopLevelItem(bucket)
        tree.expandAll()

    def _section_item(self, section: Section) -> QTreeWidgetItem:
        if section.is_box:
            return self._box_item(section)
        item = QTreeWidgetItem([section.name or "Section"])
        item.setData(0, Qt.ItemDataRole.UserRole, section)
        for child in section.children:
            item.addChild(self._section_item(child))
        return item

    def _box_item(self, box: Section) -> QTreeWidgetItem:
        page_no = box.page.page_index + 1 if box.page is not None else "?"
        item = QTreeWidgetItem([f"Page {page_no}"])
        item.setData(0, Qt.ItemDataRole.UserRole, box)
        return item

    def _on_click(self, item, _column):
        obj = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(obj, Section) and obj.is_box and obj.page is not None:
            self._controller.dispatch(SwitchPage(obj.page))

    def _on_remove(self):
        section = self._selected()
        if section is not None:
            self._controller.dispatch(DeleteSection(section))

    def _on_edit(self):
        section = self._selected()
        if section is None:
            return
        if section.is_box:
            edit_section(self._controller, section, self)
        else:
            name, ok = QInputDialog.getText(
                self, "Rename", "Name:", text=section.name or ""
            )
            if ok and name.strip():
                self._controller.dispatch(RenameSection(section, name.strip()))


def _page_label(page) -> str:
    name = page.drawing.name if page.drawing is not None else "?"
    return f"{name} - Page {page.page_index + 1}"


class UntrackedBanner(QFrame):
    dismissed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setStyleSheet(
            "QFrame { background: #FFF4CE; border-bottom: 1px solid #E6B800; }"
            "QLabel { border: none; color: #6B5900; }"
        )
        self._label = QLabel()
        close = QPushButton("✕")
        close.setFlat(True)
        close.setFixedWidth(24)
        close.clicked.connect(self.dismissed)
        row = QHBoxLayout()
        row.setContentsMargins(8, 4, 4, 4)
        row.addWidget(self._label)
        row.addStretch()
        row.addWidget(close)
        self.setLayout(row)
        self.hide()

    def show_for(self, count: int):
        self._label.setText(
            f"⚠ {count} marker{'s' if count != 1 else ''} outside every area, "
            "excluded from the export. Draw a section around them to include them."
        )
        self.show()


class ExportPreflightDialog(QDialog):
    def __init__(self, controller, untracked, unfinished, empty, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review before export")
        self.resize(460, 360)
        self._controller = controller

        tree = QTreeWidget()
        tree.setHeaderHidden(True)
        tree.itemDoubleClicked.connect(self._jump)
        self._tree = tree

        if untracked:
            total = sum(n for _, n in untracked)
            head = QTreeWidgetItem(
                [f"⚠ {total} markers outside every area, excluded from the export"]
            )
            for page, n in untracked:
                child = QTreeWidgetItem([f"{_page_label(page)}  ({n})"])
                child.setData(0, Qt.ItemDataRole.UserRole, page)
                head.addChild(child)
            tree.addTopLevelItem(head)
            head.setExpanded(True)
        if unfinished:
            head = QTreeWidgetItem(
                [f"{len(unfinished)} pages have counts but aren't marked finished"]
            )
            for page in unfinished:
                child = QTreeWidgetItem([_page_label(page)])
                child.setData(0, Qt.ItemDataRole.UserRole, page)
                head.addChild(child)
            tree.addTopLevelItem(head)
            head.setExpanded(True)
        if empty:
            head = QTreeWidgetItem([f"{len(empty)} pages have no counts"])
            for page in empty:
                child = QTreeWidgetItem([_page_label(page)])
                child.setData(0, Qt.ItemDataRole.UserRole, page)
                head.addChild(child)
            tree.addTopLevelItem(head)
            head.setExpanded(True)

        buttons = QDialogButtonBox()
        buttons.addButton("Export anyway", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout()
        layout.addWidget(QLabel("Double-click a page to go fix it (cancels export)."))
        layout.addWidget(tree)
        layout.addWidget(buttons)
        self.setLayout(layout)

    def _jump(self, item, _column):
        page = item.data(0, Qt.ItemDataRole.UserRole)
        if page is not None:
            self._controller.dispatch(SwitchPage(page))
            self.reject()


def _projects_dir():
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.DocumentsLocation
    )
    path = os.path.join(base, "QS Projects")
    os.makedirs(path, exist_ok=True)
    return path


class LandingWindow(QMainWindow):
    def __init__(self, controller: "AppController"):
        super().__init__()
        self._controller = controller
        self.setWindowTitle("QS Automation")
        self.resize(400, 300)

        central = QWidget()
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title = QLabel("QS Automation")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        new_btn = QPushButton("New Project")
        open_btn = QPushButton("Open Project")
        new_btn.clicked.connect(self._new_project)
        open_btn.clicked.connect(self._open_project)

        layout.addWidget(title)
        layout.addSpacing(20)
        layout.addWidget(new_btn)
        layout.addWidget(open_btn)
        central.setLayout(layout)
        self.setCentralWidget(central)

    def _new_project(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "New Project", _projects_dir(), "QS Project (*.qsproj)"
        )
        if not path:
            return
        if not path.endswith(".qsproj"):
            path = os.path.splitext(path)[0] + ".qsproj"
        engine = _make_engine(path)
        Base.metadata.create_all(engine)
        _init_project_state(engine)
        self._launch(Session(engine, expire_on_commit=False), engine, path)

    def _open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", _projects_dir(), "QS Project (*.qsproj)"
        )
        if not path:
            return
        try:
            _upgrade_project(path)
        except (sqlite3.Error, OSError) as e:
            QMessageBox.critical(self, "Open Failed", f"Could not open {path}: {e}")
            return
        engine = _make_engine(path)
        Base.metadata.create_all(engine)
        _init_project_state(engine)
        self._launch(Session(engine, expire_on_commit=False), engine, path)

    def _launch(self, session, engine, path):
        self._controller.set_session(session, engine)
        self._main = MainWindow(self._controller, path)
        self._main.show()
        self._controller.dispatch(LoadProject())
        self.close()


BUSY_SHOW_DELAY_MS = 300
BUSY_MIN_VISIBLE_MS = 500
BUSY_LABEL_DWELL_MS = 500
BUSY_POLL_MS = 50


class BusyDialog(QDialog):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        card = QFrame(self)
        card.setObjectName("busyCard")
        self._title = QLabel("Working…", card)
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._phase = QLabel("", card)
        self._phase.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._phase.setFixedWidth(320)
        self._counter = QLabel("", card)
        self._counter.setObjectName("busySub")
        self._counter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._counter.setFixedWidth(320)
        self._progress = QProgressBar(card)
        self._progress.setFixedWidth(260)
        self._progress.setTextVisible(False)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(28, 24, 28, 24)
        card_layout.setSpacing(10)
        card_layout.addWidget(self._title)
        card_layout.addWidget(self._phase)
        card_layout.addWidget(self._counter)
        card_layout.addWidget(self._progress, alignment=Qt.AlignmentFlag.AlignHCenter)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(card)

        self.setStyleSheet(
            "#busyCard { background: palette(window); border-radius: 12px; }"
            " #busySub { color: palette(mid); }"
        )
        self._phase_text = ""
        self._phase_changed = 0.0

    def start(self, label: str):
        self._title.setText(label)
        self._phase.setText("")
        self._counter.setText("")
        self._phase_text = ""
        self._phase_changed = 0.0
        self._progress.setRange(0, 0)
        self.show()

    def update_from(self, state):
        if state.total:
            self._progress.setRange(0, state.total)
            self._progress.setValue(min(state.done, state.total))
        self._counter.setText(
            self._counter.fontMetrics().elidedText(
                state.counter, Qt.TextElideMode.ElideRight, 320
            )
        )
        now = time.monotonic()
        if state.label != self._phase_text and (
            now - self._phase_changed >= BUSY_LABEL_DWELL_MS / 1000
        ):
            self._phase_text = state.label
            self._phase_changed = now
            self._phase.setText(
                self._phase.fontMetrics().elidedText(
                    state.label, Qt.TextElideMode.ElideRight, 320
                )
            )

    def stop(self):
        self.hide()

    def reject(self):
        pass


class MainWindow(QMainWindow):
    def __init__(self, controller: "AppController", project_path: str):
        super().__init__()
        self._controller = controller
        self._project = controller.project
        self._project_path = project_path

        self.setWindowTitle(f"QS Automation - {project_path}")
        self.resize(1200, 900)

        self.viewer = PDFViewer()
        self._banner = UntrackedBanner()
        self._banner.dismissed.connect(self._dismiss_banner)
        self._banner_dismissed_page = None
        central = QWidget()
        central_layout = QVBoxLayout()
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self._banner)
        central_layout.addWidget(self.viewer)
        central.setLayout(central_layout)
        self.setCentralWidget(central)
        self._controller.set_canvas(self.viewer)

        self.drawings_panel = DrawingsPanel(controller)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.drawings_panel)

        self.sections_panel = SectionsPanel(controller)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.sections_panel)
        self.tabifyDockWidget(self.drawings_panel, self.sections_panel)
        self.drawings_panel.raise_()

        self.legend_panel = LegendPanel(controller)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.legend_panel)

        self.counts_panel = CountsPanel(controller)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.counts_panel)

        self._stats_label = QLabel("")
        self._bg_checkbox = QCheckBox("Remove background")
        self._bg_checkbox.setToolTip(
            "Remove grey background (B). Symbol search runs on the view shown here."
        )
        self._bg_checkbox.toggled.connect(self._toggle_background)
        self.statusBar().addWidget(self._stats_label)
        self.statusBar().addPermanentWidget(self._bg_checkbox)

        self._project.active_page_changed.connect(self._on_active_page_changed)
        self._project.template_previewed.connect(self.viewer.flash_template)
        self._project.markers_changed.connect(
            lambda: self.viewer.set_markers(
                self._project.active_page.markers if self._project.active_page else []
            )
        )
        self._project.markers_changed.connect(self._update_untracked_banner)
        self._project.sections_changed.connect(self._update_untracked_banner)
        self._project.zones_changed.connect(
            lambda: self.viewer.set_zones(
                self._project.active_page.zones if self._project.active_page else []
            )
        )
        self._project.sections_changed.connect(
            lambda: self.viewer.set_sections(
                self._project.active_page.sections if self._project.active_page else []
            )
        )
        self.viewer.escape_pressed.connect(self._controller.cancel_tool)
        self._controller.tool_changed.connect(self._update_marker_preview)
        self._project.active_legend_entry_changed.connect(self._update_marker_preview)
        self.legend_panel.model.focus_changed.connect(self._update_focus)

        self._busy_dialog = BusyDialog(self)
        self._busy_label = ""
        self._busy_shown_at = 0.0
        self._busy_show_timer = QTimer(self)
        self._busy_show_timer.setSingleShot(True)
        self._busy_show_timer.setInterval(BUSY_SHOW_DELAY_MS)
        self._busy_show_timer.timeout.connect(self._show_busy)
        self._busy_close_timer = QTimer(self)
        self._busy_close_timer.setSingleShot(True)
        self._busy_close_timer.timeout.connect(self._close_busy)
        self._busy_poll = QTimer(self)
        self._busy_poll.setInterval(BUSY_POLL_MS)
        self._busy_poll.timeout.connect(self._poll_busy)
        self._switcher = LegendSwitcher(controller)
        controller.task_started.connect(self._on_task_started)
        controller.task_finished.connect(self._on_task_finished)
        controller.task_failed.connect(
            self._on_task_failed, Qt.ConnectionType.QueuedConnection
        )

        self._import_queue: deque[str] = deque()
        controller.task_finished.connect(self._drain_import_queue)

        self._pending_bg = False
        self._bg_by_page: dict[int, bool] = {}
        controller.task_finished.connect(self._on_bg_ready)

        self._project.markers_changed.connect(self._update_status_stats)
        self._project.sections_changed.connect(self._update_status_stats)

        view_menu = self.menuBar().addMenu("View")
        for dock in self.findChildren(QDockWidget):
            view_menu.addAction(dock.toggleViewAction())

        self._toolbar = QToolBar()
        self.addToolBar(self._toolbar)

        toolbar_actions = [
            ("Import Drawing", "Ctrl+I", self._import_drawing),
            # OCR legend auto-extract disabled for packaging (pulls in torch/easyocr).
            # Kept as dead code — re-add this action to restore. See start_legend_select / ExtractLegend.
            # ("Load Legend", "L", lambda: start_legend_select(self._controller)),
            ("Add Entry", "E", lambda: start_add_legend_entry(self._controller, self)),
            ("Set Symbol", "S", self._set_symbol),
            ("Count", "C", self._dispatch_count),
            ("Add Marker", "M", self._add_marker_mode),
            ("Delete Marker", "D", lambda: start_delete_marker(self._controller)),
            None,
            ("Export", "Ctrl+E", self._export),
            None,
            (
                "Draw Zone (Polygon)",
                "Shift+Z",
                lambda: start_draw_zone_polygon(self._controller, self),
            ),
            (
                "Draw Zone (Rect)",
                "Z",
                lambda: start_draw_zone_rect(self._controller, self),
            ),
            ("Delete Zone", "Shift+D", lambda: start_delete_zone(self._controller)),
            ("Add Section", "A", lambda: start_draw_section(self._controller, self)),
            None,
            ("Solo Active Entry", "F", self._toggle_solo_active),
        ]

        self._commands = []
        for entry in toolbar_actions:
            if entry is None:
                self._toolbar.addSeparator()
                continue
            name, shortcut, run = entry[0], entry[1], entry[2]
            checkable = len(entry) > 3 and entry[3]
            action = QAction(name, self)
            action.setShortcut(shortcut)
            if checkable:
                action.setCheckable(True)
                action.toggled.connect(run)
            else:
                action.triggered.connect(run)
            self._toolbar.addAction(action)
            self._commands.append(action)

        for action in self._toolbar.actions():
            shortcut = action.shortcut().toString()
            if shortcut:
                action.setToolTip(f"{action.text()} ({shortcut})")

        global_actions = [
            ("Undo", "Ctrl+Z", self._controller.undo),
            ("Redo", "Ctrl+Y", self._controller.redo),
            ("Select Legend", "Q", self._open_switcher),
            ("Remove Background", "B", lambda: self._bg_checkbox.toggle()),
        ]
        for name, shortcut, run in global_actions:
            action = QAction(name, self)
            action.setShortcut(shortcut)
            action.triggered.connect(run)
            self.addAction(action)
            self._commands.append(action)

    def _open_switcher(self):
        self._switcher.popup()

    def _update_focus(self, *args):
        self.viewer.set_focused_ids(self.legend_panel.model.soloed_ids())

    def _toggle_solo_active(self, *args):
        self.legend_panel.model.toggle_solo(self._project.active_legend_entry)

    def _toggle_background(self, checked):
        page = self._project.active_page
        if page is None:
            return
        self._bg_by_page[page.id] = checked
        self._project.invalidate_page_counts(page.id)
        if not checked:
            self.viewer.set_bg(False)
            return
        drawing = page.drawing
        if drawing.pdf_nobg_data is not None:
            self.viewer.set_bg(True)
        else:
            self._pending_bg = True
            self._controller.dispatch_async(
                RemoveBackground(drawing.id), "Removing background…"
            )

    def _on_bg_ready(self):
        if not self._pending_bg:
            return
        self._pending_bg = False
        page = self._project.active_page
        if page is not None and page.drawing.pdf_nobg_data is not None:
            self.viewer.set_bg(True)
        else:
            self._bg_checkbox.setChecked(False)

    def _update_marker_preview(self, *args):
        name = self._controller.active_tool_name
        if name == "add_marker":
            self.viewer.show_ghost(self._marker_preview_pixmap())
        elif name == "set_symbol":
            self.viewer.show_badge(self._entry_badge_pixmap())
        else:
            self.viewer.clear_cursor_preview()

    def _entry_badge_pixmap(self) -> QPixmap | None:
        entry = self._project.active_legend_entry
        if entry is None or entry.image is None:
            return None
        return bgr_to_qpixmap(entry.image)

    def _marker_preview_pixmap(self) -> QPixmap | None:
        entry = self._project.active_legend_entry
        if entry is None:
            return None
        img = entry.samples[0].image if entry.samples else entry.image
        if img is None:
            return None
        return bgr_to_qpixmap(img)

    def _on_task_started(self, label: str):
        self._busy_label = label
        self._busy_close_timer.stop()
        if self._busy_dialog.isVisible():
            self._busy_dialog.start(label)
        else:
            self._busy_show_timer.start()

    def _show_busy(self):
        self.setWindowOpacity(0.7)
        self._busy_dialog.start(self._busy_label)
        self._busy_shown_at = time.monotonic()
        self._busy_poll.start()
        self._poll_busy()

    def _poll_busy(self):
        state = self._controller.task_state
        if state is not None:
            self._busy_dialog.update_from(state)

    def _on_task_finished(self):
        if self._busy_show_timer.isActive():
            self._busy_show_timer.stop()
            return
        if not self._busy_dialog.isVisible():
            return
        elapsed = (time.monotonic() - self._busy_shown_at) * 1000
        remaining = int(BUSY_MIN_VISIBLE_MS - elapsed)
        if remaining > 0:
            self._busy_close_timer.start(remaining)
        else:
            self._close_busy()

    def _on_task_failed(self, message: str, detail: str):
        QMessageBox.critical(self, "Something Went Wrong", f"{message}\n\n{detail}")

    def _close_busy(self):
        self._busy_poll.stop()
        self._busy_dialog.stop()
        self.setWindowOpacity(1.0)

    def _on_active_page_changed(self):
        page = self._project.active_page
        want_bg = bool(page and self._bg_by_page.get(page.id, False))
        self._bg_checkbox.blockSignals(True)
        self._bg_checkbox.setChecked(want_bg)
        self._bg_checkbox.blockSignals(False)
        if page:
            self.viewer.show_page(
                page, want_bg and page.drawing.pdf_nobg_data is not None
            )
        else:
            self.viewer.clear()
        self._update_marker_preview()
        self._update_untracked_banner()
        self._update_status_stats()

    def _dismiss_banner(self):
        self._banner_dismissed_page = self._project.active_page
        self._banner.hide()

    def _update_status_stats(self):
        page = self._project.active_page
        if page is None:
            self._stats_label.setText("")
            return
        total = len(page.markers)
        untracked = _untracked_count(page)
        text = f"{page.drawing.name} · p{page.page_index + 1} · {total} symbols"
        if untracked:
            text += f" · {untracked} untracked"
        self._stats_label.setText(text)

    def _update_untracked_banner(self):
        page = self._project.active_page
        count = _untracked_count(page) if page else 0
        if count and page is not self._banner_dismissed_page:
            self._banner.show_for(count)
        else:
            self._banner.hide()

    def _dispatch_count(self):
        page = self._project.active_page
        if page is None:
            return
        entries = [
            e for e in self._project.legend_entries if e.auto_count and e.samples
        ]
        if not any(self._project.count_dirty(page.id, e.id) for e in entries):
            return
        entry_ids = [e.id for e in entries]
        self._controller.dispatch_async(
            CountSymbols(page.id, entry_ids, self._controller.canvas.bg_on),
            "Counting symbols…",
        )

    def _add_marker_mode(self):
        if self._controller.project.active_legend_entry is None:
            QMessageBox.information(
                self, "No Selection", "Select a legend entry first."
            )
            return
        start_add_marker(self._controller)

    def _set_symbol(self):
        if self._controller.project.active_legend_entry is None:
            QMessageBox.information(
                self, "No Selection", "Select a legend entry first."
            )
            return
        start_set_symbol(self._controller)

    def _preflight(self):
        untracked, unfinished, empty = [], [], []
        for drawing in self._project.drawings:
            for page in drawing.pages:
                count = _untracked_count(page)
                if count:
                    untracked.append((page, count))
                if not page.markers:
                    empty.append(page)
                elif page.finished_at is None:
                    unfinished.append(page)
        return untracked, unfinished, empty

    def _export(self):
        untracked, unfinished, empty = self._preflight()
        if untracked or unfinished:
            dialog = ExportPreflightDialog(
                self._controller, untracked, unfinished, empty, self
            )
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
        default = os.path.splitext(self._project_path)[0] + ".xlsx"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export", default, "Excel Files (*.xlsx)"
        )
        if not path:
            return
        if not path.endswith(".xlsx"):
            path += ".xlsx"
        if self._controller.dispatch(ExportProject(path)):
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _import_drawing(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import Drawings", "", "PDF Files (*.pdf)"
        )
        if not paths:
            return
        self._import_queue.extend(paths)
        if self._controller._thread is None:
            self._drain_import_queue()

    def _drain_import_queue(self):
        if not self._import_queue:
            return
        path = self._import_queue.popleft()
        self._controller.dispatch_async(
            ImportDrawing(path), f"Importing {os.path.basename(path)}…"
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    QImageReader.setAllocationLimit(0)
    controller = AppController(Project())
    app.aboutToQuit.connect(controller.shutdown)
    window = LandingWindow(controller)
    window.show()
    sys.exit(app.exec())
