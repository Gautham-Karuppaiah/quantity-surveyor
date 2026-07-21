import os
import json
from collections import defaultdict, deque
from datetime import datetime

import xlsxwriter
from xlsxwriter.utility import xl_rowcol_to_cell
import cv2
import fitz
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, make_transient
from PyQt6.QtCore import QObject, pyqtSignal

from models import (
    Drawing,
    Page,
    LegendEntry,
    Sample,
    Marker,
    ProjectState,
    Zone,
    Section,
)
from imaging import (
    DPI,
    WHITE_THRESHOLD,
    remove_border,
    tight_crop,
    bgr_to_qpixmap,
    render_page_bgr,
    render_preview_bytes,
    remove_background,
)
import vecmatch
from tiles import evict_drawing, ink_index_for, segments_for


def _bake_template(drawing_id, pdf_bytes, page_index, box, bg_on=False):
    x, y, w, h = box
    segs = segments_for(drawing_id, page_index, pdf_bytes, bg_on)
    scale = 72.0 / DPI
    box_pt = (x * scale, y * scale, (x + w) * scale, (y + h) * scale)
    inside, edge = vecmatch.segments_in_box_split(segs, box_pt)
    data = vecmatch.serialize(inside) if len(inside) >= 2 else None
    return data, inside, edge


def _centroid(points) -> tuple:
    pts = np.array(points, dtype=np.float32)
    return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))


def _section_groups(page) -> list:
    sections = [s for s in page.sections if s.is_box]
    contours = {
        s.id: np.array(s.points, dtype=np.float32).reshape(-1, 1, 2) for s in sections
    }
    groups = [(s, []) for s in sections]
    for zone in page.zones:
        point = _centroid(zone.points)
        for section, zones in groups:
            if cv2.pointPolygonTest(contours[section.id], point, False) >= 0:
                zones.append(zone)
                break
    return groups


def _section_counts(page) -> dict:
    sections = [s for s in page.sections if s.is_box]
    if not sections or not page.markers:
        return {}
    sec_contours = {
        s.id: np.array(s.points, dtype=np.float32).reshape(-1, 1, 2) for s in sections
    }
    zone_contours = {
        z.id: np.array(z.points, dtype=np.float32).reshape(-1, 1, 2) for z in page.zones
    }
    counts = {}
    for marker in page.markers:
        point = (marker.x + marker.w / 2, marker.y + marker.h / 2)
        section = None
        for s in sections:
            if cv2.pointPolygonTest(sec_contours[s.id], point, False) >= 0:
                section = s
                break
        if section is None:
            continue
        kind, region_id = "section", section.id
        for zone in page.zones:
            if cv2.pointPolygonTest(zone_contours[zone.id], point, False) >= 0:
                kind, region_id = "zone", zone.id
                break
        key = (kind, region_id, marker.legend_entry_id)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _box_assignment(box) -> tuple:
    parent = box.parent
    if parent is None:
        return ("", "")
    if parent.parent_id is None:
        return (parent.name, "")
    return (parent.parent.name, parent.name)


def _untracked_count(page) -> int:
    if not page.markers:
        return 0
    boxes = [s for s in page.sections if s.is_box]
    if not boxes:
        return len(page.markers)
    contours = [np.array(s.points, dtype=np.float32).reshape(-1, 1, 2) for s in boxes]
    n = 0
    for marker in page.markers:
        point = (marker.x + marker.w / 2, marker.y + marker.h / 2)
        if not any(cv2.pointPolygonTest(c, point, False) >= 0 for c in contours):
            n += 1
    return n


def load_page_data(page: Page, session: Session) -> None:
    _ = page.drawing.pdf_data
    _ = page.preview_data
    _ = page.markers
    _ = page.zones


def extract_legend_data(bgr: np.ndarray):
    from img2table.document import Image as TableImage
    from img2table.ocr import EasyOCR

    print(f"[legend] input image: {bgr.shape[1]}x{bgr.shape[0]}px")
    _, buf = cv2.imencode(".png", bgr)
    ocr = EasyOCR(lang=["en"])
    doc = TableImage(src=buf.tobytes())
    tables = doc.extract_tables(ocr=ocr)
    print(f"[legend] tables found: {len(tables)}")
    entries = []
    for t_idx, table in enumerate(tables):
        rows = list(table.content.values())
        print(f"[legend] table {t_idx}: {len(rows)} rows")
        for row in rows:
            if len(row) < 2:
                print(f"[legend]   skipped row (only {len(row)} cell(s))")
                continue
            symbol_cell, label_cell = row[0], row[1]
            label = " ".join((label_cell.value or "").split())
            bx1, by1 = symbol_cell.bbox.x1, symbol_cell.bbox.y1
            bx2, by2 = symbol_cell.bbox.x2, symbol_cell.bbox.y2
            cell_bgr = bgr[by1:by2, bx1:bx2]
            if cell_bgr.size == 0:
                print(
                    f"[legend]   skipped '{label}': empty crop at ({bx1},{by1})-({bx2},{by2})"
                )
                continue
            clean = tight_crop(remove_border(cell_bgr))
            mask = (clean.min(axis=2) < WHITE_THRESHOLD).astype(np.uint8) * 255
            nonzero = int(mask.sum() / 255)
            print(
                f"[legend]   entry '{label}': crop {clean.shape[1]}x{clean.shape[0]}px, {nonzero} mask px"
            )
            entries.append((label, clean, mask))
    print(f"[legend] done: {len(entries)} entries extracted")
    return entries


class Task:
    def execute(self, project, session):
        raise NotImplementedError


class Command(Task):
    def undo(self, project, session):
        raise NotImplementedError

    def references_entry(self, entry_id: int) -> bool:
        return False


class ProgressState:
    def __init__(self):
        self.done = 0
        self.total = 0
        self.label = ""
        self.counter = ""

    def __call__(self, done, total):
        self.done = done
        self.total = total


class AsyncTask:
    def prepare(self, project, session):
        return None

    def run(self, payload, engine, progress):
        raise NotImplementedError

    def apply(self, project, session, result):
        pass


class ExtractLegend(AsyncTask):
    def __init__(self, crop_bgr: np.ndarray):
        self._crop_bgr = crop_bgr

    def prepare(self, project, session):
        return self._crop_bgr

    def run(self, payload, engine, progress):
        return extract_legend_data(payload)

    def apply(self, project, session, result):
        entries = []
        for label, image, mask in result:
            _, img_buf = cv2.imencode(".png", image)
            _, mask_buf = cv2.imencode(".png", mask)
            entry = LegendEntry(label=label)
            entry.image = image
            entry.mask = mask
            entry.pixmap = bgr_to_qpixmap(image)
            entry.image_data = img_buf.tobytes()
            entry.mask_data = mask_buf.tobytes()
            session.add(entry)
            entries.append(entry)
        project.legend_entries.extend(entries)
        project.notify_legend_reset()


def _sample_payload(project, bg_on):
    page = project.active_page
    drawing = page.drawing
    bg_on = bg_on and drawing.pdf_nobg_data is not None
    pdf_bytes = drawing.pdf_nobg_data if bg_on else drawing.pdf_data
    return (drawing.id, pdf_bytes, page.page_index, bg_on)


def _bake_sample(payload, image_bgr, box):
    drawing_id, pdf_bytes, page_index, bg_on = payload
    clean = tight_crop(image_bgr)
    mask = (clean.min(axis=2) < WHITE_THRESHOLD).astype(np.uint8) * 255
    _, img_buf = cv2.imencode(".png", clean)
    _, mask_buf = cv2.imencode(".png", mask)
    template, inside, edge = _bake_template(
        drawing_id, pdf_bytes, page_index, box, bg_on
    )
    return (
        clean,
        mask,
        img_buf.tobytes(),
        mask_buf.tobytes(),
        template,
        inside,
        edge,
    )


class SetLegendSample(AsyncTask):
    def __init__(
        self, entry: LegendEntry, image_bgr: np.ndarray, box: tuple, bg_on: bool = False
    ):
        self._entry = entry
        self._image_bgr = image_bgr
        self._box = box
        self._bg_on = bg_on

    def prepare(self, project, session):
        return _sample_payload(project, self._bg_on)

    def run(self, payload, engine, progress):
        return _bake_sample(payload, self._image_bgr, self._box)

    def apply(self, project, session, result):
        clean, mask, img_data, mask_data, template, inside, edge = result
        sample = Sample(
            legend_entry_id=self._entry.id,
            image_data=img_data,
            mask_data=mask_data,
            template_data=template,
        )
        sample.image = clean
        sample.mask = mask
        sample.pixmap = bgr_to_qpixmap(clean)
        session.add(sample)
        session.flush()
        self._entry.samples.append(sample)
        project.invalidate_entry_counts(self._entry.id)
        project.notify_legend_sample_inserted(self._entry, len(self._entry.samples) - 1)
        project.notify_template_previewed(inside, edge)


class AddLegendEntryFromSample(AsyncTask):
    def __init__(
        self, label: str, image_bgr: np.ndarray, box: tuple, bg_on: bool = False
    ):
        self._label = label
        self._image_bgr = image_bgr
        self._box = box
        self._bg_on = bg_on

    def prepare(self, project, session):
        return _sample_payload(project, self._bg_on)

    def run(self, payload, engine, progress):
        return _bake_sample(payload, self._image_bgr, self._box)

    def apply(self, project, session, result):
        clean, mask, img_data, mask_data, template, inside, edge = result
        entry = LegendEntry(
            label=self._label,
            image_data=img_data,
            mask_data=mask_data,
            auto_count=True,
        )
        entry.image = clean
        entry.mask = mask
        entry.pixmap = bgr_to_qpixmap(clean)
        sample = Sample(
            image_data=img_data,
            mask_data=mask_data,
            template_data=template,
        )
        sample.image = clean
        sample.mask = mask
        sample.pixmap = bgr_to_qpixmap(clean)
        entry.samples.append(sample)
        session.add(entry)
        session.flush()
        project.legend_entries.append(entry)
        project.notify_legend_entry_inserted(len(project.legend_entries) - 1)
        project.notify_template_previewed(inside, edge)


class RemoveLegendEntry(Task):
    def __init__(self, entry: LegendEntry):
        self._entry = entry
        self._row = -1

    def pre_notify(self, project):
        self._row = project.legend_entries.index(self._entry)
        project.notify_legend_entry_about_to_be_removed(self._row)

    def execute(self, project, session):
        entry_id = self._entry.id
        for marker in list(self._entry.markers):
            marker.page.markers.remove(marker)
        session.delete(self._entry)
        session.flush()
        project.legend_entries.remove(self._entry)
        project.invalidate_entry_counts(entry_id)
        for drawing in project.drawings:
            for page in drawing.pages:
                page.undo_stack = deque(
                    (c for c in page.undo_stack if not c.references_entry(entry_id)),
                    maxlen=page.undo_stack.maxlen,
                )
                page.redo_stack = deque(
                    c for c in page.redo_stack if not c.references_entry(entry_id)
                )

    def notify(self, project):
        project.notify_legend_entry_removed()
        project.notify_markers_changed()


class RemoveSample(Task):
    def __init__(self, entry: LegendEntry, sample: "Sample"):
        self._entry = entry
        self._sample = sample
        self._row = -1

    def pre_notify(self, project):
        self._row = self._entry.samples.index(self._sample)
        project.notify_legend_sample_about_to_be_removed(self._entry, self._row)

    def execute(self, project, session):
        self._entry.samples.remove(self._sample)
        session.delete(self._sample)
        session.flush()
        project.invalidate_entry_counts(self._entry.id)

    def notify(self, project):
        project.notify_legend_sample_removed()


class RenameLegendEntry(Task):
    def __init__(self, entry: LegendEntry, label: str):
        self._entry = entry
        self._label = label

    def execute(self, project, session):
        self._entry.label = self._label
        session.flush()

    def notify(self, project):
        project.notify_legend_entry_renamed(self._entry)


class LoadProject(Task):
    def execute(self, project, session):
        drawings = list(session.scalars(select(Drawing)))
        for drawing in drawings:
            project.add_drawing(drawing)

        legend_entries = list(session.scalars(select(LegendEntry)))
        for entry in legend_entries:
            entry.image = cv2.imdecode(
                np.frombuffer(entry.image_data, np.uint8), cv2.IMREAD_COLOR
            )
            entry.mask = cv2.imdecode(
                np.frombuffer(entry.mask_data, np.uint8), cv2.IMREAD_GRAYSCALE
            )
            entry.pixmap = bgr_to_qpixmap(entry.image)
            for sample in entry.samples:
                sample.image = cv2.imdecode(
                    np.frombuffer(sample.image_data, np.uint8), cv2.IMREAD_COLOR
                )
                sample.mask = cv2.imdecode(
                    np.frombuffer(sample.mask_data, np.uint8), cv2.IMREAD_GRAYSCALE
                )
                sample.pixmap = bgr_to_qpixmap(sample.image)
        if legend_entries:
            project.legend_entries.extend(legend_entries)
            project.notify_legend_reset()

        sections = list(session.scalars(select(Section)))
        if sections:
            project.sections.extend(sections)
            project.notify_sections_changed()

        state = session.scalar(select(ProjectState))
        if not state or state.last_opened_drawing_id is None:
            return

        active_drawing = session.get(Drawing, state.last_opened_drawing_id)
        if active_drawing is None:
            return

        project.active_drawing = active_drawing
        last_page_index = min(
            active_drawing.last_page_index, len(active_drawing.pages) - 1
        )
        page = active_drawing.pages[last_page_index]
        load_page_data(page, session)
        project.active_page = page


class SwitchPage(Task):
    def __init__(self, page: "Page"):
        self._page = page

    def execute(self, project, session):
        if self._page.pixmap is None:
            load_page_data(self._page, session)
        drawing = self._page.drawing
        drawing.last_page_index = drawing.pages.index(self._page)
        project.active_page = self._page


class SwitchDrawing(Task):
    def __init__(self, drawing: "Drawing"):
        self._drawing = drawing

    def execute(self, project, session):
        project.active_drawing = self._drawing
        last_page_index = min(
            self._drawing.last_page_index, len(self._drawing.pages) - 1
        )
        page = self._drawing.pages[last_page_index]
        if page.pixmap is None:
            load_page_data(page, session)
        self._drawing.last_page_index = last_page_index
        project.active_page = page


class RenameDrawing(Task):
    def __init__(self, drawing: "Drawing", name: str):
        self._drawing = drawing
        self._name = name

    def execute(self, project, session):
        self._drawing.name = self._name
        session.flush()

    def notify(self, project):
        project.notify_drawings_changed()


class TogglePageFinished(Task):
    def __init__(self, page: Page):
        self._page = page

    def execute(self, project, session):
        self._page.finished_at = None if self._page.finished_at else datetime.now()
        session.flush()

    def notify(self, project):
        project.notify_pages_changed()


class RemoveDrawing(Task):
    def __init__(self, drawing: "Drawing"):
        self._drawing = drawing

    def execute(self, project, session):
        drawing = self._drawing
        drawing_id = drawing.id
        page_ids = [p.id for p in drawing.pages]
        remaining = [d for d in project.drawings if d is not drawing]
        was_active = project.active_drawing is drawing
        next_drawing = remaining[0] if remaining else None

        state = session.scalar(select(ProjectState))
        if state and state.last_opened_drawing_id == drawing.id:
            state.last_opened_drawing_id = next_drawing.id if next_drawing else None

        project.drawings.remove(drawing)
        if was_active:
            project.active_page = None
            project.active_drawing = None
        session.delete(drawing)
        session.flush()
        evict_drawing(drawing_id, page_ids)
        for page_id in page_ids:
            project.invalidate_page_counts(page_id)

        if was_active and next_drawing is not None:
            idx = min(next_drawing.last_page_index, len(next_drawing.pages) - 1)
            page = next_drawing.pages[idx]
            if page.pixmap is None:
                load_page_data(page, session)
            project.active_drawing = next_drawing
            project.active_page = page

    def notify(self, project):
        project.notify_drawings_changed()


class ImportDrawing(AsyncTask):
    def __init__(self, path: str):
        self._path = path

    def prepare(self, project, session):
        return self._path

    def run(self, payload, engine, progress):
        with open(payload, "rb") as f:
            pdf_bytes = f.read()
        doc = fitz.open(payload)
        total = len(doc)
        with Session(engine) as session:
            drawing = Drawing(name=os.path.basename(payload), pdf_data=pdf_bytes)
            session.add(drawing)
            for i in range(total):
                rect = doc[i].rect
                page = Page(
                    page_index=i,
                    preview_data=render_preview_bytes(doc, i),
                    width_pt=rect.width,
                    height_pt=rect.height,
                )
                drawing.pages.append(page)
                progress.counter = f"page {i + 1} of {total}"
                progress(i + 1, total)
            session.flush()
            drawing_id = drawing.id
            session.commit()
        doc.close()
        return drawing_id

    def apply(self, project, session, result):
        drawing = session.get(Drawing, result)
        project.add_drawing(drawing)
        project.active_drawing = drawing
        if drawing.pages:
            first_page = drawing.pages[0]
            load_page_data(first_page, session)
            project.active_page = first_page


class RemoveBackground(AsyncTask):
    def __init__(self, drawing_id: int):
        self._drawing_id = drawing_id

    def prepare(self, project, session):
        drawing = session.get(Drawing, self._drawing_id)
        pages = [(p.id, p.page_index) for p in drawing.pages]
        return (drawing.pdf_data, pages)

    def run(self, payload, engine, progress):
        pdf_bytes, pages = payload
        nobg = remove_background(pdf_bytes)
        progress.label = "Rendering previews…"
        doc = fitz.open(stream=nobg, filetype="pdf")
        previews = {}
        for i, (page_id, page_index) in enumerate(pages):
            progress.counter = f"page {i + 1} of {len(pages)}"
            previews[page_id] = render_preview_bytes(doc, page_index)
        doc.close()
        return (nobg, previews)

    def apply(self, project, session, result):
        nobg, previews = result
        drawing = session.get(Drawing, self._drawing_id)
        drawing.pdf_nobg_data = nobg
        for page_id, data in previews.items():
            page = session.get(Page, page_id)
            if page is not None:
                page.preview_nobg_data = data


class ExportProject(Task):
    def __init__(self, output_path: str):
        self._output_path = output_path

    def execute(self, project, session):
        entries = session.scalars(select(LegendEntry).order_by(LegendEntry.id)).all()
        sections = session.scalars(select(Section)).all()
        boxes = [s for s in sections if s.geometry is not None]

        page_counts: dict = {}
        page_groups: dict = {}

        def _page_data(page):
            if page.id not in page_counts:
                page_counts[page.id] = _section_counts(page)
                page_groups[page.id] = {s.id: zs for s, zs in _section_groups(page)}
            return page_counts[page.id], page_groups[page.id]

        floor_acc: dict = {}
        has_zones = False
        for box in boxes:
            if box.page is None:
                continue
            building, floor = _box_assignment(box)
            if not building:
                building = "Unassigned"
            key = (building, floor)
            floor_data = floor_acc.get(key)
            if floor_data is None:
                floor_data = {
                    "zones": {},
                    "zone_order": [],
                    "unzoned": defaultdict(int),
                    "unzoned_any": False,
                    "has_zones": False,
                }
                floor_acc[key] = floor_data
            counts, groups = _page_data(box.page)
            zones = groups.get(box.id, [])
            for zone in zones:
                has_zones = True
                floor_data["has_zones"] = True
                zone_counts = floor_data["zones"].get(zone.name)
                if zone_counts is None:
                    zone_counts = defaultdict(int)
                    floor_data["zones"][zone.name] = zone_counts
                    floor_data["zone_order"].append(zone.name)
                for entry in entries:
                    zone_counts[entry.id] += counts.get(("zone", zone.id, entry.id), 0)
            box_unzoned = {
                entry.id: counts.get(("section", box.id, entry.id), 0)
                for entry in entries
            }
            if any(box_unzoned.values()):
                floor_data["unzoned_any"] = True
            for entry_id, count in box_unzoned.items():
                floor_data["unzoned"][entry_id] += count

        floor_rows: dict = defaultdict(list)
        for (building, floor), floor_data in floor_acc.items():
            for zone_name in floor_data["zone_order"]:
                floor_rows[(building, floor)].append(
                    (zone_name, dict(floor_data["zones"][zone_name]))
                )
            if not floor_data["has_zones"] or floor_data["unzoned_any"]:
                floor_rows[(building, floor)].append(
                    (
                        "(unzoned)" if floor_data["has_zones"] else "",
                        dict(floor_data["unzoned"]),
                    )
                )

        def _child_groups(parent_id):
            return [
                s for s in sections if s.parent_id == parent_id and s.geometry is None
            ]

        building_order: list = []
        for building_group in [
            s for s in sections if s.parent_id is None and s.geometry is None
        ]:
            floors = []
            if (building_group.name, "") in floor_rows:
                floors.append(("", floor_rows[(building_group.name, "")]))
            for floor_group in _child_groups(building_group.id):
                if (building_group.name, floor_group.name) in floor_rows:
                    floors.append(
                        (
                            floor_group.name,
                            floor_rows[(building_group.name, floor_group.name)],
                        )
                    )
            if floors:
                building_order.append((building_group.name, floors))
        unassigned = [
            (floor, rows)
            for (building, floor), rows in floor_rows.items()
            if building == "Unassigned"
        ]
        if unassigned:
            building_order.append(("Unassigned", unassigned))

        workbook = xlsxwriter.Workbook(self._output_path)
        ws = workbook.add_worksheet("Counts")

        header_fmt = workbook.add_format(
            {
                "bold": True,
                "align": "center",
                "valign": "vcenter",
                "border": 1,
                "bg_color": "#D9D9D9",
            }
        )
        cell_fmt = workbook.add_format(
            {"align": "center", "valign": "vcenter", "border": 1}
        )
        label_fmt = workbook.add_format({"valign": "vcenter", "border": 1})
        sub_fmt = workbook.add_format(
            {
                "bold": True,
                "align": "center",
                "valign": "vcenter",
                "border": 1,
                "bg_color": "#F2F2F2",
            }
        )
        sub_lbl = workbook.add_format(
            {"bold": True, "valign": "vcenter", "border": 1, "bg_color": "#F2F2F2"}
        )
        grand_fmt = workbook.add_format(
            {
                "bold": True,
                "align": "center",
                "valign": "vcenter",
                "border": 1,
                "bg_color": "#BDD7EE",
            }
        )
        grand_lbl = workbook.add_format(
            {"bold": True, "valign": "vcenter", "border": 1, "bg_color": "#BDD7EE"}
        )

        label_cols = ["AREA", "floor"] + (["zone"] if has_zones else [])
        first_col = len(label_cols)
        for col, label in enumerate(label_cols + [entry.label for entry in entries]):
            ws.write(0, col, label, header_fmt)

        row_vals: dict = {}

        def write_leaf(row, building, floor, zone_label, counts):
            ws.write(row, 0, building, label_fmt)
            ws.write(row, 1, floor, label_fmt)
            if has_zones:
                ws.write(row, 2, zone_label, label_fmt)
            for offset, entry in enumerate(entries):
                count = counts.get(entry.id, 0)
                ws.write(row, first_col + offset, count if count else "", cell_fmt)
            row_vals[row] = counts

        def write_total(row, label, source_rows, fmt, lbl_fmt):
            ws.merge_range(row, 0, row, first_col - 1, label, lbl_fmt)
            totals: dict = {}
            for offset, entry in enumerate(entries):
                col = first_col + offset
                cells = ",".join(
                    xl_rowcol_to_cell(src_row, col) for src_row in source_rows
                )
                val = sum(row_vals[src_row].get(entry.id, 0) for src_row in source_rows)
                ws.write_formula(row, col, f"=SUM({cells})", fmt, val)
                totals[entry.id] = val
            row_vals[row] = totals

        row = 1
        building_reps: list = []
        for building, floors in building_order:
            floor_reps: list = []
            for floor, rows in floors:
                leaf_rows: list = []
                for zone_label, counts in rows:
                    write_leaf(row, building, floor, zone_label, counts)
                    leaf_rows.append(row)
                    row += 1
                if len(leaf_rows) >= 2:
                    write_total(
                        row,
                        f"{floor} TOTAL" if floor else "TOTAL",
                        leaf_rows,
                        sub_fmt,
                        sub_lbl,
                    )
                    floor_reps.append(row)
                    row += 1
                else:
                    floor_reps.append(leaf_rows[0])
            if len(floor_reps) >= 2:
                write_total(row, f"{building} TOTAL", floor_reps, sub_fmt, sub_lbl)
                building_reps.append(row)
                row += 1
            else:
                building_reps.append(floor_reps[0])

        if building_reps:
            write_total(row, "GRAND TOTAL", building_reps, grand_fmt, grand_lbl)
        else:
            ws.merge_range(row, 0, row, first_col - 1, "GRAND TOTAL", grand_lbl)
            for offset in range(len(entries)):
                ws.write(row, first_col + offset, 0, grand_fmt)

        ws.set_column(0, 0, 18)
        ws.set_column(1, first_col - 1, 14)
        if entries:
            ws.set_column(first_col, first_col + len(entries) - 1, 12)
        ws.freeze_panes(1, first_col)

        workbook.close()


class AddMarker(Command):
    def __init__(self, entry: LegendEntry, page: Page, x: int, y: int, w: int, h: int):
        self._entry = entry
        self._entry_id = entry.id
        self._page = page
        self._marker = Marker(
            legend_entry_id=entry.id, page_id=page.id, x=x, y=y, w=w, h=h
        )

    def execute(self, project, session):
        self._page.markers.append(self._marker)
        session.add(self._marker)
        session.flush()

    def undo(self, project, session):
        self._page.markers.remove(self._marker)
        session.delete(self._marker)
        session.flush()
        make_transient(self._marker)
        self._marker.id = None

    def references_entry(self, entry_id: int) -> bool:
        return self._entry_id == entry_id

    def notify(self, project):
        project.notify_markers_changed()


class DeleteMarker(Command):
    def __init__(self, marker: Marker, page: Page):
        self._marker = marker
        self._entry_id = marker.legend_entry_id
        self._page = page

    def execute(self, project, session):
        self._page.markers.remove(self._marker)
        session.delete(self._marker)

    def undo(self, project, session):
        make_transient(self._marker)
        self._marker.id = None
        self._page.markers.append(self._marker)
        session.add(self._marker)
        session.flush()

    def references_entry(self, entry_id: int) -> bool:
        return self._entry_id == entry_id

    def notify(self, project):
        project.notify_markers_changed()


class AddZone(Command):
    def __init__(self, page: Page, name: str, points: list):
        self._page = page
        self._zone = Zone(page_id=page.id, name=name, geometry=json.dumps(points))

    def execute(self, project, session):
        self._page.zones.append(self._zone)
        session.add(self._zone)
        session.flush()

    def undo(self, project, session):
        self._page.zones.remove(self._zone)
        session.delete(self._zone)
        session.flush()
        make_transient(self._zone)
        self._zone.id = None

    def notify(self, project):
        project.notify_zones_changed()


class DeleteZone(Command):
    def __init__(self, zone: Zone, page: Page):
        self._zone = zone
        self._page = page

    def execute(self, project, session):
        self._page.zones.remove(self._zone)
        session.delete(self._zone)

    def undo(self, project, session):
        make_transient(self._zone)
        self._zone.id = None
        self._page.zones.append(self._zone)
        session.add(self._zone)
        session.flush()

    def notify(self, project):
        project.notify_zones_changed()


class AddSectionNode(Command):
    def __init__(self, name: str, parent: Section | None = None):
        self._parent = parent
        self._section = Section(name=name)

    def execute(self, project, session):
        if self._parent is not None:
            self._parent.children.append(self._section)
        session.add(self._section)
        session.flush()
        project.sections.append(self._section)

    def undo(self, project, session):
        if self._parent is not None:
            self._parent.children.remove(self._section)
        project.sections.remove(self._section)
        session.delete(self._section)
        session.flush()
        make_transient(self._section)
        self._section.id = None

    def notify(self, project):
        project.notify_sections_changed()


class AddSectionBox(Command):
    def __init__(
        self, page: Page, points: list, name: str = "", parent: Section | None = None
    ):
        self._page = page
        self._parent = parent
        self._section = Section(name=name, geometry=json.dumps(points))

    @property
    def section(self) -> Section:
        return self._section

    def execute(self, project, session):
        self._page.sections.append(self._section)
        if self._parent is not None:
            self._parent.children.append(self._section)
        session.add(self._section)
        session.flush()
        project.sections.append(self._section)

    def undo(self, project, session):
        self._page.sections.remove(self._section)
        if self._parent is not None:
            self._parent.children.remove(self._section)
        project.sections.remove(self._section)
        session.delete(self._section)
        session.flush()
        make_transient(self._section)
        self._section.id = None

    def notify(self, project):
        project.notify_sections_changed()


class RenameSection(Task):
    def __init__(self, section: Section, name: str):
        self._section = section
        self._name = name

    def execute(self, project, session):
        self._section.name = self._name
        session.flush()

    def notify(self, project):
        project.notify_sections_changed()


class AssignSection(Command):
    def __init__(self, section: Section, parent: Section | None):
        self._section = section
        self._new_parent = parent
        self._old_parent = None

    def execute(self, project, session):
        self._old_parent = self._section.parent
        if self._old_parent is not None:
            self._old_parent.children.remove(self._section)
        if self._new_parent is not None:
            self._new_parent.children.append(self._section)
        else:
            self._section.parent_id = None
        session.flush()

    def undo(self, project, session):
        if self._new_parent is not None:
            self._new_parent.children.remove(self._section)
        if self._old_parent is not None:
            self._old_parent.children.append(self._section)
        else:
            self._section.parent_id = None
        session.flush()

    def notify(self, project):
        project.notify_sections_changed()


class DeleteSection(Command):
    def __init__(self, section: Section):
        self._section = section
        self._parent = None
        self._page = None
        self._children: list[Section] = []

    def execute(self, project, session):
        self._parent = self._section.parent
        self._page = self._section.page
        self._children = list(self._section.children)
        for child in self._children:
            self._section.children.remove(child)
            if self._parent is not None:
                self._parent.children.append(child)
        if self._parent is not None:
            self._parent.children.remove(self._section)
        if self._page is not None:
            self._page.sections.remove(self._section)
        project.sections.remove(self._section)
        session.delete(self._section)
        session.flush()

    def undo(self, project, session):
        make_transient(self._section)
        self._section.id = None
        if self._page is not None:
            self._page.sections.append(self._section)
        if self._parent is not None:
            self._parent.children.append(self._section)
        for child in self._children:
            if self._parent is not None:
                self._parent.children.remove(child)
            self._section.children.append(child)
        session.add(self._section)
        session.flush()
        project.sections.append(self._section)

    def notify(self, project):
        project.notify_sections_changed()


class AssignBoxToGroup(Command):
    def __init__(self, box: Section, building: str, floor: str = ""):
        self._box = box
        self._building = building.strip()
        self._floor = floor.strip()
        self._old_parent: Section | None = None
        self._created: list[Section] = []

    def _siblings(self, project, parent):
        if parent is not None:
            return parent.children
        return [s for s in project.sections if s.parent_id is None]

    def _find_or_create(self, project, session, name, parent):
        for s in self._siblings(project, parent):
            if not s.is_box and s.name == name:
                return s
        node = Section(name=name)
        if parent is not None:
            parent.children.append(node)
        session.add(node)
        session.flush()
        project.sections.append(node)
        self._created.append(node)
        return node

    def execute(self, project, session):
        self._old_parent = self._box.parent
        self._created = []
        target = self._find_or_create(project, session, self._building, None)
        if self._floor:
            target = self._find_or_create(project, session, self._floor, target)
        if self._box.parent is not None:
            self._box.parent.children.remove(self._box)
        target.children.append(self._box)
        session.flush()

    def undo(self, project, session):
        if self._box.parent is not None:
            self._box.parent.children.remove(self._box)
        if self._old_parent is not None:
            self._old_parent.children.append(self._box)
        else:
            self._box.parent_id = None
        for node in reversed(self._created):
            if node.parent is not None:
                node.parent.children.remove(node)
            project.sections.remove(node)
            session.delete(node)
        session.flush()
        for node in self._created:
            make_transient(node)
            node.id = None
        self._created = []

    def notify(self, project):
        project.notify_sections_changed()


class TaskWorker(QObject):
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, task, payload, engine):
        super().__init__()
        self._task = task
        self._payload = payload
        self._engine = engine
        self.state = ProgressState()
        self.result = None
        self.ok = False

    def run(self):
        try:
            self.result = self._task.run(self._payload, self._engine, self.state)
            self.ok = True
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.finished.emit()


class ApplyCount(Command):
    def __init__(self, page: Page, entry_ids: list[int], results: list):
        self._page = page
        self._entry_ids = entry_ids
        self._results = results
        self._added: list[Marker] = []
        self._removed: list[Marker] = []

    def execute(self, project, session):
        self._removed = [
            m
            for m in list(self._page.markers)
            if m.source == "auto" and m.legend_entry_id in self._entry_ids
        ]
        for m in self._removed:
            if m in self._page.markers:
                self._page.markers.remove(m)
            if m in session:
                session.delete(m)
        session.flush()
        self._added = []
        for entry_id, x, y, w, h, score in self._results:
            marker = Marker(
                legend_entry_id=entry_id,
                page_id=self._page.id,
                x=x,
                y=y,
                w=w,
                h=h,
                score=score,
                source="auto",
            )
            self._page.markers.append(marker)
            session.add(marker)
            self._added.append(marker)
        session.flush()

    def undo(self, project, session):
        for m in self._added:
            if m in self._page.markers:
                self._page.markers.remove(m)
            if m in session:
                session.delete(m)
        session.flush()
        for m in self._added:
            make_transient(m)
            m.id = None
        for m in self._removed:
            make_transient(m)
            m.id = None
            if m not in self._page.markers:
                self._page.markers.append(m)
            session.add(m)
        session.flush()

    def references_entry(self, entry_id: int) -> bool:
        return entry_id in self._entry_ids

    def notify(self, project):
        project.mark_counted(self._page.id, self._entry_ids)
        project.notify_markers_changed()

    def undo_notify(self, project):
        project.mark_uncounted(self._page.id, self._entry_ids)
        project.notify_markers_changed()


class CountSymbols(AsyncTask):
    def __init__(self, page_id: int, entry_ids: list[int], bg_on: bool = False):
        self._page_id = page_id
        self._entry_ids = entry_ids
        self._bg_on = bg_on

    def prepare(self, project, session):
        entries_data = []
        for entry_id in self._entry_ids:
            entry = session.get(LegendEntry, entry_id)
            templates = []
            for sample in entry.samples:
                if not sample.template_data:
                    continue
                img = cv2.imdecode(
                    np.frombuffer(sample.image_data, np.uint8), cv2.IMREAD_COLOR
                )
                sample_h, sample_w = img.shape[:2]
                templates.append((sample.template_data, sample_w, sample_h))
            entries_data.append((entry_id, entry.label, templates))
        manual_by_entry = {}
        manual_markers = (
            session.execute(
                select(Marker).where(
                    Marker.page_id == self._page_id,
                    Marker.source == "manual",
                    Marker.legend_entry_id.in_(self._entry_ids),
                )
            )
            .scalars()
            .all()
        )
        for marker in manual_markers:
            manual_by_entry.setdefault(marker.legend_entry_id, []).append(
                (marker.x, marker.y, marker.w, marker.h)
            )
        page = session.get(Page, self._page_id)
        drawing = page.drawing
        bg_on = self._bg_on and drawing.pdf_nobg_data is not None
        pdf_bytes = drawing.pdf_nobg_data if bg_on else drawing.pdf_data
        return (
            entries_data,
            manual_by_entry,
            drawing.id,
            pdf_bytes,
            page.page_index,
            bg_on,
        )

    def run(self, payload, engine, progress):
        entries_data, manual_by_entry, drawing_id, pdf_bytes, page_index, bg_on = (
            payload
        )
        progress.label = "Reading page geometry…"
        ink_index = ink_index_for(drawing_id, page_index, pdf_bytes, bg_on)
        scale = DPI / 72.0
        work = []
        for entry_idx, (entry_id, label, templates) in enumerate(entries_data):
            for sample_idx, (data, sample_w, sample_h) in enumerate(templates):
                tmpl_segs = vecmatch.deserialize(data)
                if len(tmpl_segs) < 2:
                    continue
                for segs in (tmpl_segs, vecmatch.reflect_segs(tmpl_segs)):
                    work.append(
                        (
                            entry_id,
                            entry_idx,
                            label,
                            sample_idx,
                            len(templates),
                            segs,
                            sample_w,
                            sample_h,
                        )
                    )
        total = len(work) * 1000
        cands = []
        for work_idx, (
            entry_id,
            entry_idx,
            label,
            sample_idx,
            sample_count,
            segs,
            sample_w,
            sample_h,
        ) in enumerate(work):
            text = f"{label} - symbol {entry_idx + 1} of {len(entries_data)}"
            if sample_count > 1:
                text += f", sample {sample_idx + 1} of {sample_count}"
            progress.label = text
            progress.counter = "looking for candidate spots…"
            progress(work_idx * 1000, total)

            def tick(done, spots, base=work_idx * 1000):
                progress.counter = f"checked {done:,} of {spots:,} spots"
                progress(base + done * 1000 // spots, total)

            for cand in vecmatch.match(ink_index, vecmatch.build_template(segs), tick):
                cand["entry_id"] = entry_id
                cand["sample_w"] = sample_w
                cand["sample_h"] = sample_h
                cands.append(cand)
        if total:
            progress.label = "Settling overlaps…"
            progress.counter = ""
            progress(total, total)
        kept = vecmatch.arbitrate(cands)
        if kept:
            progress.label = "Verifying exact geometry…"
            vecmatch.verify_exact(
                kept, segments_for(drawing_id, page_index, pdf_bytes, bg_on)
            )
            by_entry = defaultdict(list)
            for cand in kept:
                by_entry[cand["entry_id"]].append(cand)
            kept = []
            for entry_cands in by_entry.values():
                good, demoted = vecmatch.stamp_filter(entry_cands)
                kept.extend(good)
        results = []
        for cand in kept:
            entry_id = cand["entry_id"]
            w = max(round(cand["sample_w"] * 1.1), 1)
            h = max(round(cand["sample_h"] * 1.1), 1)
            x1 = round(cand["cx"] * scale - w / 2)
            y1 = round(cand["cy"] * scale - h / 2)
            if any(
                x1 < manual_x + manual_w
                and x1 + w > manual_x
                and y1 < manual_y + manual_h
                and y1 + h > manual_y
                for (manual_x, manual_y, manual_w, manual_h) in manual_by_entry.get(
                    entry_id, []
                )
            ):
                continue
            results.append((entry_id, x1, y1, w, h, cand["score"]))
        return results

    def apply(self, project, session, result):
        page = project.active_page
        if page is None or page.id != self._page_id:
            page = session.get(Page, self._page_id)
        return ApplyCount(page, self._entry_ids, result)
