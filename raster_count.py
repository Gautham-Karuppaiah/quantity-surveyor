from __future__ import annotations

import cv2
import numpy as np
from sqlalchemy import select

from models import LegendEntry, Marker, Page
from imaging import render_page_bgr
from tasks import AsyncTask, ApplyCount


class RasterCountSymbols(AsyncTask):
    THRESHOLD = 0.6
    COLOR_SAT_MIN = 30
    HUE_TOLERANCE = 12
    MIN_BLOB_AREA = 16

    def __init__(self, page_id: int, entry_ids: list[int]):
        self._page_id = page_id
        self._entry_ids = entry_ids

    def prepare(self, project, session):
        entries_data = []
        for entry_id in self._entry_ids:
            entry = session.get(LegendEntry, entry_id)
            samples = [(s.image, s.mask) for s in entry.samples]
            entries_data.append((entry_id, samples))
        manual_by_entry = {}
        rows = (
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
        for m in rows:
            manual_by_entry.setdefault(m.legend_entry_id, []).append(
                (m.x, m.y, m.w, m.h)
            )
        page = session.get(Page, self._page_id)
        return (entries_data, manual_by_entry, page.drawing.pdf_data, page.page_number)

    def run(self, payload, engine, progress):
        entries_data, manual_by_entry, pdf_bytes, page_index = payload
        page_bgr = render_page_bgr(pdf_bytes, page_index)
        ph, pw = page_bgr.shape[:2]
        total = len(entries_data)
        results = []
        for i, (entry_id, samples) in enumerate(entries_data):
            manual_boxes = manual_by_entry.get(entry_id, [])
            patches = self._color_patches(samples, page_bgr, pw, ph)
            all_boxes = []
            for image, mask in samples:
                rotations = [image] + [
                    cv2.rotate(image, f)
                    for f in (
                        cv2.ROTATE_90_CLOCKWISE,
                        cv2.ROTATE_180,
                        cv2.ROTATE_90_COUNTERCLOCKWISE,
                    )
                ]
                for rot in rotations:
                    rh, rw = rot.shape[:2]
                    for px, py, patch in patches:
                        if patch.shape[0] < rh or patch.shape[1] < rw:
                            continue
                        result = cv2.matchTemplate(patch, rot, cv2.TM_CCOEFF_NORMED)
                        _, result_bin = cv2.threshold(
                            result, self.THRESHOLD, 255, cv2.THRESH_BINARY
                        )
                        cnts, _ = cv2.findContours(
                            result_bin.astype(np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        for cnt in cnts:
                            x, y, w, h = cv2.boundingRect(cnt)
                            cx = min(x + w // 2, result.shape[1] - 1)
                            cy = min(y + h // 2, result.shape[0] - 1)
                            all_boxes.append(
                                (
                                    px + x,
                                    py + y,
                                    px + x + rw,
                                    py + y + rh,
                                    float(result[cy, cx]),
                                )
                            )
            for x1, y1, x2, y2, score in self._nms(all_boxes):
                if any(
                    x1 < mx + mw and x2 > mx and y1 < my + mh and y2 > my
                    for (mx, my, mw, mh) in manual_boxes
                ):
                    continue
                results.append((entry_id, x1, y1, x2 - x1, y2 - y1, score))
            progress(i + 1, total)
        return results

    def apply(self, project, session, result):
        page = project.active_page
        if page is None or page.id != self._page_id:
            page = session.get(Page, self._page_id)
        return ApplyCount(page, self._entry_ids, result)

    def _color_patches(self, samples, page_bgr, pw, ph):
        dominant_hue, dominant_sat = self._dominant_color(samples)
        if dominant_sat < self.COLOR_SAT_MIN:
            return [(0, 0, page_bgr)]
        tw = max(image.shape[1] for image, mask in samples)
        th = max(image.shape[0] for image, mask in samples)
        page_hsv = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2HSV)
        hue = dominant_hue
        lo1 = np.array(
            [max(hue - self.HUE_TOLERANCE, 0), self.COLOR_SAT_MIN, 30], dtype=np.uint8
        )
        hi1 = np.array([min(hue + self.HUE_TOLERANCE, 179), 255, 255], dtype=np.uint8)
        color_mask = cv2.inRange(page_hsv, lo1, hi1)
        if hue - self.HUE_TOLERANCE < 0:
            lo2 = np.array(
                [179 + hue - self.HUE_TOLERANCE, self.COLOR_SAT_MIN, 30], dtype=np.uint8
            )
            color_mask = cv2.bitwise_or(
                color_mask,
                cv2.inRange(page_hsv, lo2, np.array([179, 255, 255], dtype=np.uint8)),
            )
        elif hue + self.HUE_TOLERANCE > 179:
            hi2 = np.array([hue + self.HUE_TOLERANCE - 179, 255, 255], dtype=np.uint8)
            color_mask = cv2.bitwise_or(
                color_mask,
                cv2.inRange(
                    page_hsv, np.array([0, self.COLOR_SAT_MIN, 30], dtype=np.uint8), hi2
                ),
            )
        cnts, _ = cv2.findContours(
            color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        rects = [
            [x, y, x + w, y + h]
            for cnt in cnts
            for x, y, w, h in [cv2.boundingRect(cnt)]
            if w * h >= self.MIN_BLOB_AREA
        ]
        if not rects:
            return [(0, 0, page_bgr)]
        merged = self._merge_rects(rects, tw, th)
        return [
            (
                max(x1 - tw, 0),
                max(y1 - th, 0),
                page_bgr[
                    max(y1 - th, 0) : min(y2 + th, ph),
                    max(x1 - tw, 0) : min(x2 + tw, pw),
                ],
            )
            for x1, y1, x2, y2 in merged
        ]

    def _dominant_color(self, samples):
        all_fg = []
        for image, mask in samples:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            fg = (
                hsv[mask > 0]
                if mask is not None and mask.shape == image.shape[:2]
                else hsv.reshape(-1, 3)
            )
            all_fg.append(fg)
        fg = np.concatenate(all_fg) if all_fg else np.empty((0, 3), dtype=np.uint8)
        if len(fg) == 0:
            return 0, 0
        sat = fg[:, 1].astype(float)
        weights = sat / (sat.sum() + 1e-6)
        return int(np.average(fg[:, 0], weights=weights)), int(fg[:, 1].mean())

    def _merge_rects(self, rects, tw, th):
        changed = True
        while changed:
            changed = False
            merged = []
            used = [False] * len(rects)
            for i, a in enumerate(rects):
                if used[i]:
                    continue
                ax1, ay1, ax2, ay2 = a
                for j, b in enumerate(rects):
                    if i == j or used[j]:
                        continue
                    bx1, by1, bx2, by2 = b
                    if (
                        ax2 + tw >= bx1
                        and bx2 + tw >= ax1
                        and ay2 + th >= by1
                        and by2 + th >= ay1
                    ):
                        ax1, ay1 = min(ax1, bx1), min(ay1, by1)
                        ax2, ay2 = max(ax2, bx2), max(ay2, by2)
                        used[j] = True
                        changed = True
                merged.append([ax1, ay1, ax2, ay2])
                used[i] = True
            rects = merged
        return rects

    def _nms(self, boxes, overlap=0.3):
        if not boxes:
            return []
        boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        kept = []
        for box in boxes:
            x1, y1, x2, y2 = box[:4]
            for kb in kept:
                kx1, ky1, kx2, ky2 = kb[:4]
                ix1, iy1 = max(x1, kx1), max(y1, ky1)
                ix2, iy2 = min(x2, kx2), min(y2, ky2)
                if (
                    ix2 > ix1
                    and iy2 > iy1
                    and (ix2 - ix1) * (iy2 - iy1) / ((x2 - x1) * (y2 - y1)) > overlap
                ):
                    break
            else:
                kept.append(box)
        return kept
