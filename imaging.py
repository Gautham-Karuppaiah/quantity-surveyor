from io import BytesIO

import cv2
import fitz
import numpy as np
import pikepdf
from pikepdf import TokenFilter, TokenType
from PyQt6.QtGui import QPixmap, QImage

DPI = 450
PREVIEW_MAX_PX = 1600
WHITE_THRESHOLD = 240


def remove_border(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    binary = (img.min(axis=2) < WHITE_THRESHOLD).astype(np.uint8) * 255
    flood = binary.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    for x in range(w):
        if flood[0, x] == 255:
            cv2.floodFill(flood, flood_mask, (x, 0), 128, flags=8)
        if flood[h - 1, x] == 255:
            cv2.floodFill(flood, flood_mask, (x, h - 1), 128, flags=8)
    for y in range(h):
        if flood[y, 0] == 255:
            cv2.floodFill(flood, flood_mask, (0, y), 128, flags=8)
        if flood[y, w - 1] == 255:
            cv2.floodFill(flood, flood_mask, (w - 1, y), 128, flags=8)
    result = img.copy()
    result[flood == 128] = 255
    return result


def tight_crop(img: np.ndarray, pad: int = 4) -> np.ndarray:
    mask = img.min(axis=2) < WHITE_THRESHOLD
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return img
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    h, w = img.shape[:2]
    rmin = max(0, rmin - pad)
    rmax = min(h - 1, rmax + pad)
    cmin = max(0, cmin - pad)
    cmax = min(w - 1, cmax + pad)
    return img[rmin : rmax + 1, cmin : cmax + 1]


def qpixmap_to_bgr(pixmap: QPixmap) -> np.ndarray:
    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
    w, h = qimg.width(), qimg.height()
    stride = qimg.bytesPerLine()
    ptr = qimg.bits()
    ptr.setsize(h * stride)
    arr = (
        np.frombuffer(ptr, dtype=np.uint8)
        .reshape((h, stride))[:, : w * 3]
        .reshape((h, w, 3))
        .copy()
    )
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_qpixmap(arr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def thicken_lines(pixmap: QPixmap) -> QPixmap:
    arr = qpixmap_to_bgr(pixmap)
    # arr = cv2.erode(arr, np.ones((2, 2), np.uint8))
    return bgr_to_qpixmap(arr)


def render_page_bgr(pdf_bytes: bytes, page_index: int, dpi: int = DPI) -> np.ndarray:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc[page_index]
        fitz.TOOLS.set_aa_level(8)
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
        img = (
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, 3)
            .copy()
        )
    finally:
        doc.close()
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def render_preview_bytes(
    doc: fitz.Document, page_index: int, max_px: int = PREVIEW_MAX_PX
) -> bytes:
    page = doc[page_index]
    scale = max_px / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    img = (
        np.frombuffer(pix.samples, dtype=np.uint8)
        .reshape(pix.height, pix.width, 3)
        .copy()
    )
    _, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def render_pdf_clip(
    pdf_bytes: bytes,
    page_index: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    dpi: int = DPI,
) -> QPixmap:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc[page_index]
        fitz.TOOLS.set_aa_level(8)
        pix = page.get_pixmap(
            matrix=fitz.Matrix(dpi / 72, dpi / 72),
            clip=fitz.Rect(x0, y0, x1, y1),
            alpha=False,
        )
        qimg = QImage(
            pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888
        ).copy()
    finally:
        doc.close()
    return QPixmap.fromImage(qimg)


def pixmap_from_bytes(data: bytes) -> QPixmap:
    pixmap = QPixmap()
    pixmap.loadFromData(data)
    return pixmap


NUM = (TokenType.integer, TokenType.real)
PATH_OPS = {b"m", b"l", b"c", b"v", b"y", b"re", b"h"}
PAINT_OPS = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*", b"n"}
CLIP_OPS = {b"W", b"W*"}
STROKE_PAINT = {b"S", b"s"}
FILL_PAINT = {b"f", b"F", b"f*"}
BOTH_PAINT = {b"B", b"B*", b"b", b"b*"}


def is_grey(c):
    if c is None:
        return False
    mx, mn = max(c), min(c)
    return (mx - mn) <= 0.06 and 0.18 < mx < 0.97


def fval(tok):
    try:
        return float(tok.raw_value)
    except Exception:
        return 0.0


class GreyDrop(TokenFilter):
    def __init__(self):
        super().__init__()
        self.stroke = None
        self.fill = None
        self.stack = []
        self.run = []
        self.path = []
        self.is_clip = False

    def nums(self, run):
        return [fval(t) for t in run if t.type_ in NUM]

    def handle_token(self, tok):
        if tok.type_ != TokenType.word:
            self.run.append(tok)
            return []
        op = tok.raw_value
        run, self.run = self.run, []

        if op in PATH_OPS:
            self.path += run + [tok]
            return []
        if op in CLIP_OPS:
            self.is_clip = True
            self.path += run + [tok]
            return []
        if op in PAINT_OPS:
            emit = self.path + run + [tok]
            self.path = []
            clip = self.is_clip
            self.is_clip = False
            if clip:
                return emit
            if op in STROKE_PAINT:
                col = self.stroke
            elif op in FILL_PAINT:
                col = self.fill
            elif op in BOTH_PAINT:
                col = self.fill if is_grey(self.fill) else self.stroke
            else:
                col = None
            if op == b"n" or is_grey(col):
                return []
            return emit

        n = self.nums(run)
        if op == b"RG" and len(n) >= 3:
            self.stroke = tuple(n[-3:])
        elif op == b"rg" and len(n) >= 3:
            self.fill = tuple(n[-3:])
        elif op == b"G" and n:
            self.stroke = (n[-1],) * 3
        elif op == b"g" and n:
            self.fill = (n[-1],) * 3
        elif op == b"K" and len(n) >= 4:
            c, m, y, k = n[-4:]
            self.stroke = tuple(min(1, (1 - x) * (1 - k)) for x in (c, m, y))
        elif op == b"k" and len(n) >= 4:
            c, m, y, k = n[-4:]
            self.fill = tuple(min(1, (1 - x) * (1 - k)) for x in (c, m, y))
        elif op == b"q":
            self.stack.append((self.stroke, self.fill))
        elif op == b"Q":
            if self.stack:
                self.stroke, self.fill = self.stack.pop()

        flushed = self.path
        self.path = []
        self.is_clip = False
        return flushed + run + [tok]


def remove_background(pdf_bytes: bytes) -> bytes:
    pdf = pikepdf.open(BytesIO(pdf_bytes))
    for page in pdf.pages:
        page.add_content_token_filter(GreyDrop())
    out = BytesIO()
    pdf.save(out)
    return out.getvalue()
