import math
import threading
from collections import OrderedDict

import fitz
import pypdfium2 as pdfium
from PyQt6.QtCore import QRectF, QObject, QRunnable, pyqtSignal
from PyQt6.QtGui import QImage

import vecmatch
from imaging import DPI

PX_PER_PT = DPI / 72
TILE = 512
PREFETCH = 1
CACHE_BUDGET = 2 * 1024**3

_lock = threading.Lock()


def level_for(target: float) -> float:
    return 2.0 ** max(0, math.ceil(math.log2(max(target, 1e-6))))


def tile_box(page_w: float, page_h: float, level: float, col: int, row: int):
    tp = TILE / level
    x0, y0 = col * tp, row * tp
    return x0, y0, min(x0 + tp, page_w), min(y0 + tp, page_h)


def tile_rect(page_w: float, page_h: float, level: float, col: int, row: int) -> QRectF:
    x0, y0, x1, y1 = tile_box(page_w, page_h, level, col, row)
    return QRectF(
        x0 * PX_PER_PT, y0 * PX_PER_PT, (x1 - x0) * PX_PER_PT, (y1 - y0) * PX_PER_PT
    )


class TileCache:
    def __init__(self, budget: int = CACHE_BUDGET):
        self._cache: OrderedDict = OrderedDict()
        self._bytes = 0
        self._budget = budget

    def get(self, key):
        img = self._cache.get(key)
        if img is not None:
            self._cache.move_to_end(key)
        return img

    def put(self, key, img: QImage):
        if key in self._cache:
            return
        self._cache[key] = img
        self._bytes += img.sizeInBytes()
        while self._bytes > self._budget and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            self._bytes -= old.sizeInBytes()

    def evict_pages(self, page_ids):
        ids = set(page_ids)
        for key in [k for k in self._cache if k[0] in ids]:
            self._bytes -= self._cache.pop(key).sizeInBytes()


tile_cache = TileCache()

_docs: dict = {}

_seg_cache: dict = {}

_ink_index_cache: dict = {}


def _doc_for(drawing_id: int, pdf_bytes: bytes, bg_on: bool):
    key = (drawing_id, bg_on)
    if key not in _docs:
        _docs[key] = (pdfium.PdfDocument(pdf_bytes), pdf_bytes)
    return _docs[key][0]


def segments_for(
    drawing_id: int, page_index: int, pdf_bytes: bytes, bg_on: bool = False
):
    key = (drawing_id, page_index, bg_on)
    segs = _seg_cache.get(key)
    if segs is None:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        segs = vecmatch.extract_segments(doc[page_index])
        _seg_cache[key] = segs
    return segs


def ink_index_for(
    drawing_id: int, page_index: int, pdf_bytes: bytes, bg_on: bool = False
):
    key = (drawing_id, page_index, bg_on, vecmatch.DOT_SAMPLE_SPACING_PT, vecmatch.INK_GRID_CELL_PT)
    ink_index = _ink_index_cache.get(key)
    if ink_index is None:
        segs = segments_for(drawing_id, page_index, pdf_bytes, bg_on)
        ink_index = vecmatch.build_ink_index(segs)
        _ink_index_cache[key] = ink_index
    return ink_index


def evict_drawing(drawing_id: int, page_ids):
    tile_cache.evict_pages(page_ids)
    for key in [k for k in _seg_cache if k[0] == drawing_id]:
        del _seg_cache[key]
    for key in [k for k in _ink_index_cache if k[0] == drawing_id]:
        del _ink_index_cache[key]
    for bg in (False, True):
        _docs.pop((drawing_id, bg), None)


def close_all():
    for doc, _ in _docs.values():
        doc.close()
    _docs.clear()


class PageSource:
    def __init__(
        self,
        page_id: int,
        drawing_id: int,
        page_index: int,
        pdf_bytes: bytes,
        bg_on: bool = False,
    ):
        self.page_id = page_id
        self.page_index = page_index
        self.bg_on = bg_on
        self.pdf_bytes = pdf_bytes
        self._doc = _doc_for(drawing_id, pdf_bytes, bg_on)
        self._page = self._doc[page_index]
        self.page_w, self.page_h = self._page.get_size()
        self.scene_w = self.page_w * PX_PER_PT
        self.scene_h = self.page_h * PX_PER_PT

    def render(self, level: float, col: int, row: int) -> QImage:
        x0, y0, x1, y1 = tile_box(self.page_w, self.page_h, level, col, row)
        crop = (x0, self.page_h - y1, self.page_w - x1, y0)
        with _lock:
            bmp = self._page.render(scale=level, crop=crop, rev_byteorder=True)
            arr = bmp.to_numpy()
            h, w, ch = arr.shape
            data = arr.tobytes()
        fmt = QImage.Format.Format_RGBA8888 if ch == 4 else QImage.Format.Format_RGB888
        return QImage(data, w, h, w * ch, fmt).copy()


class TileSignals(QObject):
    done = pyqtSignal(tuple, QImage)


class TileWorker(QRunnable):
    def __init__(self, source: PageSource, key: tuple, signals: TileSignals):
        super().__init__()
        self._source = source
        self._key = key
        self._signals = signals

    def run(self):
        _, _, level, col, row = self._key
        try:
            img = self._source.render(level, col, row)
        except Exception:
            img = QImage()
        self._signals.done.emit(self._key, img)
