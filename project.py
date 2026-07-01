from collections import deque

from PyQt6.QtCore import QObject, pyqtSignal

from models import Drawing, Page, LegendEntry, Section


class Project(QObject):
    legend_entries_changed = pyqtSignal()
    legend_reset = pyqtSignal()
    legend_entry_inserted = pyqtSignal(int)
    legend_entry_about_to_be_removed = pyqtSignal(int)
    legend_entry_removed = pyqtSignal()
    legend_sample_inserted = pyqtSignal(object, int)
    legend_sample_about_to_be_removed = pyqtSignal(object, int)
    legend_sample_removed = pyqtSignal()
    legend_entry_renamed = pyqtSignal(object)
    template_previewed = pyqtSignal(object, object)
    active_page_changed = pyqtSignal()
    active_drawing_changed = pyqtSignal()
    active_legend_entry_changed = pyqtSignal()
    drawings_changed = pyqtSignal()
    markers_changed = pyqtSignal()
    zones_changed = pyqtSignal()
    sections_changed = pyqtSignal()
    pages_changed = pyqtSignal()

    MAX_RESIDENT_PAGES = 3

    def __init__(self):
        super().__init__()
        self._legend_entries: list[LegendEntry] = []
        self._active_page: Page | None = None
        self._active_drawing: Drawing | None = None
        self._active_legend_entry: LegendEntry | None = None
        self.drawings: list[Drawing] = []
        self.sections: list[Section] = []
        self._resident_pages: deque[Page] = deque()
        self._clean_counts: set[tuple[int, int]] = set()

    @property
    def active_legend_entry(self):
        return self._active_legend_entry

    @active_legend_entry.setter
    def active_legend_entry(self, entry: "LegendEntry | None"):
        self._active_legend_entry = entry
        self.active_legend_entry_changed.emit()

    @property
    def active_drawing(self):
        return self._active_drawing

    @active_drawing.setter
    def active_drawing(self, drawing: Drawing | None):
        self._active_drawing = drawing
        self.active_drawing_changed.emit()

    @property
    def legend_entries(self):
        return self._legend_entries

    @property
    def active_page(self):
        return self._active_page

    @active_page.setter
    def active_page(self, page: Page | None):
        self._active_page = page
        if page is not None:
            self._track_resident(page)
        self.active_page_changed.emit()

    def _track_resident(self, page: Page):
        try:
            self._resident_pages.remove(page)
        except ValueError:
            pass
        self._resident_pages.append(page)
        while len(self._resident_pages) > self.MAX_RESIDENT_PAGES:
            self._resident_pages.popleft().pixmap = None

    def add_drawing(self, drawing: Drawing):
        self.drawings.append(drawing)
        self.drawings_changed.emit()

    def notify_legend_reset(self):
        self.legend_reset.emit()
        self.legend_entries_changed.emit()

    def notify_legend_entry_inserted(self, row: int):
        self.legend_entry_inserted.emit(row)
        self.legend_entries_changed.emit()

    def notify_legend_entry_about_to_be_removed(self, row: int):
        self.legend_entry_about_to_be_removed.emit(row)

    def notify_legend_entry_removed(self):
        self.legend_entry_removed.emit()
        self.legend_entries_changed.emit()

    def notify_legend_sample_inserted(self, entry: "LegendEntry", row: int):
        self.legend_sample_inserted.emit(entry, row)
        self.legend_entries_changed.emit()

    def notify_legend_sample_about_to_be_removed(self, entry: "LegendEntry", row: int):
        self.legend_sample_about_to_be_removed.emit(entry, row)

    def notify_legend_sample_removed(self):
        self.legend_sample_removed.emit()
        self.legend_entries_changed.emit()

    def notify_legend_entry_renamed(self, entry: "LegendEntry"):
        self.legend_entry_renamed.emit(entry)
        self.legend_entries_changed.emit()

    def notify_template_previewed(self, inside, edge):
        self.template_previewed.emit(inside, edge)

    def count_dirty(self, page_id: int, entry_id: int) -> bool:
        return (page_id, entry_id) not in self._clean_counts

    def mark_counted(self, page_id: int, entry_ids: list[int]):
        for entry_id in entry_ids:
            self._clean_counts.add((page_id, entry_id))

    def mark_uncounted(self, page_id: int, entry_ids: list[int]):
        for entry_id in entry_ids:
            self._clean_counts.discard((page_id, entry_id))

    def invalidate_entry_counts(self, entry_id: int):
        self._clean_counts = {p for p in self._clean_counts if p[1] != entry_id}

    def invalidate_page_counts(self, page_id: int):
        self._clean_counts = {p for p in self._clean_counts if p[0] != page_id}

    def add_section(self, section: Section):
        self.sections.append(section)
        self.sections_changed.emit()

    def notify_markers_changed(self):
        self.markers_changed.emit()

    def notify_zones_changed(self):
        self.zones_changed.emit()

    def notify_sections_changed(self):
        self.sections_changed.emit()

    def notify_pages_changed(self):
        self.pages_changed.emit()

    def notify_drawings_changed(self):
        self.drawings_changed.emit()
