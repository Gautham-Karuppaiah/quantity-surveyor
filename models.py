import json
import os
import sqlite3
from collections import deque
from datetime import datetime

import numpy as np
from sqlalchemy import create_engine, select, func, LargeBinary, ForeignKey, event
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    Session,
    reconstructor,
)
from PyQt6.QtGui import QPixmap


class Base(DeclarativeBase):
    pass


class Folder(Base):
    __tablename__ = "folders"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]


class Drawing(Base):
    __tablename__ = "drawings"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    last_page_index: Mapped[int] = mapped_column("last_page", default=0)
    folder_id: Mapped[int | None] = mapped_column(
        ForeignKey("folders.id"), nullable=True
    )
    pdf_data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    pdf_nobg_data: Mapped[bytes | None] = mapped_column(
        LargeBinary, deferred=True, nullable=True
    )
    pages: Mapped[list["Page"]] = relationship(
        back_populates="drawing",
        cascade="all, delete-orphan",
        order_by="Page.page_index",
    )


class Page(Base):
    __tablename__ = "pages"

    id: Mapped[int] = mapped_column(primary_key=True)
    drawing_id: Mapped[int] = mapped_column(ForeignKey("drawings.id"))
    page_index: Mapped[int] = mapped_column("page_number")
    preview_data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    preview_nobg_data: Mapped[bytes | None] = mapped_column(
        LargeBinary, deferred=True, nullable=True
    )
    width_pt: Mapped[float] = mapped_column(default=0.0)
    height_pt: Mapped[float] = mapped_column(default=0.0)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)
    drawing: Mapped["Drawing"] = relationship(back_populates="pages")
    markers: Mapped[list["Marker"]] = relationship(
        back_populates="page", cascade="all, delete-orphan"
    )
    zones: Mapped[list["Zone"]] = relationship(
        back_populates="page", cascade="all, delete-orphan"
    )
    sections: Mapped[list["Section"]] = relationship(
        back_populates="page", cascade="all, delete-orphan", passive_deletes=True
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init_transient()

    @reconstructor
    def _init_transient(self):
        self.pixmap: QPixmap | None = None
        self.undo_stack = deque(maxlen=100)
        self.redo_stack = deque()


class LegendEntry(Base):
    __tablename__ = "legend_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str]
    image_data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    mask_data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    auto_count: Mapped[bool] = mapped_column(default=True)
    markers: Mapped[list["Marker"]] = relationship(
        back_populates="legend_entry", cascade="all"
    )
    samples: Mapped[list["Sample"]] = relationship(
        back_populates="legend_entry", cascade="all, delete-orphan"
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init_transient()

    @reconstructor
    def _init_transient(self):
        self.image: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.pixmap: QPixmap | None = None


class Sample(Base):
    __tablename__ = "samples"

    id: Mapped[int] = mapped_column(primary_key=True)
    legend_entry_id: Mapped[int] = mapped_column(ForeignKey("legend_entries.id"))
    image_data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    mask_data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    template_data: Mapped[bytes | None] = mapped_column(
        LargeBinary, deferred=True, nullable=True
    )
    legend_entry: Mapped["LegendEntry"] = relationship(back_populates="samples")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init_transient()

    @reconstructor
    def _init_transient(self):
        self.image: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.pixmap: QPixmap | None = None


class Marker(Base):
    __tablename__ = "markers"

    id: Mapped[int] = mapped_column(primary_key=True)
    legend_entry_id: Mapped[int] = mapped_column(ForeignKey("legend_entries.id"))
    page_id: Mapped[int] = mapped_column(ForeignKey("pages.id"))
    x: Mapped[int]
    y: Mapped[int]
    w: Mapped[int]
    h: Mapped[int]
    angle: Mapped[float] = mapped_column(default=0.0)
    score: Mapped[float | None] = mapped_column(nullable=True)
    source: Mapped[str] = mapped_column(default="manual")
    page: Mapped["Page"] = relationship(back_populates="markers")
    legend_entry: Mapped["LegendEntry"] = relationship(back_populates="markers")


class ProjectState(Base):
    __tablename__ = "project"

    id: Mapped[int] = mapped_column(primary_key=True)
    last_opened_drawing_id: Mapped[int | None] = mapped_column(
        ForeignKey("drawings.id"), nullable=True
    )


class Zone(Base):
    __tablename__ = "zones"

    id: Mapped[int] = mapped_column(primary_key=True)
    page_id: Mapped[int] = mapped_column(ForeignKey("pages.id"))
    name: Mapped[str]
    geometry: Mapped[str]
    page: Mapped["Page"] = relationship(back_populates="zones")

    @property
    def points(self) -> list:
        return json.loads(self.geometry)

    @points.setter
    def points(self, value: list):
        self.geometry = json.dumps(value)


class Section(Base):
    __tablename__ = "sections"

    id: Mapped[int] = mapped_column(primary_key=True)
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("sections.id"), nullable=True
    )
    page_id: Mapped[int | None] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), nullable=True
    )
    name: Mapped[str]
    geometry: Mapped[str | None] = mapped_column(nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)

    children: Mapped[list["Section"]] = relationship(back_populates="parent")
    parent: Mapped["Section | None"] = relationship(
        back_populates="children", remote_side="Section.id"
    )
    page: Mapped["Page | None"] = relationship(back_populates="sections")

    @property
    def is_box(self) -> bool:
        return self.geometry is not None

    @property
    def points(self) -> list:
        return json.loads(self.geometry) if self.geometry else []

    @points.setter
    def points(self, value: list):
        self.geometry = json.dumps(value)


ADDED_COLUMNS = (
    ("pages", "preview_nobg_data", "BLOB"),
    ("markers", "angle", "FLOAT NOT NULL DEFAULT 0.0"),
)


def _upgrade_project(path: str):
    con = sqlite3.connect(path)
    try:
        missing = []
        for table, column, ddl in ADDED_COLUMNS:
            have = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
            if have and column not in have:
                missing.append((table, column, ddl))
        if not missing:
            return
        stamp = datetime.now().strftime("%Y-%m-%d %H%M%S")
        backup = sqlite3.connect(f"{os.path.splitext(path)[0]} backup {stamp}.qsproj")
        try:
            con.backup(backup)
        finally:
            backup.close()
        con.execute("BEGIN")
        for table, column, ddl in missing:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
        con.commit()
    finally:
        con.close()


def _make_engine(path: str):
    engine = create_engine(f"sqlite:///{path}")

    @event.listens_for(engine, "connect")
    def set_pragmas(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys = ON")
        dbapi_conn.execute("PRAGMA journal_mode = WAL")

    return engine


def _init_project_state(engine):
    with Session(engine) as s:
        if not s.scalar(select(func.count()).select_from(ProjectState)):
            s.add(ProjectState())
            s.commit()
