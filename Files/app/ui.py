from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import json
import logging
import sqlite3
import time
import sys

from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .config import DATA, MEMORY_PROFILES, MODELS, MODES, ORGANIZATIONS, ROOT, WEIGHTS, Settings
from .exporter import export, export_plan
from .gallery import CardDelegate, Detail, GalleryModel
from .gemini_dialog import GeminiReviewDialog, GeminiSession, can_offer_review, review_needed
from .imaging import EXTENSIONS, discover
from .orientation import display_orientation
from .orientation_corrections import apply_orientation_corrections, corrected_row, save_orientation
from .pipeline import ORIENTATION_REVISION, Cancelled, Control, analyze
from .storage import Store
from .theme import palette, stylesheet


MATCH_STATUSES = ("Confirmed match", "Probable match", "Uncertain match", "No match", "Unable to analyze")


def match_status(row):
    status = row.get("reference_status")
    return {"Verified": "Confirmed match", "Unverified": "No match"}.get(status, status)


def row_artworks(row):
    name = row.get("reference_name") or row.get("possible_reference_name")
    identity = row.get("reference_id") or row.get("possible_reference_id") or name
    return ((identity, name),
            *((match.get("reference_id") or match.get("id"), match.get("reference_name") or match.get("name"))
              for match in row.get("additional_matches") or ()))


def export_options(settings, statistics):
    return {
        "campaign_name": statistics.get("campaign") or settings.campaign,
        "organization": settings.organization,
        "reference_required": bool(statistics.get("reference_required")),
        "multi_artwork": settings.multi_artwork,
    }


def duration(seconds):
    return time.strftime("%H:%M:%S", time.gmtime(max(0, seconds)))


def label(text, style=None):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    if style:
        widget.setObjectName(style)
    return widget


def button(text, slot, primary=False):
    widget = QPushButton(text)
    widget.clicked.connect(slot)
    if primary:
        widget.setObjectName("primary")
    return widget


def dropdown(values):
    widget = QComboBox()
    widget.addItems(values)
    widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    widget.setMinimumContentsLength(9)
    return widget


def spin(value, maximum=100):
    widget = QSpinBox()
    widget.setRange(0, maximum)
    widget.setValue(value)
    return widget


def panel(style="panel"):
    frame = QFrame()
    frame.setObjectName(style)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(19, 16, 19, 16)
    layout.setSpacing(9)
    return frame, layout


def empty(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()


class Folder(QFrame):
    folder = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("drop")
        self.setAcceptDrops(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 17, 18, 17)
        layout.setSpacing(10)
        icon = label("↳", "metric")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)
        heading = label("Agency Execution Images", "section")
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(heading)
        self.detail = label("Drop a photo folder. Nested folders are included.", "muted")
        self.detail.setWordWrap(True)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.detail)
        layout.addWidget(button("Choose folder", self.browse), alignment=Qt.AlignmentFlag.AlignCenter)

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "Choose a campaign folder")
        if path:
            self.folder.emit(path)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile() and Path(urls[0].toLocalFile()).is_dir():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.folder.emit(event.mimeData().urls()[0].toLocalFile())
        event.acceptProposedAction()


class ReferenceDrop(QFrame):
    changed = Signal(object)

    def __init__(self):
        super().__init__()
        self.setObjectName("drop")
        self.setAcceptDrops(True)
        self.paths = ()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 17, 18, 17)
        layout.setSpacing(10)
        icon = label("↳", "metric")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)
        heading = label("Reference Artworks", "section")
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(heading)
        self.detail = label("Optional. Drop artwork files or folders.", "muted")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail, 1)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(button("Add files", self.browse_files))
        actions.addWidget(button("Add folder", self.browse_folder))
        self.clear = button("Clear", lambda: self.set_paths(()))
        self.clear.setEnabled(False)
        actions.addWidget(self.clear)
        actions.addStretch()
        layout.addLayout(actions)

    def set_paths(self, paths):
        self.paths = tuple(dict.fromkeys(Path(value) for value in paths))
        self.clear.setEnabled(bool(self.paths))
        self.setToolTip("\n".join(map(str, self.paths)))
        self.changed.emit(self.paths)

    def browse_files(self):
        patterns = " ".join(f"*{suffix}" for suffix in sorted(EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(self, "Choose reference artworks", "", f"Images ({patterns})")
        if files:
            self.set_paths((*self.paths, *files))

    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Choose a reference artwork folder")
        if path:
            self.set_paths((*self.paths, path))

    def accepts(self, urls):
        return bool(urls) and all(url.isLocalFile() and (
            Path(url.toLocalFile()).is_dir() or Path(url.toLocalFile()).suffix.lower() in EXTENSIONS
        ) for url in urls)

    def dragEnterEvent(self, event):
        if self.accepts(event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if self.accepts(urls):
            self.set_paths((*self.paths, *(url.toLocalFile() for url in urls)))
            event.acceptProposedAction()


class ImportSignals(QObject):
    done = Signal(str, int, int, bool)


class ImportCount(QRunnable):
    def __init__(self, category, revision, paths):
        super().__init__()
        self.category, self.revision, self.paths = category, revision, paths
        self.signals = ImportSignals()

    def run(self):
        seen, errors = set(), []
        for path in self.paths:
            try:
                if path.is_dir():
                    seen.update(file.resolve() for file in discover(path, on_error=errors.append))
                elif path.is_file() and path.suffix.lower() in EXTENSIONS:
                    seen.add(path.resolve())
            except OSError as exc:
                errors.append(exc)
        self.signals.done.emit(self.category, self.revision, len(seen), bool(errors))


class Worker(QObject):
    update = Signal(object)
    finished = Signal(object, object, object, str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, root, reference, destination, settings, store, control, rows=None, statistics=None):
        super().__init__()
        self.root, self.reference, self.destination = root, reference, destination
        self.settings, self.store, self.control = settings, store, control
        self.rows = rows
        self.statistics = dict(statistics or {})
        self.report_error = ''

    def progress(self, state):
        self.report_error = state.get('report_error') or self.report_error
        self.update.emit(state)

    def run(self):
        try:
            rows = self.rows
            notes, output, error = [], None, ""
            if rows is None:
                rows, notes = analyze(self.root, self.reference, self.destination, self.settings,
                                      self.store, self.control, self.progress, statistics=self.statistics)
            original_rows = rows
            rows = apply_orientation_corrections(self.store, rows)
            if self.rows is not None or self.settings.auto_export:
                try:
                    output = export(self.root, self.destination, rows, self.settings.report,
                                    self.control, self.progress, heic_format=self.settings.heic_export,
                                    statistics=self.statistics, **export_options(self.settings, self.statistics))
                    error = self.report_error
                except Cancelled:
                    error = "Export cancelled. Analysis results are available."
                except (OSError, ValueError) as exc:
                    logging.exception("Export failed")
                    error = str(exc)
            if self.rows is None:
                self.store.remember(self.root, original_rows, statistics=self.statistics)
            self.finished.emit(rows, notes, output, error)
        except Cancelled:
            self.cancelled.emit()
        except (OSError, ValueError, sqlite3.Error) as exc:
            logging.exception("Processing failed")
            self.failed.emit(str(exc))
        except Exception:
            logging.exception("Processing failed")
            self.failed.emit("Processing could not finish. See the local application log.")


class Window(QMainWindow):
    def __init__(self, directory=DATA):
        super().__init__()
        self.directory = directory
        self.store = Store(directory)
        self.gemini_session = GeminiSession(self)
        self.startup_warning = ""
        try:
            self.settings = Settings.load(directory)
        except (OSError, ValueError, TypeError):
            logging.exception("Settings load failed")
            self.settings = Settings()
            self.startup_warning = "Saved settings could not be loaded. Defaults are active."
        self.root = self.session_root = self.output = self.thread = None
        self.rows = []
        self.run_notes = []
        self.statistics = {}
        self.import_paths = {"source": (), "reference": ()}
        self.import_revision = {"source": 0, "reference": 0}
        self.import_pool = QThreadPool(self)
        self.import_pool.setMaxThreadCount(2)
        self.nav = {}
        self.setWindowTitle("OOH Intelligence 2.1")
        assets = Path(getattr(sys, "_MEIPASS", ROOT.parent)) / "assets"
        self.setWindowIcon(QIcon(str(assets / "ooh.ico")))
        self.setMinimumSize(950, 680)
        self.resize(1260, 850)
        base = QWidget()
        frame = QHBoxLayout(base)
        frame.setContentsMargins(0, 0, 0, 0)
        frame.setSpacing(0)
        rail = QWidget()
        rail.setObjectName("rail")
        rail.setFixedWidth(219)
        side = QVBoxLayout(rail)
        side.setContentsMargins(17, 25, 17, 20)
        side.setSpacing(8)
        mark = label("OOH", "mark")
        mark.setFixedSize(59, 44)
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side.addWidget(mark)
        side.addWidget(label("Intelligence 2.1", "brand"))
        side.addSpacing(27)
        self.pages = QStackedWidget()
        self.navigation = QButtonGroup(self)
        self.navigation.setExclusive(True)
        definitions = (
            ("Import", "Campaign workspace", self.home),
            ("Processing", "Processing campaign", self.processing),
            ("Overview", "Execution overview", self.dashboard),
            ("Gallery", "Image gallery", self.gallery),
            ("Coverage", "Campaign coverage", self.coverage),
            ("Performance", "Performance diagnostics", self.performance),
            ("Export", "Export selections", self.export_page),
            ("Settings", "Application settings", self.settings_page),
        )
        for name, heading, build in definitions:
            content = QWidget()
            layout = QVBoxLayout(content)
            layout.setContentsMargins(34, 26, 34, 25)
            layout.setSpacing(15)
            layout.addWidget(label(heading, "title"))
            build(layout)
            self.pages.addWidget(content)
            tab = button(name, lambda checked=False, name=name: self.go(name))
            tab.setCheckable(True)
            tab.setObjectName("nav")
            self.navigation.addButton(tab)
            self.nav[name] = (tab, content)
            side.addWidget(tab)
        side.addStretch()
        side.addWidget(label("●  Offline processing", "muted"))
        frame.addWidget(rail)
        frame.addWidget(self.pages, 1)
        self.setCentralWidget(base)
        self.apply_theme()
        self.refresh_history()
        self.refresh_results()
        self.go("Import")

    def go(self, page):
        tab, widget = self.nav[page]
        tab.setChecked(True)
        self.pages.setCurrentWidget(widget)

    def apply_theme(self):
        light = self.settings.theme == "Light"
        self.setStyleSheet(stylesheet(light))
        colors = palette(light)
        table_style = (
            f"QTableWidget {{background: {colors['panel']}; alternate-background-color: {colors['rail']};"
            f" border: 1px solid {colors['border']}; border-radius: 8px; gridline-color: {colors['border']};"
            f" selection-background-color: {colors['hover']}; selection-color: {colors['text']};}}"
            f"QHeaderView::section {{background: {colors['rail']}; color: {colors['muted']};"
            f" border: none; border-bottom: 1px solid {colors['border']}; padding: 7px 12px; font-weight: 600;}}"
        )
        for table in (self.coverage_table, self.performance_table):
            table.setStyleSheet(table_style)

    def home(self, layout):
        layout.addWidget(label("Smarter Outdoor Execution Selection", "muted"))
        if self.startup_warning:
            layout.addWidget(label(self.startup_warning, "muted"))
        self.drop = Folder()
        self.drop.folder.connect(self.set_source)
        self.reference_drop = ReferenceDrop()
        self.reference_drop.changed.connect(lambda paths: self.count_import("reference", paths))
        inputs = QHBoxLayout()
        inputs.addWidget(self.drop, 1)
        inputs.addWidget(self.reference_drop, 1)
        layout.addLayout(inputs)
        setup, form_area = panel()
        form = QFormLayout()
        self.campaign = QLineEdit(self.settings.campaign)
        self.campaign.setPlaceholderText("Defaults to the agency folder name")
        form.addRow("Campaign name", self.campaign)
        self.mode = dropdown(MODES)
        self.mode.setCurrentText(self.settings.mode)
        self.mode.setToolTip("Fast checks fewer scales. Balanced adapts matching. Deep Analysis checks difficult placements. Every mode requires artwork verification.")
        form.addRow("Processing mode", self.mode)
        self.destination_box = self.path_field(form, "Output destination")
        self.destination_box.setText(self.settings.output)
        self.destination_box.setPlaceholderText("Defaults to the input folder")
        self.threshold = spin(self.settings.threshold)
        self.threshold.setSuffix(" / 100")
        form.addRow("Quality threshold", self.threshold)
        self.strict_note = label("", "muted")
        self.strict_note.setWordWrap(True)
        self.refresh_import_preferences()
        form_area.addLayout(form)
        form_area.addWidget(self.strict_note)
        layout.addWidget(setup)
        self.start = button("Analyze && Select", self.start_analysis, True)
        self.start.setEnabled(False)
        layout.addWidget(self.start, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addWidget(label("Recent analyses", "section"))
        self.history = QListWidget()
        self.history.itemDoubleClicked.connect(self.open_history)
        layout.addWidget(self.history, 1)

    def path_field(self, form, name):
        line = QLineEdit()
        row = QHBoxLayout()
        row.addWidget(line, 1)
        row.addWidget(button("Browse", lambda: self.choose(line)))
        form.addRow(name, row)
        return line

    def choose(self, field):
        directory = QFileDialog.getExistingDirectory(self, "Choose folder", field.text())
        if directory:
            field.setText(directory)

    def set_source(self, path):
        self.root = Path(path)
        self.count_import("source", (self.root,))
        self.start.setEnabled(not self.thread)

    def refresh_import_preferences(self):
        accelerator = "Auto GPU with CPU fallback" if self.settings.gpu else "CPU"
        last_provider = self.statistics.get("gpu_provider")
        if last_provider:
            accelerator += f" · Last run {last_provider}"
        self.strict_note.setText(
            f"Strict artwork verification · Evidence gate {self.settings.match_threshold}/100 · {accelerator}")

    def count_import(self, category, paths):
        self.import_paths[category] = paths
        self.import_revision[category] += 1
        box = self.drop if category == "source" else self.reference_drop
        if not paths:
            box.detail.setText("Optional. Drop artwork files or folders.")
            return
        box.detail.setText("Counting supported images…")
        task = ImportCount(category, self.import_revision[category], paths)
        task.signals.done.connect(self.import_counted)
        self.import_pool.start(task)

    def import_counted(self, category, revision, count, had_errors):
        if revision != self.import_revision[category]:
            return
        suffix = " · Some paths could not be read" if had_errors else ""
        if category == "source":
            self.drop.detail.setText(f"{self.root.name} · {count:,} supported images{suffix}")
            self.drop.setToolTip(str(self.root))
        else:
            self.reference_drop.detail.setText(f"{count:,} supported artworks{suffix}")

    def processing(self, layout):
        frame, content = panel()
        self.stage = label("Ready", "section")
        self.progress = QProgressBar()
        self.process_preview = label("Current image")
        self.process_preview.setMinimumHeight(230)
        self.process_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.process_counts = label("", "muted")
        self.process_counts.setWordWrap(True)
        self.process_time = label("", "muted")
        self.process_time.setWordWrap(True)
        self.process_name = label("")
        self.process_name.setWordWrap(True)
        for widget in (self.stage, self.progress, self.process_counts, self.process_time,
                       self.process_preview, self.process_name):
            content.addWidget(widget)
        actions = QHBoxLayout()
        self.pause = button("Pause", self.pause_work)
        self.cancel = button("Cancel", self.cancel_work)
        self.pause.setEnabled(False)
        self.cancel.setEnabled(False)
        actions.addWidget(self.pause)
        actions.addWidget(self.cancel)
        actions.addStretch()
        content.addLayout(actions)
        layout.addWidget(frame)
        layout.addStretch()

    def dashboard(self, layout):
        self.metrics = QGridLayout()
        layout.addLayout(self.metrics)
        self.dashboard_note = label("Run an analysis to see campaign results.", "muted")
        self.dashboard_note.setWordWrap(True)
        layout.addWidget(self.dashboard_note)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        canvas = QWidget()
        self.charts = QGridLayout(canvas)
        self.charts.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(canvas)
        layout.addWidget(scroll, 1)

    def gallery(self, layout):
        self.format_filter = dropdown(["All formats"])
        self.orientation_filter = dropdown(["All orientations", "Vertical", "Horizontal", "Uncertain"])
        self.status_filter = dropdown(["All decisions", "Selected", "Rejected", "Uncertain", "Duplicate",
                                       "Artwork", "Mockup", "Other image", "Error", "Similar photos"])
        self.traffic_filter = dropdown(["All traffic", "Visible vehicles", "Zero detected", "Unavailable"])
        self.light_filter = dropdown(["All light", "Daytime", "Nighttime", "Interior", "Uncertain"])
        self.order = dropdown(["Score ↓", "Score ↑", "Match score ↓", "OOH format", "Filename", "Resolution ↓", "Traffic ↓"])
        self.artwork_filter = dropdown(["All artworks"])
        self.campaign_filter = dropdown(["All campaigns"])
        self.match_filter = dropdown(["All matches", *MATCH_STATUSES])
        self.min_match = spin(0)
        self.cluster_filter = dropdown(["All clusters", "Clustered images"])
        self.low_score = spin(0)
        self.high_score = spin(100)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a filename")
        filters = QGridLayout()
        widgets = (self.artwork_filter, self.campaign_filter, self.format_filter, self.orientation_filter,
                   self.status_filter, self.match_filter, self.traffic_filter, self.light_filter,
                   self.cluster_filter, self.order, self.search, self.low_score, self.high_score, self.min_match)
        controls = ("Artwork", "Campaign", "OOH format", "Display orientation", "Decision", "Artwork status",
                    "Road activity", "Light", "Duplicate cluster", "Sort", "Filename", "Min. quality",
                    "Max. quality", "Min. match")
        for i, widget in enumerate(widgets):
            cell = QVBoxLayout()
            cell.addWidget(label(controls[i], "muted"))
            cell.addWidget(widget)
            filters.addLayout(cell, i//5, i%5)
        for column in range(5):
            filters.setColumnStretch(column, 1)
        layout.addLayout(filters)
        for combo in widgets[:10]:
            combo.currentTextChanged.connect(self.filter_gallery)
        self.search.textChanged.connect(self.filter_gallery)
        self.low_score.valueChanged.connect(self.filter_gallery)
        self.high_score.valueChanged.connect(self.filter_gallery)
        self.min_match.valueChanged.connect(self.filter_gallery)
        self.matches = label("", "muted")
        layout.addWidget(self.matches)
        self.gallery_model = GalleryModel()
        view = QListView()
        view.setModel(self.gallery_model)
        view.setViewMode(QListView.ViewMode.IconMode)
        view.setResizeMode(QListView.ResizeMode.Adjust)
        view.setMovement(QListView.Movement.Static)
        view.setUniformItemSizes(True)
        view.setLayoutMode(QListView.LayoutMode.Batched)
        view.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        view.setItemDelegate(CardDelegate(lambda: palette(self.settings.theme == "Light"), view))
        view.activated.connect(lambda index: self.open_detail(index.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(view, 1)

    def open_detail(self, row):
        has_digest = bool(row.get("digest"))
        orientation = self.correct_orientation if has_digest and row.get("type") in ("Execution", "Uncertain") else None
        strict = bool(self.statistics.get("reference_required"))
        gemini = self.review_with_gemini if can_offer_review(row, strict=strict) else None
        Detail(row, self, feedback=self.correct_photo if has_digest else None,
               orientation=orientation, gemini=gemini).exec()

    def review_with_gemini(self, row, parent):
        if self.thread or self.gemini_session.busy:
            self.notice("Review with Gemini", "Wait for processing or the current review to finish.", parent)
            return None
        if not (can_offer_review(row, strict=bool(self.statistics.get("reference_required"))) and review_needed(row)):
            return None
        dialog = GeminiReviewDialog(row, self.gemini_session, parent.pix, parent)
        return dialog.suggestion if dialog.exec() == dialog.DialogCode.Accepted else None

    def correct_orientation(self, row, orientation, parent):
        if self.thread:
            self.notice("Set orientation", "Wait for processing to finish before changing a photo’s orientation.", parent)
            return False
        try:
            save_orientation(self.store, row["digest"], orientation)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.notice("Could not save orientation", str(exc), parent)
            return False
        self.rows = [
            corrected_row(current, orientation) if current.get("digest") == row["digest"] else current
            for current in self.rows
        ]
        self.filter_gallery()
        self.refresh_export_plan()
        if self.output and self.can_export():
            self.export_status.setText("Orientation saved. Export again to use the updated folders.")
        return True

    def feedback_campaign(self, row=None):
        campaign = (row or {}).get("campaign") or self.statistics.get("campaign")
        if not campaign and self.session_root:
            campaign = self.session_root.name
        return campaign or self.campaign.text().strip() or (self.root.name if self.root else "")

    def correct_photo(self, row, parent):
        from .feedback import Feedback
        from .feedback_ui import FeedbackDialog

        if self.thread:
            return self.notice("Campaign feedback", "Wait for processing to finish before saving a correction.")
        try:
            feedback = Feedback(self.directory)
        except (OSError, sqlite3.Error) as exc:
            return self.notice("Campaign feedback unavailable", str(exc))
        FeedbackDialog(feedback, self.feedback_campaign(row), row, self.settings.formats,
                       references=self.statistics.get("reference_names", ()), rows=self.rows, parent=parent).exec()

    def manage_feedback(self):
        from .feedback import Feedback
        from .feedback_ui import FeedbackFilesDialog

        if self.thread:
            return self.notice("Campaign feedback", "Wait for processing to finish before changing campaign feedback.")
        campaign = self.feedback_campaign()
        if not campaign:
            return self.notice("Campaign feedback", "Enter a campaign name or open an analysis first.")
        try:
            feedback = Feedback(self.directory)
        except (OSError, sqlite3.Error) as exc:
            return self.notice("Campaign feedback unavailable", str(exc))
        FeedbackFilesDialog(feedback, campaign, parent=self).exec()

    def coverage(self, layout):
        self.coverage_note = label("Analyze execution photos with reference artwork to see coverage.", "muted")
        self.coverage_note.setWordWrap(True)
        layout.addWidget(self.coverage_note)
        self.coverage_table = QTableWidget()
        self.coverage_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.coverage_table.setAlternatingRowColors(True)
        self.coverage_table.verticalHeader().setVisible(False)
        self.coverage_table.verticalHeader().setDefaultSectionSize(41)
        self.coverage_table.cellClicked.connect(self.open_coverage_cell)
        layout.addWidget(self.coverage_table, 1)

    def performance(self, layout):
        frame, content = panel()
        self.performance_summary = label("Analyze images to record run performance.", "muted")
        self.performance_summary.setWordWrap(True)
        content.addWidget(self.performance_summary)
        layout.addWidget(frame)
        self.performance_table = QTableWidget()
        self.performance_table.setColumnCount(2)
        self.performance_table.setHorizontalHeaderLabels(["Stage", "Measured seconds"])
        self.performance_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.performance_table.setColumnWidth(1, 160)
        self.performance_table.verticalHeader().setVisible(False)
        self.performance_table.setAlternatingRowColors(True)
        self.performance_table.verticalHeader().setDefaultSectionSize(31)
        self.performance_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.performance_table, 1)
        self.write_profile = button("Save performance log", self.save_profile)
        self.write_profile.setEnabled(False)
        layout.addWidget(self.write_profile, alignment=Qt.AlignmentFlag.AlignRight)

    def save_profile(self):
        destination, _ = QFileDialog.getSaveFileName(self, "Save performance log", "performance.json", "JSON (*.json)")
        if not destination:
            return
        try:
            # The diagnostic log carries timings only, so it can be shared without image paths.
            fields = ("elapsed", "profile", "cache_hits", "cache_misses", "cache_size",
                      "cache_saved_seconds", "gpu_provider", "total", "workers", "cpu_seconds",
                      "memory_bytes", "peak_memory_bytes", "cpu_average_percent")
            data = {key: self.statistics[key] for key in fields if key in self.statistics}
            Path(destination).write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as exc:
            self.notice("Log could not be saved", str(exc))

    def refresh_performance(self):
        stats = self.statistics
        stages = stats.get("profile", {})
        self.performance_table.setRowCount(len(stages))
        for i, (name, seconds) in enumerate(sorted(stages.items(), key=lambda item: -item[1])):
            stage = QTableWidgetItem(name.replace("_", " "))
            measured = QTableWidgetItem(f"{seconds:,.3f}")
            measured.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.performance_table.setItem(i, 0, stage)
            self.performance_table.setItem(i, 1, measured)
        elapsed = stats.get("elapsed")
        if elapsed is None:
            self.performance_summary.setText("Analyze images to record run performance.")
            self.write_profile.setEnabled(False)
            return
        count = stats.get("total", len(self.rows))
        line = f"{count:,} images · {duration(elapsed)} elapsed"
        if count and elapsed:
            line += f" · {count / elapsed:.1f} images/s · {1000 * elapsed / count:.0f} ms/image"
        hits, misses = stats.get("cache_hits", 0), stats.get("cache_misses", 0)
        line += f"\nCache · {hits:,} hits · {misses:,} misses"
        if hits + misses:
            line += f" · {hits/(hits+misses):.0%} hit rate"
        if stats.get("cache_size") is not None:
            line += f" · {stats['cache_size']/1024**2:.1f} MiB"
        if stats.get("cache_saved_seconds") is not None:
            line += f" · ~{stats['cache_saved_seconds']:.1f}s saved"
        if stats.get("gpu_provider"):
            line += f"\nInference provider · {stats['gpu_provider']}"
        if stats.get("workers"):
            workers = stats["workers"]
            line += f" · {workers} file worker{'s' if workers != 1 else ''}"
        if stats.get("cpu_average_percent") is not None:
            line += f"\nAverage process CPU · {stats['cpu_average_percent']:.0f}% of one core"
        if stats.get("memory_bytes") is not None:
            line += f"\nProcess memory · {stats['memory_bytes']/1024**2:.0f} MiB"
            if stats.get("peak_memory_bytes") is not None:
                line += f" · {stats['peak_memory_bytes']/1024**2:.0f} MiB peak"
        self.performance_summary.setText(line)
        self.write_profile.setEnabled(True)

    def refresh_coverage(self):
        names = {r.get("id"): r.get("name") or Path(r.get("path") or "").name for r in
                 self.statistics.get("reference_names", []) if r.get("id")}
        for row in self.rows:
            for identity, name in row_artworks(row):
                if identity:
                    names.setdefault(identity, name or "Unnamed artwork")
        formats = sorted({row.get("format") or "Unclassified" for row in self.rows
                          if any(identity for identity, _ in row_artworks(row))})
        count = Counter((identity, row.get("format") or "Unclassified", match_status(row), row.get("status"))
                        for row in self.rows for identity, _ in set(row_artworks(row)) if identity)
        self.coverage_table.clearContents()
        self.coverage_table.setRowCount(len(names))
        self.coverage_table.setColumnCount(1 + len(formats))
        self.coverage_table.setHorizontalHeaderLabels(["Reference artwork", *formats])
        theme = palette(self.settings.theme == "Light")
        for i, (identity, name) in enumerate(sorted(names.items(), key=lambda item: (item[1], item[0]))):
            artwork_name = QTableWidgetItem(name)
            artwork_name.setToolTip(name)
            self.coverage_table.setItem(i, 0, artwork_name)
            for j, format_name in enumerate(formats, 1):
                selected = count[(identity, format_name, "Confirmed match", "Selected")]
                rejected = count[(identity, format_name, "Confirmed match", "Rejected")]
                uncertain = sum(count[(identity, format_name, status, decision)]
                                for status in ("Probable match", "Uncertain match")
                                for decision in ("Uncertain", "Rejected"))
                text = f"{selected:,}" if selected else "0"
                if not selected and rejected:
                    text += f" · {rejected:,} rejected"
                elif not selected and uncertain:
                    text += f" · {uncertain:,} uncertain"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(QColor(theme["green"] if selected else theme["amber"] if rejected or uncertain
                                          else theme["muted"]))
                item.setToolTip(f"{selected:,} selected · {rejected:,} rejected · {uncertain:,} probable or uncertain")
                item.setData(Qt.ItemDataRole.UserRole, (identity, format_name))
                self.coverage_table.setItem(i, j, item)
        self.coverage_table.resizeColumnsToContents()
        for j in range(self.coverage_table.columnCount()):
            self.coverage_table.setColumnWidth(j, min(255, max(112, self.coverage_table.columnWidth(j)+14)))
        if not names:
            message = "Analyze execution photos with reference artwork to see coverage."
        elif not formats:
            message = "No classified evidence was found for these artworks in this run."
        else:
            message = ("Cells show selected execution photos. Hover for rejected and uncertain counts. "
                       "Click a cell to inspect evidence from this folder.")
        self.coverage_note.setText(message)

    def open_coverage_cell(self, row, column):
        item = self.coverage_table.item(row, column)
        target = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if target is None:
            return
        identity, format_name = target
        for combo in (self.status_filter, self.traffic_filter, self.light_filter, self.match_filter,
                      self.campaign_filter, self.cluster_filter, self.orientation_filter):
            combo.setCurrentIndex(0)
        self.search.clear()
        self.low_score.setValue(0)
        self.high_score.setValue(100)
        self.min_match.setValue(0)
        self.artwork_filter.setCurrentIndex(max(0, self.artwork_filter.findData(identity)))
        self.format_filter.setCurrentText(format_name)
        self.go("Gallery")

    def export_page(self, layout):
        frame, group = panel()
        self.export_status = label("No selections available.", "section")
        self.export_status.setWordWrap(True)
        group.addWidget(self.export_status)
        form = QFormLayout()
        self.export_destination = self.path_field(form, "Destination")
        self.export_organization = dropdown(ORGANIZATIONS)
        self.export_organization.setCurrentText(self.settings.organization)
        self.export_organization.currentTextChanged.connect(self.refresh_export_plan)
        form.addRow("Export subfolders", self.export_organization)
        group.addLayout(form)
        self.export_summary = label("", "muted")
        self.export_summary.setWordWrap(True)
        group.addWidget(self.export_summary)
        layout.addWidget(frame)
        self.export_tree = QListWidget()
        layout.addWidget(self.export_tree, 1)
        actions = QHBoxLayout()
        self.open_output = button("Open Output Folder", self.open_export)
        self.do_export = button("Export Selected Images", self.start_export, True)
        actions.addWidget(self.open_output)
        actions.addStretch()
        actions.addWidget(self.do_export)
        layout.addLayout(actions)

    def settings_page(self, layout):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        stack = QVBoxLayout(page)
        stack.setContentsMargins(0, 0, 10, 0)
        frame, container = panel()
        form = QFormLayout()
        s = self.settings
        self.controls = {
            "threshold": spin(s.threshold), "confidence": spin(s.confidence),
            "sensitivity": spin(s.sensitivity, 16), "traffic": spin(s.traffic, 200),
            "auto_export": QCheckBox("Export automatically when analysis finishes"),
            "gpu": QCheckBox("Prefer an installed GPU provider"),
            "report": dropdown(["None", "JSON", "CSV", "HTML"]),
            "heic_export": dropdown(["JPEG", "PNG", "Original"]), "theme": dropdown(["Dark", "Light"]),
            "mode": dropdown(MODES), "match_threshold": spin(s.match_threshold),
            "workers": spin(s.workers, 8), "memory": dropdown(MEMORY_PROFILES),
            "organization": dropdown(ORGANIZATIONS),
            "diversity": QCheckBox("Keep a stronger photo within near-identical groups"),
            "multi_artwork": QCheckBox("Export a photo under each of its confirmed artworks"),
        }
        self.controls["workers"].setSpecialValueText("Auto")
        self.controls["match_threshold"].setMinimum(85)
        names = ("Quality threshold", "Format evidence gate", "Similarity sensitivity", "Context weight multiplier (%)",
                 "Automatic export", "Accelerator", "Analysis report", "HEIC export format", "Color theme",
                 "Processing mode", "Artwork evidence gate", "CPU workers", "Memory preference",
                 "Folder organization", "Smart Diversity", "Multiple artwork exports")
        for key, text in zip(self.controls, names):
            widget = self.controls[key]
            if isinstance(widget, QCheckBox):
                widget.setChecked(getattr(s, key))
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(getattr(s, key))
            form.addRow(text, widget)
        self.controls["output"] = self.path_field(form, "Default output location")
        self.controls["output"].setText(s.output)
        container.addLayout(form)
        stack.addWidget(frame)
        weights, weight_content = panel()
        weight_content.addWidget(label("Scoring weights", "section"))
        grid = QGridLayout()
        self.weight_fields = {}
        for i, key in enumerate(WEIGHTS):
            widget = QLineEdit(str(s.weights[key]))
            self.weight_fields[key] = widget
            grid.addWidget(label(key), i//2, (i%2)*2)
            grid.addWidget(widget, i//2, (i%2)*2+1)
        weight_content.addLayout(grid)
        stack.addWidget(weights)
        formats, format_content = panel()
        format_content.addWidget(label("Format definitions", "section"))
        format_content.addWidget(label("JSON mapping of names to aliases. End each list with a visual description.", "muted"))
        self.format_editor = QPlainTextEdit(json.dumps(s.formats, indent=2, ensure_ascii=False))
        self.format_editor.setMinimumHeight(155)
        format_content.addWidget(self.format_editor)
        stack.addWidget(formats)
        models, model_content = panel()
        model_content.addWidget(label("Local model files", "section"))
        self.model_status = label("", "muted")
        self.model_status.setWordWrap(True)
        model_content.addWidget(self.model_status)
        model_content.addWidget(button("Refresh model status", self.refresh_models))
        model_content.addWidget(button("Clear analysis cache", self.clear_cache))
        stack.addWidget(models)
        feedback, feedback_content = panel()
        feedback_content.addWidget(label("Campaign feedback", "section"))
        feedback_content.addWidget(button("Import or export corrections", self.manage_feedback))
        stack.addWidget(feedback)
        self.refresh_models()
        scroll.setWidget(page)
        layout.addWidget(scroll, 1)
        layout.addWidget(button("Save settings", self.save_settings, True), alignment=Qt.AlignmentFlag.AlignRight)

    def refresh_models(self):
        clips = all((MODELS / name).is_file() for name in ("tokenizer.json", "text_model.onnx", "vision_model.onnx"))
        detector = (MODELS / "yolox_nano.onnx").is_file()
        self.model_status.setText(f"CLIP {'files present' if clips else 'missing'} · "
                                  f"YOLOX {'file present' if detector else 'missing'}\n{MODELS}")

    def save_settings(self):
        if self.thread:
            return self.notice("Settings", "Wait for processing to finish before changing settings.")
        try:
            values = {}
            for key, widget in self.controls.items():
                if isinstance(widget, QCheckBox):
                    values[key] = widget.isChecked()
                elif isinstance(widget, QComboBox):
                    values[key] = widget.currentText()
                elif isinstance(widget, QSpinBox):
                    values[key] = widget.value()
                else:
                    values[key] = widget.text().strip()
            new = Settings(**values, campaign=self.campaign.text().strip(), weights={k: float(w.text()) for k, w in self.weight_fields.items()},
                           formats=json.loads(self.format_editor.toPlainText()))
            new.save(self.directory)
        except (ValueError, TypeError, OSError) as exc:
            return self.notice("Settings could not be saved", str(exc))
        self.settings = new
        self.threshold.setValue(new.threshold)
        self.destination_box.setText(new.output)
        self.mode.setCurrentText(new.mode)
        self.export_organization.setCurrentText(new.organization)
        self.apply_theme()
        self.refresh_import_preferences()
        self.refresh_coverage()
        self.refresh_export_plan()
        self.notice("Settings saved", "New analysis runs will use these settings.")

    def clear_cache(self):
        if self.thread:
            return self.notice("Cache", "Wait for processing to finish before clearing the cache.")
        try:
            self.store.clear()
        except OSError as exc:
            return self.notice("Cache could not be cleared", str(exc))
        self.notice("Cache cleared", "Recent analysis summaries are still available.")

    def start_analysis(self):
        if self.thread or self.root is None:
            return
        reference = self.reference_drop.paths or None
        if not self.root.is_dir() or (reference and any(not path.exists() for path in reference)):
            return self.notice("Choose existing locations", "Check the input folder and optional artwork files or folders.")
        target = self.destination_box.text().strip()
        destination = Path(target) if target else self.root
        self.export_destination.setText(str(destination))
        settings = deepcopy(self.settings)
        settings.threshold = self.threshold.value()
        settings.mode = self.mode.currentText()
        self.export_organization.setCurrentText(settings.organization)
        settings.campaign = self.campaign.text().strip()
        self.start_worker(self.root, reference, destination, settings)

    def start_export(self):
        if self.thread or self.session_root is None:
            return
        target = self.export_destination.text().strip()
        destination = Path(target) if target else self.session_root
        settings = deepcopy(self.settings)
        settings.organization = self.export_organization.currentText()
        self.start_worker(self.session_root, None, destination, settings, self.rows)

    def start_worker(self, root, reference, destination, settings, rows=None):
        self.pending_root = root
        self.control = Control()
        self.thread = QThread(self)
        stats = self.statistics if rows is not None else {"reference_required": bool(reference)}
        self.worker = Worker(root, reference, destination, settings, self.store, self.control, rows, stats)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.update.connect(self.on_progress)
        self.worker.finished.connect(self.complete)
        self.worker.failed.connect(self.fail)
        self.worker.cancelled.connect(self.interrupted)
        for signal in (self.worker.finished, self.worker.failed, self.worker.cancelled):
            signal.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.release_worker)
        self.start.setEnabled(False)
        self.do_export.setEnabled(False)
        self.pause.setEnabled(True)
        self.cancel.setEnabled(True)
        self.pause.setText("Pause")
        self.process_preview.setText("Current image")
        self.process_counts.clear()
        self.process_time.clear()
        self.process_name.clear()
        self.stage.setText("Starting")
        self.progress.setRange(0, 0)
        self.go("Processing")
        self.thread.start()

    def on_progress(self, state):
        if not self.control.paused and not self.control.cancelled:
            self.stage.setText(state["stage"])
        total = state.get("total", 0)
        done = state.get("done", 0)
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        if total:
            line = f"{done:,} / {total:,} images"
            if "selected" in state:
                confirmed = state.get("confirmed") if state.get("verified") is not None else None
                if confirmed is not None:
                    line += f"    ·    {confirmed:,} confirmed"
                if confirmed is not None and state.get("unmatched") is not None:
                    line += f"    ·    {state['unmatched']:,} unmatched"
                line += f"    ·    {state['selected']:,} qualified    ·    {state['duplicates']:,} duplicates"
            self.process_counts.setText(line)
        if "elapsed" in state:
            line = f"Elapsed {duration(state['elapsed'])}"
            if state.get("rate") is not None:
                line += f"    ·    {state['rate']:.1f} images/s"
            if state.get("cache_hits") is not None:
                line += f"    ·    {state['cache_hits']:,} cache hits"
                if state.get("cache_misses") is not None:
                    line += f" · {state['cache_misses']:,} misses"
            if state.get("eta") is not None:
                line += f"    ·    About {duration(state['eta'])} remaining"
            self.process_time.setText(line)
        if state.get("current"):
            row = state["current"]
            self.process_name.setText(f"{row['name']}   ·   {row['status']}   ·   {row.get('format') or 'Unclassified'}")
            if row.get("thumbnail"):
                self.process_preview.setPixmap(QPixmap(row["thumbnail"]).scaled(
                    380, 230, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            else:
                self.process_preview.setText("Preview unavailable")

    def pause_work(self):
        state = not self.control.paused
        self.control.pause(state)
        self.pause.setText("Resume" if state else "Pause")
        self.stage.setText("Pausing after current operation" if state else "Resuming")

    def cancel_work(self):
        self.control.cancel()
        self.pause.setEnabled(False)
        self.cancel.setEnabled(False)
        self.stage.setText("Cancelling after current operation")

    def complete(self, rows, notes, output, error):
        self.rows = rows
        self.statistics = self.worker.statistics
        manual_export = self.worker.rows is not None
        if not manual_export:
            self.run_notes = notes
        self.session_root = self.pending_root
        self.output = output or (self.output if manual_export else None)
        self.refresh_history()
        self.refresh_results()
        summary = list(self.run_notes)
        if not self.current_export_plan():
            summary.insert(0, "No execution images qualified for export.")
        self.dashboard_note.setText("  ·  ".join(summary))
        if error:
            self.export_status.setText(error)
            self.notice("Export status", error)
        self.go("Export" if manual_export else "Overview")

    def fail(self, message):
        self.go("Import")
        self.notice("Processing could not finish", message)

    def interrupted(self):
        self.stage.setText("Analysis cancelled")
        self.go("Import")

    def release_worker(self):
        self.thread.deleteLater()
        self.thread = self.worker = None
        self.start.setEnabled(self.root is not None)
        self.pause.setEnabled(False)
        self.cancel.setEnabled(False)
        self.do_export.setEnabled(self.can_export())

    def refresh_history(self):
        self.history.clear()
        recent = self.store.recent()
        if not recent:
            item = QListWidgetItem("No recent analyses")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.history.addItem(item)
        for index, when, source in recent:
            item = QListWidgetItem(f"{Path(source).name}  ·  {when} UTC")
            item.setToolTip(source)
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.history.addItem(item)

    def open_history(self, item):
        if self.thread:
            return
        try:
            source, rows, statistics = self.store.restore(
                item.data(Qt.ItemDataRole.UserRole), include_statistics=True)
            rows = apply_orientation_corrections(self.store, rows)
        except (OSError, sqlite3.Error) as exc:
            return self.notice("Could not open saved analysis", str(exc))
        self.session_root, self.rows, self.statistics = source, rows, statistics
        self.output = None
        legacy_reference = "reference_required" not in self.statistics and any(
            row.get("reference_status") in ("Verified", "Unverified") for row in self.rows)
        if legacy_reference:
            self.statistics["reference_required"] = True
        self.export_destination.setText(str(self.session_root))
        self.refresh_results()
        note = ("Saved campaign analysis. Run it again with reference artwork to verify 2.0 export eligibility."
                if legacy_reference else "Saved analysis.")
        if self.statistics.get("orientation_revision") != ORIENTATION_REVISION:
            note += " Run a fresh analysis for the latest automatic orientation. You can also set orientation on each photo."
        self.dashboard_note.setText(note)
        self.go("Overview")

    def refresh_results(self):
        rows = self.rows
        self.dashboard_note.setText("Run an analysis to see campaign results." if not rows else "")
        statuses = Counter(r["status"] for r in rows)
        selected = statuses["Selected"]
        scored = [r for r in rows if r.get("score") is not None]
        formats = Counter(r["format"] for r in scored)
        selected_scores = [r["score"] for r in scored if r["status"] == "Selected"]
        average = sum(selected_scores)/len(selected_scores) if selected_scores else None
        references = Counter(match_status(row) for row in rows)
        matched = [r for r in rows if match_status(r) == "Confirmed match" and r["status"] != "Duplicate"]
        campaign = bool(self.statistics.get("reference_required")) or any(r.get("reference_status") for r in rows)
        metrics = [
            ("Images analyzed", len(rows)), ("Selected executions", selected),
            ("Average selected quality", f"{average:.1f}" if average is not None else "—"),
            ("OOH formats", len(set(formats) - {"Unclassified"})), ("Exact duplicates", statuses["Duplicate"]),
        ]
        if campaign:
            metrics.extend((
                ("Confirmed artwork matches", len(matched)),
                ("Unmatched", references["No match"]),
                ("Probable or uncertain", references["Probable match"] + references["Uncertain match"]),
                ("Confirmed, rejected executions", sum(r["status"] == "Rejected" for r in matched)),
                ("Distinct artworks identified", len({identity for r in matched for identity, _ in row_artworks(r) if identity})),
            ))
        else:
            metrics.extend((("Rejected", statuses["Rejected"]), ("Creative artwork", statuses["Artwork"]),
                            ("Uncertain", statuses["Uncertain"])))
        if self.statistics.get("elapsed") is not None:
            metrics.append(("Elapsed time", duration(self.statistics["elapsed"])))
            metrics.append(("Cache hits", self.statistics.get("cache_hits", 0)))
        empty(self.metrics)
        for i, (caption, value) in enumerate(metrics):
            block, content = panel()
            content.addWidget(label(str(value), "metric"))
            content.addWidget(label(caption, "muted"))
            self.metrics.addWidget(block, i//4, i%4)
        bands = Counter()
        activity = Counter()
        by_format = defaultdict(list)
        for row in scored:
            score = row["score"]
            band = "90–100" if score >= 90 else "80–89" if score >= 80 else "75–79" if score >= 75 else "60–74" if score >= 60 else "0–59"
            bands[band] += 1
            by_format[row["format"]].append(score)
            count = row.get("traffic")
            if count is not None:
                activity["0" if count == 0 else "1–3" if count <= 3 else "4+"] += 1
        empty(self.charts)
        for i, (caption, values) in enumerate((
            ("Images by OOH format", formats.most_common()),
            ("Execution score bands", [(k, bands[k]) for k in ("90–100", "80–89", "75–79", "60–74", "0–59")] if scored else []),
            ("Selection decisions", statuses.most_common()),
            ("Average score by format", [(k, round(sum(v)/len(v), 1)) for k, v in sorted(by_format.items())]),
            ("Visible road vehicles", [(k, activity[k]) for k in ("0", "1–3", "4+")] if activity else []),
        )):
            block, content = panel()
            content.addWidget(label(caption, "section"))
            max_value = max((v for _, v in values), default=1) or 1
            for name, value in values:
                row = QHBoxLayout()
                title = label(name)
                title.setMinimumWidth(110)
                row.addWidget(title)
                bar = QProgressBar()
                bar.setTextVisible(False)
                bar.setRange(0, max(1, round(max_value*10)))
                bar.setValue(round(value*10))
                bar.setFixedHeight(9)
                row.addWidget(bar, 1)
                row.addWidget(label(f"{value:g}", "muted"))
                content.addLayout(row)
            if not values:
                content.addWidget(label("No applicable results", "muted"))
            content.addStretch()
            self.charts.addWidget(block, i//2, i%2)
        self.refresh_filter_options()
        self.filter_gallery()
        self.refresh_coverage()
        self.refresh_performance()
        self.refresh_import_preferences()
        self.refresh_export_plan()

    def refresh_filter_options(self):
        rows = self.rows
        artwork = {identity: name for row in rows for identity, name in row_artworks(row) if identity and name}
        for ref in self.statistics.get("reference_names", []):
            if ref.get("id") and ref.get("name"):
                artwork.setdefault(ref["id"], ref["name"])
        campaigns = {row["campaign"] for row in rows if row.get("campaign")}
        if self.statistics.get("campaign"):
            campaigns.add(self.statistics["campaign"])
        clusters = sorted({str(row["duplicate_cluster"]) for row in rows if row.get("duplicate_cluster")})
        for combo, default, items in (
            (self.format_filter, "All formats", [(name, name) for name in sorted({r.get("format") or "Unclassified" for r in rows})]),
            (self.artwork_filter, "All artworks", sorted(((name, key) for key, name in artwork.items()))),
            (self.campaign_filter, "All campaigns", [(name, name) for name in sorted(campaigns)]),
            (self.cluster_filter, "All clusters", [("Clustered images", None), *[(key, key) for key in clusters]]),
        ):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(default)
            for name, key in items:
                combo.addItem(name, key)
            combo.blockSignals(False)

    def current_export_plan(self):
        settings = deepcopy(self.settings)
        settings.organization = self.export_organization.currentText()
        return list(export_plan(self.rows, **export_options(settings, self.statistics)))

    def can_export(self):
        return bool(self.rows) and (self.settings.report == "HTML" or bool(self.current_export_plan()))

    def refresh_export_plan(self):
        plan = self.current_export_plan()
        groups = Counter(str(group) for _, group in plan)
        summary = (f"{len(plan):,} file exports · {len(groups):,} destination folders"
                   f" · HEIC export {self.settings.heic_export}")
        if plan:
            orientations = Counter(group.parts[0] for _, group in plan)
            counts = [f"{orientations['Vertical']:,} Vertical", f"{orientations['Horizontal']:,} Horizontal"]
            if orientations["Uncertain_Orientation"]:
                counts.append(f"{orientations['Uncertain_Orientation']:,} Uncertain orientation")
            summary += "\n" + " · ".join(counts)
        self.export_summary.setText(summary)
        self.export_tree.clear()
        for group, count in sorted(groups.items()):
            self.export_tree.addItem(f"{group}    ·    {count:,} images")
        report_only = self.settings.report == "HTML" and self.rows and not plan
        self.export_status.setText(str(self.output) if self.output else "Ready to export" if plan else
                                   "Analysis report available" if report_only else "No qualifying execution images")
        self.do_export.setText("Export Analysis Report" if report_only else "Export Selected Images")
        self.do_export.setEnabled((bool(plan) or bool(report_only)) and self.thread is None)
        self.open_output.setEnabled(self.output is not None)

    def filter_gallery(self):
        formats = self.format_filter.currentText()
        orientation = self.orientation_filter.currentText()
        status = self.status_filter.currentText()
        traffic = self.traffic_filter.currentText()
        light = self.light_filter.currentText()
        term = self.search.text().casefold()
        low, high = self.low_score.value(), self.high_score.value()
        artwork = self.artwork_filter.currentData()
        campaign = self.campaign_filter.currentData()
        match = self.match_filter.currentText()
        minimum = self.min_match.value()
        cluster = self.cluster_filter.currentData()
        clustered = self.cluster_filter.currentText() == "Clustered images"

        def eligible(row):
            score, count = row.get("score"), row.get("traffic")
            evidence = row.get("reference_score")
            return (term in row["name"].casefold()
                    and (artwork is None or any(artwork == identity for identity, _ in row_artworks(row)))
                    and (campaign is None or campaign == (row.get("campaign") or self.statistics.get("campaign")))
                    and (match == "All matches" or match == match_status(row))
                    and (minimum == 0 or evidence is not None and evidence >= minimum)
                    and (not clustered or row.get("duplicate_cluster") or row.get("similar_to"))
                    and (cluster is None or cluster == str(row.get("duplicate_cluster")))
                    and (formats == "All formats" or formats == (row.get("format") or "Unclassified"))
                    and (orientation == "All orientations" or orientation == (display_orientation(row) or "Uncertain"))
                    and (status == "All decisions" or status == row["status"]
                         or (status == "Similar photos" and row.get("similar_to")))
                    and ((low == 0 and high == 100) or (score is not None and low <= score <= high))
                    and (light == "All light" or light == (row.get("light") or "Uncertain"))
                    and (traffic == "All traffic" or (traffic == "Unavailable" and count is None)
                         or (traffic == "Zero detected" and count == 0)
                         or (traffic == "Visible vehicles" and count is not None and count > 0)))
        keys = {
            "Score ↓": lambda r: -r["score"] if r.get("score") is not None else 1,
            "Score ↑": lambda r: r["score"] if r.get("score") is not None else 101,
            "Match score ↓": lambda r: -(r["reference_score"] if r.get("reference_score") is not None else -1),
            "OOH format": lambda r: r.get("format") or "Unclassified",
            "Filename": lambda r: r["name"].casefold(),
            "Resolution ↓": lambda r: -prod_dimensions(r.get("dimensions")),
            "Traffic ↓": lambda r: -r["traffic"] if r.get("traffic") is not None else 1,
        }
        rows = sorted(filter(eligible, self.rows), key=keys[self.order.currentText()])
        self.gallery_model.replace(rows)
        self.matches.setText(f"{len(rows):,} of {len(self.rows):,} images · Open an image for scoring details")

    def open_export(self):
        if self.output and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output))):
            self.notice("Output folder", str(self.output))

    def notice(self, title, message, parent=None):
        dialog = QMessageBox(parent or self)
        dialog.setWindowTitle(title)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(message)
        dialog.exec()

    def closeEvent(self, event):
        if self.thread and self.thread.isRunning():
            self.cancel_work()
            event.ignore()
            self.thread.finished.connect(lambda: QTimer.singleShot(0, self.close))
        else:
            self.gemini_session.key = ""
            super().closeEvent(event)


def prod_dimensions(dimensions):
    return dimensions[0]*dimensions[1] if dimensions else 0
