from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import json
import logging
import time
import sys

from PySide6.QtCore import QObject, QThread, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QStackedWidget, QVBoxLayout, QWidget,
)

from .config import DATA, MODELS, ROOT, WEIGHTS, Settings
from .exporter import export, export_plan
from .gallery import CardDelegate, Detail, GalleryModel
from .pipeline import Cancelled, Control, analyze
from .storage import Store
from .theme import palette, stylesheet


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
        layout.setContentsMargins(32, 25, 32, 25)
        layout.setSpacing(10)
        icon = label("↳", "metric")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)
        heading = label("Drop a campaign folder", "section")
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(heading)
        self.detail = label("Includes images in nested folders", "muted")
        self.detail.setWordWrap(True)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.detail)
        layout.addWidget(button("Browse folders", self.browse), alignment=Qt.AlignmentFlag.AlignCenter)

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


class Worker(QObject):
    update = Signal(object)
    finished = Signal(object, object, object, str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, root, reference, destination, settings, store, control, rows=None):
        super().__init__()
        self.root, self.reference, self.destination = root, reference, destination
        self.settings, self.store, self.control = settings, store, control
        self.rows = rows

    def run(self):
        try:
            rows = self.rows
            notes, output, error = [], None, ""
            if rows is None:
                rows, notes = analyze(self.root, self.reference, self.destination, self.settings,
                                      self.store, self.control, self.update.emit)
                self.store.remember(self.root, rows)
            if self.rows is not None or self.settings.auto_export:
                try:
                    output = export(self.root, self.destination, rows, self.settings.report,
                                    self.control, self.update.emit, heic_format=self.settings.heic_export)
                except Cancelled:
                    self.finished.emit(rows, notes, None, "Export cancelled. Analysis results are available.")
                    return
                except (OSError, ValueError) as exc:
                    logging.exception("Export failed")
                    error = str(exc)
            self.finished.emit(rows, notes, output, error)
        except Cancelled:
            self.cancelled.emit()
        except (OSError, ValueError) as exc:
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
        self.nav = {}
        self.setWindowTitle("OOH Intelligence")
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
        side.addWidget(label("Intelligence", "brand"))
        side.addSpacing(27)
        self.pages = QStackedWidget()
        self.navigation = QButtonGroup(self)
        self.navigation.setExclusive(True)
        definitions = (
            ("Import", "Campaign workspace", self.home),
            ("Processing", "Processing campaign", self.processing),
            ("Overview", "Execution overview", self.dashboard),
            ("Gallery", "Image gallery", self.gallery),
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
        side.addWidget(label("●  Local processing", "muted"))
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
        self.setStyleSheet(stylesheet(self.settings.theme == "Light"))

    def home(self, layout):
        layout.addWidget(label("Smarter Outdoor Execution Selection", "muted"))
        if self.startup_warning:
            layout.addWidget(label(self.startup_warning, "muted"))
        self.drop = Folder()
        self.drop.folder.connect(self.set_source)
        layout.addWidget(self.drop)
        setup, form_area = panel()
        form = QFormLayout()
        self.reference_box = self.path_field(form, "Reference artwork (optional)")
        self.reference_box.setPlaceholderText("Supplied artwork limits export to the best verified photo per creative")
        self.destination_box = self.path_field(form, "Output destination")
        self.destination_box.setText(self.settings.output)
        self.destination_box.setPlaceholderText("Defaults to the input folder")
        self.threshold = spin(self.settings.threshold)
        self.threshold.setSuffix(" / 100")
        form.addRow("Selection threshold", self.threshold)
        form_area.addLayout(form)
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
        self.drop.detail.setText(str(self.root))
        self.start.setEnabled(not self.thread)

    def processing(self, layout):
        frame, content = panel()
        self.stage = label("Ready", "section")
        self.progress = QProgressBar()
        self.process_preview = label("Current image")
        self.process_preview.setMinimumHeight(230)
        self.process_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.process_counts = label("", "muted")
        self.process_time = label("", "muted")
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
        self.status_filter = dropdown(["All decisions", "Selected", "Rejected", "Uncertain", "Duplicate",
                                       "Artwork", "Mockup", "Other image", "Error", "Similar photos"])
        self.traffic_filter = dropdown(["All traffic", "Visible vehicles", "Zero detected", "Unavailable"])
        self.light_filter = dropdown(["All light", "Daytime", "Nighttime", "Interior", "Uncertain"])
        self.order = dropdown(["Score ↓", "Score ↑", "OOH format", "Filename", "Resolution ↓", "Traffic ↓"])
        self.low_score = spin(0)
        self.high_score = spin(100)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a filename")
        filters = QGridLayout()
        for i, widget in enumerate((self.format_filter, self.status_filter, self.traffic_filter, self.light_filter,
                                    self.order, self.search, self.low_score, self.high_score)):
            controls = ("Format", "Decision", "Road activity", "Light", "Sort", "Filename", "Min. score", "Max. score")
            cell = QVBoxLayout()
            cell.addWidget(label(controls[i], "muted"))
            cell.addWidget(widget)
            filters.addLayout(cell, i//4, i%4)
        for column in range(4):
            filters.setColumnStretch(column, 1)
        layout.addLayout(filters)
        for combo in (self.format_filter, self.status_filter, self.traffic_filter, self.light_filter, self.order):
            combo.currentTextChanged.connect(self.filter_gallery)
        self.search.textChanged.connect(self.filter_gallery)
        self.low_score.valueChanged.connect(self.filter_gallery)
        self.high_score.valueChanged.connect(self.filter_gallery)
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
        view.activated.connect(lambda index: Detail(index.data(Qt.ItemDataRole.UserRole), self).exec())
        layout.addWidget(view, 1)

    def export_page(self, layout):
        frame, group = panel()
        self.export_status = label("No selections available.", "section")
        self.export_status.setWordWrap(True)
        group.addWidget(self.export_status)
        form = QFormLayout()
        self.export_destination = self.path_field(form, "Destination")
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
            "report": dropdown(["None", "JSON", "CSV"]),
            "heic_export": dropdown(["JPEG", "PNG"]), "theme": dropdown(["Dark", "Light"]),
        }
        names = ("Quality threshold", "Format evidence gate", "Similarity sensitivity", "Context weight multiplier (%)",
                 "Automatic export", "Accelerator", "Analysis report", "HEIC export format", "Color theme")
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
            new = Settings(**values, weights={k: float(w.text()) for k, w in self.weight_fields.items()},
                           formats=json.loads(self.format_editor.toPlainText()))
            new.save(self.directory)
        except (ValueError, TypeError, OSError) as exc:
            return self.notice("Settings could not be saved", str(exc))
        self.settings = new
        self.threshold.setValue(new.threshold)
        self.destination_box.setText(new.output)
        self.apply_theme()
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
        reference = self.reference_box.text().strip()
        reference = Path(reference) if reference else None
        if not self.root.is_dir() or (reference and not reference.is_dir()):
            return self.notice("Choose an existing folder", "Check the input and optional reference locations.")
        target = self.destination_box.text().strip()
        destination = Path(target) if target else self.root
        self.export_destination.setText(str(destination))
        settings = deepcopy(self.settings)
        settings.threshold = self.threshold.value()
        self.start_worker(self.root, reference, destination, settings)

    def start_export(self):
        if self.thread or self.session_root is None:
            return
        target = self.export_destination.text().strip()
        destination = Path(target) if target else self.session_root
        self.start_worker(self.session_root, None, destination, deepcopy(self.settings), self.rows)

    def start_worker(self, root, reference, destination, settings, rows=None):
        self.pending_root = root
        self.control = Control()
        self.thread = QThread(self)
        self.worker = Worker(root, reference, destination, settings, self.store, self.control, rows)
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
                if state.get("verified") is not None:
                    line += f"    ·    {state['verified']:,} artwork matches"
                line += f"    ·    {state['selected']:,} qualified    ·    {state['duplicates']:,} duplicates"
            self.process_counts.setText(line)
        if "elapsed" in state:
            fmt = lambda secs: time.strftime("%H:%M:%S", time.gmtime(secs))
            line = f"Elapsed {fmt(state['elapsed'])}"
            if state["eta"] is not None:
                line += f"    ·    About {fmt(state['eta'])} remaining"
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
        if self.worker.rows is None:
            self.run_notes = notes
        self.session_root = self.pending_root
        self.output = output or (self.output if not notes else None)
        self.refresh_history()
        self.refresh_results()
        summary = list(self.run_notes)
        if not any(export_plan(rows)):
            summary.insert(0, "No execution images qualified for export.")
        self.dashboard_note.setText("  ·  ".join(summary))
        if error:
            self.export_status.setText(error)
            self.notice("Export status", error)
        self.go("Export" if self.worker.rows is not None else "Overview")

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
        self.do_export.setEnabled(any(export_plan(self.rows)))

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
        self.session_root, self.rows = self.store.restore(item.data(Qt.ItemDataRole.UserRole))
        self.output = None
        self.export_destination.setText(str(self.session_root))
        self.refresh_results()
        self.dashboard_note.setText("Saved analysis. Run a new analysis to apply current reference artwork rules.")
        self.go("Overview")

    def refresh_results(self):
        rows = self.rows
        self.dashboard_note.setText("Run an analysis to see campaign results." if not rows else "")
        statuses = Counter(r["status"] for r in rows)
        selected = statuses["Selected"]
        scored = [r for r in rows if r.get("score") is not None]
        formats = Counter(r["format"] for r in scored)
        average = sum(r["score"] for r in scored)/len(scored) if scored else None
        metrics = (
            ("Images analyzed", len(rows)), ("Selected", selected), ("Rejected", statuses["Rejected"]),
            ("Exact duplicates", statuses["Duplicate"]), ("Creative artwork", statuses["Artwork"]),
            ("Uncertain", statuses["Uncertain"]), ("OOH formats", len(set(formats) - {"Unclassified"})),
            ("Average score", f"{average:.1f}" if average is not None else "—"),
            ("Selection rate", f"{selected/len(rows):.0%}" if rows else "—"),
        )
        empty(self.metrics)
        for i, (caption, value) in enumerate(metrics):
            block, content = panel()
            content.addWidget(label(str(value), "metric"))
            content.addWidget(label(caption, "muted"))
            self.metrics.addWidget(block, i//3, i%3)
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
        self.format_filter.blockSignals(True)
        self.format_filter.clear()
        self.format_filter.addItems(["All formats", *sorted({r.get("format") or "Unclassified" for r in rows})])
        self.format_filter.blockSignals(False)
        self.filter_gallery()
        plan = list(export_plan(rows))
        groups = Counter(str(group) for _, group in plan)
        self.export_summary.setText(f"{len(plan):,} original images · {len({group.parts[0] for _, group in plan}):,} format groups")
        self.export_tree.clear()
        for group, count in sorted(groups.items()):
            self.export_tree.addItem(f"{group}    ·    {count:,} images")
        self.export_status.setText(str(self.output) if self.output else "Ready to copy originals" if plan else "No qualifying execution images")
        self.do_export.setEnabled(bool(plan) and self.thread is None)
        self.open_output.setEnabled(self.output is not None)

    def filter_gallery(self):
        formats = self.format_filter.currentText()
        status = self.status_filter.currentText()
        traffic = self.traffic_filter.currentText()
        light = self.light_filter.currentText()
        term = self.search.text().casefold()
        low, high = self.low_score.value(), self.high_score.value()
        def eligible(row):
            score, count = row.get("score"), row.get("traffic")
            return (term in row["name"].casefold()
                    and (formats == "All formats" or formats == row.get("format"))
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

    def notice(self, title, message):
        dialog = QMessageBox(self)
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
            super().closeEvent(event)


def prod_dimensions(dimensions):
    return dimensions[0]*dimensions[1] if dimensions else 0
