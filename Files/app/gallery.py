from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from PySide6.QtCore import (QAbstractListModel, QModelIndex, QObject, QPointF, QRunnable, QRect,
                           QSize, Qt, QThreadPool, Signal)
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QSlider, QStyledItemDelegate, QVBoxLayout, QWidget)
from PIL.ImageQt import ImageQt

from .gemini_dialog import review_needed
from .imaging import load
from .orientation import display_orientation
from .orientation_corrections import AUTOMATIC, ORIENTATION_CHOICES, corrected_row


class GalleryModel(QAbstractListModel):
    def __init__(self):
        super().__init__()
        self.rows = []

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid():
            row = self.rows[index.row()]
            if role == Qt.ItemDataRole.UserRole:
                return row
            if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole):
                orientation = display_orientation(row) or "Uncertain display orientation"
                return f"{row['name']}, {row['status']}, {row.get('format', 'Unclassified')}, {orientation}"
            if role == Qt.ItemDataRole.ToolTipRole:
                return row["reason"]
        return None


class ImageSignals(QObject):
    ready = Signal(str, QImage)


class ThumbnailTask(QRunnable):
    def __init__(self, path, size, signals):
        super().__init__()
        self.path, self.size, self.signals = path, size, signals

    def run(self):
        image = QImage(self.path).scaled(self.size, Qt.AspectRatioMode.KeepAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation)
        self.signals.ready.emit(self.path, image)


class CardDelegate(QStyledItemDelegate):
    def __init__(self, colors, parent):
        super().__init__(parent)
        self.colors = colors
        self.cache = OrderedDict()
        self.pending = set()
        self.thumbnail_signals = ImageSignals(self)
        self.thumbnail_signals.ready.connect(self.thumbnail_ready)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)

    def thumbnail_ready(self, path, image):
        self.pending.discard(path)
        self.cache[path] = QPixmap.fromImage(image)
        if len(self.cache) > 160:
            self.cache.popitem(last=False)
        self.parent().viewport().update()

    def sizeHint(self, option, index):
        return QSize(249, 263)

    def paint(self, painter, option, index):
        row = index.data(Qt.ItemDataRole.UserRole)
        p = self.colors()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = option.rect.adjusted(5, 5, -5, -5)
        painter.setPen(QColor(p["border"]))
        painter.setBrush(QColor(p["panel"]))
        painter.drawRoundedRect(rect, 10, 10)
        x, y = rect.left(), rect.top()
        thumb_box = QRect(x+9, y+9, rect.width()-18, 136)
        painter.fillRect(thumb_box, QColor(p["bg"]))
        key = row.get("thumbnail")
        if key and key in self.cache:
            self.cache.move_to_end(key)
            pix = self.cache[key]
            painter.drawPixmap(thumb_box.center().x() - pix.width()//2,
                               thumb_box.center().y() - pix.height()//2, pix)
        elif key and key not in self.pending and len(self.pending) < 24:
            self.pending.add(key)
            self.pool.start(ThumbnailTask(key, thumb_box.size(), self.thumbnail_signals))
        painter.setPen(QColor(p["text"]))
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(x+10, y+165, painter.fontMetrics().elidedText(
            row["name"], Qt.TextElideMode.ElideMiddle, rect.width()-20))
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor(p["muted"]))
        fmt = row.get("format") or "Unclassified"
        orientation = display_orientation(row) or "Uncertain orientation"
        painter.drawText(x+10, y+185, painter.fontMetrics().elidedText(
            f"{orientation} · {fmt}", Qt.TextElideMode.ElideRight, rect.width()-20))
        width, height = row.get("dimensions") or (0, 0)
        metrics = f"{width} × {height}" if width else "Dimensions unavailable"
        if row.get("traffic") is not None:
            metrics += f" · {row['traffic']} vehicles"
        painter.drawText(x+10, y+202, metrics)
        status = row["status"]
        painter.setPen(QColor(p["green"] if status == "Selected" else p["amber"] if
                              status in {"Uncertain", "Error"} else p["accent"]))
        score = row.get("score")
        painter.drawText(x+10, y+220, status + (f"  ·  {score:g}/100 quality" if score is not None else ""))
        ref_score = row.get("reference_score")
        match = row.get("reference_name") or row.get("reference_status")
        if match:
            match += f"  ·  {ref_score:g}/100 match" if ref_score is not None else ""
            painter.setPen(QColor(p["muted"]))
            painter.drawText(x+10, y+239, painter.fontMetrics().elidedText(
                match, Qt.TextElideMode.ElideRight, rect.width()-20))
        painter.restore()


class PreviewSignals(QObject):
    ready = Signal(QImage, QImage, QImage)


def image_qt(image):
    return QImage(ImageQt(image)).copy()


def straighten(image, quad):
    points = np.float32(quad) * np.float32([image.width, image.height])
    spans = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    width = max(2, round((spans[0]+spans[2])/2))
    height = max(2, round((spans[1]+spans[3])/2))
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    transform = cv2.getPerspectiveTransform(points, target)
    pixels = cv2.warpPerspective(np.asarray(image), transform, (width, height))
    pixels = np.ascontiguousarray(pixels)
    return QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGB888).copy()


class PreviewTask(QRunnable):
    def __init__(self, row, signals):
        super().__init__()
        self.row, self.signals = row, signals

    def run(self):
        photo, reference, corrected = QImage(), QImage(), QImage()
        try:
            image, _, _ = load(Path(self.row["path"]), limit=1600)
            photo = image_qt(image)
            quad = self.row.get("region")
            if quad and len(quad) == 4:
                corrected = straighten(image, quad)
        except (OSError, ValueError, TypeError, cv2.error):
            pass
        reference_path = self.row.get("reference_path") or self.row.get("possible_reference_path")
        if reference_path:
            try:
                artwork, _, _ = load(Path(reference_path), limit=800)
                reference = image_qt(artwork)
            except (OSError, ValueError):
                pass
        self.signals.ready.emit(photo, reference, corrected)


class Detail(QDialog):
    def __init__(self, row, parent, feedback=None, orientation=None, gemini=None):
        super().__init__(parent)
        self.setWindowTitle(row["name"])
        self.resize(1120, 750)
        self.pix = QPixmap(row["thumbnail"]) if row.get("thumbnail") else QPixmap()
        self.row = row
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        layout.addLayout(left, 3)
        left.addWidget(QLabel("Execution photograph"))
        scroll = QScrollArea()
        self.view = QLabel("Preview unavailable")
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll.setWidget(self.view)
        scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(scroll, 1)
        bar = QHBoxLayout()
        self.zoom = QSlider(Qt.Orientation.Horizontal)
        self.zoom.setRange(10, 180)
        self.zoom.setValue(45)
        self.overlay = QCheckBox("Show estimated surface")
        self.overlay.setEnabled(bool(row.get("region")))
        self.overlay.setChecked(bool(row.get("region")))
        self.points = QCheckBox("Feature matches")
        self.feature_points = row.get("reference_points") or (row.get("reference_evidence") or {}).get("reference_points", ())
        self.points.setEnabled(bool(self.feature_points))
        bar.addWidget(QLabel("Zoom"))
        bar.addWidget(self.zoom, 1)
        bar.addWidget(self.overlay)
        bar.addWidget(self.points)
        left.addLayout(bar)
        self.reference_preview = self.corrected_preview = None
        if row.get("reference_path") or row.get("possible_reference_path") or row.get("region"):
            comparisons = QHBoxLayout()
            artwork_heading = "Possible artwork" if row.get("possible_reference_path") else "Reference artwork"
            self.reference_preview = self.preview_tile(comparisons, artwork_heading, "Reference preview unavailable")
            self.corrected_preview = self.preview_tile(comparisons, "Perspective-corrected region", "Detected region unavailable")
            left.addLayout(comparisons)
        metadata = QWidget()
        content = QVBoxLayout(metadata)
        heading = QLabel(row["name"])
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setObjectName("section")
        heading.setWordWrap(True)
        content.addWidget(heading)
        form = QFormLayout()
        self.gemini_button = None
        self.orientation_value = QLabel()
        self.orientation_value.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow("Display orientation", self.orientation_value)
        if orientation:
            orientation_row = QHBoxLayout()
            self.orientation_choice = QComboBox()
            self.orientation_choice.addItems(ORIENTATION_CHOICES)
            self.orientation_choice.setCurrentText(row.get("orientation_override", AUTOMATIC))
            self.orientation_choice.setToolTip("Choose how this photo is filed on its next export.")
            orientation_row.addWidget(self.orientation_choice, 1)
            self.orientation_save = QPushButton("Save")
            self.orientation_save.setEnabled(False)
            self.orientation_save.clicked.connect(lambda: self.save_orientation_selection(orientation))
            self.orientation_choice.currentTextChanged.connect(
                lambda choice: self.orientation_save.setEnabled(choice != self.row.get("orientation_override", AUTOMATIC))
            )
            orientation_row.addWidget(self.orientation_save)
            form.addRow("Set orientation", orientation_row)
        if gemini and orientation:
            self.gemini_button = QPushButton("Review with Gemini")
            self.gemini_button.setToolTip("Use for an uncertain orientation. A separate confirmation is required to upload the photo.")
            self.gemini_button.clicked.connect(lambda: self.request_gemini(gemini, orientation))
            form.addRow("", self.gemini_button)
        self.refresh_orientation()
        size = row.get("dimensions")
        score = row.get("score")
        fields = {
            "Decision": row["status"], "Execution quality": f"{score:g}/100" if score is not None else "Unavailable",
            "Artwork match score": f"{row['reference_score']:g}/100" if row.get("reference_score") is not None else None,
            "Campaign": row.get("campaign"),
            "Image type": row.get("type"), "OOH format": row.get("format"),
            "Format evidence": f"{row['confidence']}/100" if row.get("confidence") is not None else "Unavailable",
            "Display": row.get("display"), "Structure": row.get("structure"),
            "Automatic orientation evidence": row.get("orientation_basis"),
            "Display faces": row.get("display_face_count"),
            "Supplied physical size": row.get("physical_size"),
            "Approx. surface ratio": f"{row['ratio']}:1" if row.get("ratio") else None,
            "Dimensions": f"{size[0]} × {size[1]} px" if size else None, "Scene light": row.get("light"),
            "Visible objects": ", ".join(f"{k} ({v})" for k, v in (row.get("object_counts") or {}).items()),
            "Reference artwork": row.get("reference_name"),
            "Possible artwork": row.get("possible_reference_name"),
            "Reference verification": row.get("reference_status"),
            "Reference alignment": f"{row['reference_agreement']:.0%} of detailed regions" if
                row.get("reference_agreement") is not None else None,
        }
        for label, value in fields.items():
            if value is not None and value != "":
                field = QLabel(str(value))
                field.setTextFormat(Qt.TextFormat.PlainText)
                field.setWordWrap(True)
                form.addRow(label, field)
        content.addLayout(form)
        for label, value in row.get("components", {}).items():
            line = QLabel(f"{label}   {value:g}/100" if value is not None else f"{label}   Omitted")
            content.addWidget(line)
        additional = row.get("additional_matches") or []
        if additional:
            names = [match.get("name") or match.get("reference_name") for match in additional]
            content.addWidget(QLabel("Also verified · " + ", ".join(name for name in names if name)))
        notes = (row["reason"], row.get("match_reason"), row.get("reference_reason"),
                 row.get("similar_to"), row.get("duplicate_of"), *(row.get("feedback_notes") or ()))
        for text in dict.fromkeys(notes):
            if text:
                note = QLabel(text)
                note.setTextFormat(Qt.TextFormat.PlainText)
                note.setWordWrap(True)
                content.addWidget(note)
        if feedback:
            correction = QPushButton("Add local correction")
            correction.clicked.connect(lambda: feedback(row, self))
            content.addWidget(correction)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        content.addWidget(close)
        content.addStretch()
        info = QScrollArea()
        info.setWidget(metadata)
        info.setWidgetResizable(True)
        layout.addWidget(info, 2)
        self.zoom.valueChanged.connect(self.draw)
        self.overlay.toggled.connect(self.draw)
        self.points.toggled.connect(self.draw)
        self.draw()
        # Original and reference files can be large or linked from a slow local drive.
        self.preview_signals = PreviewSignals()
        self.preview_signals.ready.connect(self.set_images)
        QThreadPool.globalInstance().start(PreviewTask(row, self.preview_signals))

    def refresh_orientation(self):
        value = display_orientation(self.row) or "Uncertain"
        if self.row.get("orientation_override"):
            value += " · Manual"
        self.orientation_value.setText(value)
        if self.gemini_button:
            self.gemini_button.setEnabled(review_needed(self.row))

    def request_gemini(self, review, save):
        suggestion = review(self.row, self)
        if suggestion:
            self.orientation_choice.setCurrentText(suggestion)
            self.save_orientation_selection(save)

    def save_orientation_selection(self, save):
        choice = self.orientation_choice.currentText()
        if save(self.row, choice, self):
            self.row = corrected_row(self.row, choice)
            self.refresh_orientation()
            self.orientation_save.setEnabled(False)

    @staticmethod
    def preview_tile(parent, heading, fallback):
        layout = QVBoxLayout()
        layout.addWidget(QLabel(heading))
        tile = QLabel(fallback)
        tile.setMinimumHeight(140)
        tile.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tile.setWordWrap(True)
        layout.addWidget(tile)
        parent.addLayout(layout, 1)
        return tile

    def set_images(self, photo, reference, corrected):
        if not photo.isNull():
            self.pix = QPixmap.fromImage(photo)
            self.draw()
        for tile, image in ((self.reference_preview, reference), (self.corrected_preview, corrected)):
            if tile is not None and not image.isNull():
                tile.setPixmap(QPixmap.fromImage(image).scaled(
                    280, 150, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def draw(self):
        if self.pix.isNull():
            return
        width = max(1, self.pix.width() * self.zoom.value() // 100)
        display = self.pix.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
        if self.overlay.isChecked() or self.points.isChecked():
            painter = QPainter(display)
            if self.overlay.isChecked():
                painter.setPen(QPen(QColor("#3affe1"), 3))
                painter.drawPolygon(QPolygonF([QPointF(x*display.width(), y*display.height())
                                               for x, y in self.row["region"]]))
            if self.points.isChecked():
                painter.setPen(QPen(QColor("#ffcb77"), 3))
                for x, y in self.feature_points:
                    painter.drawEllipse(QPointF(x*display.width(), y*display.height()), 3, 3)
            painter.end()
        self.view.setPixmap(display)
        self.view.resize(display.size())
