from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import QAbstractListModel, QModelIndex, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QSlider, QStyledItemDelegate, QVBoxLayout, QWidget)
from PIL.ImageQt import ImageQt

from .imaging import load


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
                return f"{row['name']}, {row['status']}, {row.get('format', 'Unclassified')}"
            if role == Qt.ItemDataRole.ToolTipRole:
                return row["reason"]
        return None


class CardDelegate(QStyledItemDelegate):
    def __init__(self, colors, parent):
        super().__init__(parent)
        self.colors = colors
        self.cache = OrderedDict()

    def sizeHint(self, option, index):
        return QSize(249, 241)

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
        if key:
            if key in self.cache:
                self.cache.move_to_end(key)
            else:
                pix = QPixmap(key).scaled(thumb_box.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                          Qt.TransformationMode.SmoothTransformation)
                self.cache[key] = pix
                if len(self.cache) > 160:
                    self.cache.popitem(last=False)
            pix = self.cache[key]
            painter.drawPixmap(thumb_box.center().x() - pix.width()//2,
                               thumb_box.center().y() - pix.height()//2, pix)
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
        confidence = row.get("confidence")
        painter.drawText(x+10, y+185, fmt + (f" · {confidence}/100" if confidence is not None else ""))
        width, height = row.get("dimensions") or (0, 0)
        metrics = f"{width} × {height}" if width else "Dimensions unavailable"
        if row.get("traffic") is not None:
            metrics += f" · {row['traffic']} vehicles"
        painter.drawText(x+10, y+202, metrics)
        status = row["status"]
        painter.setPen(QColor(p["green"] if status == "Selected" else p["amber"] if
                              status in {"Uncertain", "Error"} else p["accent"]))
        score = row.get("score")
        painter.drawText(x+10, y+220, status + (f"  ·  {score:g}/100" if score is not None else ""))
        painter.restore()


class Detail(QDialog):
    def __init__(self, row, parent):
        super().__init__(parent)
        self.setWindowTitle(row["name"])
        self.resize(1060, 690)
        self.pix = QPixmap()
        try:
            image, _, _ = load(Path(row["path"]), limit=2400)
            self.pix = QPixmap.fromImage(QImage(ImageQt(image)))
        except Exception:
            if row.get("thumbnail"):
                self.pix = QPixmap(row["thumbnail"])
        self.row = row
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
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
        bar.addWidget(QLabel("Zoom"))
        bar.addWidget(self.zoom, 1)
        bar.addWidget(self.overlay)
        left.addLayout(bar)
        layout.addLayout(left, 3)
        metadata = QWidget()
        content = QVBoxLayout(metadata)
        heading = QLabel(row["name"])
        heading.setObjectName("section")
        heading.setWordWrap(True)
        content.addWidget(heading)
        form = QFormLayout()
        size = row.get("dimensions")
        score = row.get("score")
        fields = {
            "Decision": row["status"], "Score": f"{score:g}/100" if score is not None else "Unavailable",
            "Image type": row.get("type"), "OOH format": row.get("format"),
            "Format evidence": f"{row['confidence']}/100" if row.get("confidence") is not None else "Unavailable",
            "Display": row.get("display"), "Structure": row.get("structure"),
            "Surface group": row.get("size"),
            "Supplied physical size": row.get("physical_size"),
            "Approx. surface ratio": f"{row['ratio']}:1" if row.get("ratio") else None,
            "Dimensions": f"{size[0]} × {size[1]} px" if size else None, "Scene light": row.get("light"),
            "Visible objects": ", ".join(f"{k} ({v})" for k, v in (row.get("object_counts") or {}).items()),
            "Reference artwork": row.get("reference_name"),
            "Reference verification": row.get("reference_status"),
            "Reference alignment": f"{row['reference_agreement']:.0%} of detailed regions" if
                row.get("reference_agreement") is not None else None,
        }
        for label, value in fields.items():
            if value is not None and value != "":
                field = QLabel(str(value))
                field.setWordWrap(True)
                form.addRow(label, field)
        content.addLayout(form)
        for label, value in row.get("components", {}).items():
            line = QLabel(f"{label}   {value:g}/100" if value is not None else f"{label}   Omitted")
            content.addWidget(line)
        for text in (row["reason"], row.get("similar_to"), row.get("duplicate_of")):
            if text:
                label = QLabel(text)
                label.setWordWrap(True)
                content.addWidget(label)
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
        self.draw()

    def draw(self):
        if self.pix.isNull():
            return
        width = max(1, self.pix.width() * self.zoom.value() // 100)
        display = self.pix.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
        if self.overlay.isChecked():
            painter = QPainter(display)
            painter.setPen(QPen(QColor("#3affe1"), 3))
            painter.drawPolygon(QPolygonF([QPointF(x*display.width(), y*display.height())
                                           for x, y in self.row["region"]]))
            painter.end()
        self.view.setPixmap(display)
        self.view.resize(display.size())
