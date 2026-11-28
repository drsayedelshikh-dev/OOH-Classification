"""Explicit, single-photo Gemini orientation reviews for the desktop gallery."""
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
)

from .gemini_review import GeminiReviewError, review_orientation
from .orientation import display_orientation

ORIENTATION_CHOICES = ("Vertical", "Horizontal")


def can_offer_review(row, *, strict=False):
    return bool(
        row.get("digest") and row.get("path")
        and row.get("status") == "Selected" and row.get("type") == "Execution" and row.get("score") is not None
        and (not (strict or row.get("reference_required")) or row.get("reference_status") == "Confirmed match")
    )


def review_needed(row):
    return display_orientation(row) is None and row.get("orientation_override") not in ORIENTATION_CHOICES


def text_label(text=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class ReviewSignals(QObject):
    finished = Signal(object, str)


class ReviewTask(QRunnable):
    def __init__(self, path, digest, key):
        super().__init__()
        self.path, self.digest, self.key = path, digest, key
        self.signals = ReviewSignals()

    def run(self):
        result = None
        error = ""
        try:
            result = review_orientation(self.path, self.key, expected_digest=self.digest)
        except GeminiReviewError as exc:
            error = str(exc)
        except Exception:
            # Network exceptions can contain sensitive request details.
            error = "The review could not finish. Check your connection and try again."
        finally:
            self.key = ""
        self.signals.finished.emit(result, error)


class GeminiSession(QObject):
    """One in-flight request and a temporary API key for this app window."""

    finished = Signal(object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.key = ""
        self.busy = False

    def start(self, row, key):
        if self.busy:
            return False
        self.key = key
        self.busy = True
        task = ReviewTask(Path(row["path"]), row["digest"], key)
        task.signals.finished.connect(self.complete, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(task)
        return True

    def complete(self, result, error):
        self.busy = False
        self.finished.emit(result, error)


class GeminiReviewDialog(QDialog):
    def __init__(self, row, session, preview, parent=None):
        super().__init__(parent)
        self.row, self.session, self.preview = row, session, QPixmap(preview)
        self.attempted = False
        self.suggestion = None
        self.setWindowTitle("Review display orientation with Gemini")
        self.resize(660, 560)

        content = QVBoxLayout(self)
        heading = text_label(row["name"])
        heading.setObjectName("section")
        content.addWidget(heading)
        self.photo_view = QLabel()
        self.photo_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo_view.setMinimumHeight(160)
        if not self.preview.isNull():
            content.addWidget(self.photo_view)
            self.draw_preview()

        warning = text_label(
            "Google receives a JPEG copy up to 1,280 pixels on the longest side, with image metadata removed. "
            "Google may use free-tier submissions to improve its products. Only submit public or approved "
            "photos free of confidential and personal information. Free-tier projects have usage limits. "
            "A key from a billed project can incur charges."
        )
        content.addWidget(warning)

        form = QFormLayout()
        key_row = QHBoxLayout()
        self.key = QLineEdit(session.key)
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setMaxLength(256)
        self.key.setPlaceholderText("Enter your Gemini API key")
        key_row.addWidget(self.key, 1)
        self.forget = QPushButton("Forget key")
        self.forget.clicked.connect(self.forget_key)
        key_row.addWidget(self.forget)
        form.addRow("API key", key_row)
        content.addLayout(form)
        content.addWidget(text_label("The key stays in memory until you close the app or forget it."))
        self.consent = QCheckBox("I have permission and agree to send this photo to Google for one review.")
        self.consent.setChecked(False)
        content.addWidget(self.consent)
        self.status = text_label()
        content.addWidget(self.status)
        content.addStretch()

        actions = QHBoxLayout()
        self.review = QPushButton("Review with Gemini")
        self.review.setObjectName("primary")
        self.review.clicked.connect(self.start_review)
        actions.addWidget(self.review)
        self.apply = QPushButton("Apply orientation")
        self.apply.setEnabled(False)
        self.apply.clicked.connect(self.accept)
        actions.addWidget(self.apply)
        actions.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        actions.addWidget(close)
        content.addLayout(actions)

        for control in (self.review, self.apply, close, self.forget):
            control.setAutoDefault(False)
        self.key.textChanged.connect(self.update_review)
        self.consent.toggled.connect(self.update_review)
        self.session.finished.connect(self.review_finished)
        self.update_review()

    def update_review(self):
        self.review.setEnabled(
            not self.attempted and not self.session.busy and bool(self.key.text().strip())
            and self.consent.isChecked()
        )

    def forget_key(self):
        self.session.key = ""
        self.key.clear()

    def start_review(self):
        if not self.review.isEnabled():
            return
        if self.session.start(self.row, self.key.text().strip()):
            self.attempted = True
            self.key.setEnabled(False)
            self.consent.setEnabled(False)
            self.status.setText("Waiting for Gemini. The request may already have been sent. Closing this window discards the result.")
            self.update_review()

    def review_finished(self, result, error):
        if not self.attempted:
            self.update_review()
            return
        if error:
            self.status.setText(error)
            return
        orientation = result.orientation
        if orientation in ORIENTATION_CHOICES:
            self.suggestion = orientation
            self.status.setText(f"Gemini suggests {orientation}. {result.reason}")
            self.apply.setEnabled(True)
        else:
            self.status.setText(f"Gemini could not determine the orientation. {result.reason}")
        if result.region and not self.preview.isNull():
            self.draw_preview(result.region)

    def draw_preview(self, region=None):
        photo = self.preview.scaled(550, 200, Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
        if region:
            painter = QPainter(photo)
            painter.setPen(QPen(QColor("#3affe1"), 2))
            painter.drawPolygon(QPolygonF([
                QPointF(x*photo.width(), y*photo.height()) for x, y in region
            ]))
            painter.end()
            self.photo_view.setToolTip("Estimated display outline from Gemini")
        self.photo_view.setPixmap(photo)

    def accept(self):
        if self.suggestion in ORIENTATION_CHOICES:
            super().accept()

    def done(self, result):
        self.session.finished.disconnect(self.review_finished)
        self.key.clear()
        super().done(result)
