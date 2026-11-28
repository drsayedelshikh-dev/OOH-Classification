"""Dialogs for recording and transferring local campaign feedback."""
from pathlib import Path
import sqlite3

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout,
)

from .feedback import Feedback


def _plain(text):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def _choose(combo, value):
    index = combo.findData(value)
    combo.setCurrentIndex(max(0, index))


class FeedbackDialog(QDialog):
    def __init__(self, feedback, campaign, row, valid_formats, *, references=(), rows=(), parent=None):
        super().__init__(parent)
        self.feedback = feedback
        self.campaign = campaign
        self.row = row
        self.setWindowTitle("Campaign feedback")
        self.resize(610, 355)
        layout = QVBoxLayout(self)
        layout.addWidget(_plain(row.get("name") or "Execution photo"))
        layout.addWidget(_plain(f"Campaign · {campaign or 'General'}"))
        self.read_error = None
        try:
            prior = feedback.get(campaign, row.get("digest")) or {}
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.read_error = str(exc)
            prior = {}
        form = QFormLayout()
        self.reference = QComboBox()
        self.reference.addItem("Use automatic match", None)
        self.reference.addItem("Exclude this artwork identification", "")
        reference_names = {}
        for entry in references:
            key = entry.get("id") or entry.get("reference_id")
            if key:
                reference_names[key] = entry.get("name") or entry.get("reference_name") or key[:16]
        if row.get("reference_id"):
            reference_names.setdefault(row["reference_id"], row.get("reference_name") or "Matched artwork")
        if prior.get("reference_id"):
            reference_names.setdefault(prior["reference_id"], f"Saved artwork {prior['reference_id'][:12]}")
        for identity, name in sorted(reference_names.items(), key=lambda item: item[1].casefold()):
            self.reference.addItem(name, identity)
        _choose(self.reference, "" if prior.get("reject_artwork") else prior.get("reference_id"))
        form.addRow("Expected artwork", self.reference)

        self.formats = QComboBox()
        self.formats.addItem("Use detected format", None)
        available = set(valid_formats) | {"Unclassified"}
        if prior.get("format"):
            available.add(prior["format"])
        for fmt in sorted(available, key=str.casefold):
            self.formats.addItem(fmt, fmt)
        _choose(self.formats, prior.get("format"))
        form.addRow("OOH format", self.formats)

        self.quality = QComboBox()
        self.quality.addItem("Use automatic quality decision", None)
        self.quality.addItem("Exclude for execution quality", "reject_quality")
        self.quality.addItem("Reviewer found quality acceptable", "quality_ok")
        _choose(self.quality, "reject_quality" if prior.get("reject_quality") else
                "quality_ok" if prior.get("quality_ok") else None)
        form.addRow("Execution quality", self.quality)

        self.duplicate = QComboBox()
        self.duplicate.setEditable(True)
        self.duplicate.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.duplicate.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.duplicate.setMinimumContentsLength(30)
        self.duplicate.addItem("Use automatic grouping", None)
        self.duplicate.addItem("Mark as a distinct photograph", "")
        candidates = {}
        for candidate in rows:
            digest = candidate.get("digest")
            if digest and digest != row.get("digest") and candidate.get("status") not in {"Duplicate", "Error"}:
                location = Path(candidate.get("path") or "")
                name = candidate.get("name") or location.name or digest[:12]
                candidates.setdefault(digest, f"{name} · {location.parent.name}" if location.parent.name else name)
        if prior.get("duplicate_of"):
            candidates.setdefault(prior["duplicate_of"], f"Saved related photo {prior['duplicate_of'][:12]}")
        for identity, name in sorted(candidates.items(), key=lambda item: item[1].casefold()):
            self.duplicate.addItem(name, identity)
        _choose(self.duplicate, "" if prior.get("distinct") else prior.get("duplicate_of"))
        form.addRow("Duplicate grouping", self.duplicate)
        layout.addLayout(form)

        hint = _plain("Reanalyze the campaign to apply saved feedback. A reviewer’s approval still requires automatic artwork verification and the quality threshold.")
        hint.setObjectName("muted")
        layout.addWidget(hint)
        if self.read_error:
            layout.addWidget(_plain(self.read_error))

        controls = QHBoxLayout()
        transfer = QPushButton("Import or export feedback")
        transfer.clicked.connect(self._open_files)
        controls.addWidget(transfer)
        controls.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(self.read_error is None)
        controls.addWidget(buttons)
        layout.addLayout(controls)

    def _open_files(self):
        FeedbackFilesDialog(self.feedback, self.campaign, self).exec()

    def _save(self):
        reference = self.reference.currentData()
        quality = self.quality.currentData()
        duplicate = self.duplicate.currentData()
        index = self.duplicate.currentIndex()
        if index < 0 or self.duplicate.currentText() != self.duplicate.itemText(index):
            QMessageBox.information(self, "Duplicate grouping", "Select one of the photographs in the dropdown.")
            return
        correction = {
            "reference_id": reference,
            "reject_artwork": reference == "",
            "format": self.formats.currentData(),
            "reject_quality": quality == "reject_quality",
            "quality_ok": quality == "quality_ok",
            "distinct": duplicate == "",
            "duplicate_of": duplicate,
        }
        try:
            self.feedback.put(self.campaign, self.row["digest"], correction)
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Feedback could not be saved", str(exc))
            return
        self.accept()


class FeedbackFilesDialog(QDialog):
    def __init__(self, feedback: Feedback, campaign, parent=None):
        super().__init__(parent)
        self.feedback = feedback
        self.campaign = campaign
        self.setWindowTitle("Campaign feedback files")
        self.resize(485, 180)
        layout = QVBoxLayout(self)
        layout.addWidget(_plain(f"Campaign · {campaign or 'General'}"))
        self.status = _plain("")
        layout.addWidget(self.status)
        layout.addWidget(_plain("JSON files contain review choices and image hashes. Importing merges feedback for this campaign."))
        controls = QHBoxLayout()
        import_button = QPushButton("Import JSON")
        import_button.clicked.connect(self._import)
        export_button = QPushButton("Export JSON")
        export_button.clicked.connect(self._export)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        for button in (import_button, export_button, close_button):
            controls.addWidget(button)
        layout.addLayout(controls)
        try:
            count = len(self.feedback.for_campaign(self.campaign))
            self.status.setText(f"{count:,} saved corrections")
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status.setText(str(exc))

    def _import(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Import feedback", "", "JSON files (*.json)")
        if filename:
            try:
                count = self.feedback.load(filename, self.campaign)
            except (OSError, ValueError, sqlite3.Error) as exc:
                QMessageBox.warning(self, "Feedback import failed", str(exc))
            else:
                self.status.setText(f"Imported {count:,} corrections. Reanalyze to apply them.")

    def _export(self):
        filename, _ = QFileDialog.getSaveFileName(self, "Export feedback", "campaign-feedback.json", "JSON files (*.json)")
        if filename:
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix(".json")
            try:
                count = self.feedback.dump(path, self.campaign)
            except (OSError, ValueError, sqlite3.Error) as exc:
                QMessageBox.warning(self, "Feedback export failed", str(exc))
            else:
                self.status.setText(f"Exported {count:,} corrections to {path.name}.")
