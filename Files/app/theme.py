def palette(light):
    return {
        "bg": "#eef2f8" if light else "#0c121e",
        "rail": "#f9fbff" if light else "#101827",
        "panel": "#ffffff" if light else "#151f31",
        "hover": "#e6edf9" if light else "#22334d",
        "border": "#d8e1ef" if light else "#29394f",
        "text": "#152238" if light else "#ecf2fc",
        "muted": "#51647d" if light else "#a5b4cb",
        "accent": "#2360d6" if light else "#6f9dff",
        "green": "#087756" if light else "#65d7af",
        "amber": "#926014" if light else "#ffcb77",
    }


def stylesheet(light):
    p = palette(light)
    return """
QWidget { background: %(bg)s; color: %(text)s; font: 10pt 'Segoe UI'; }
QWidget#rail { background: %(rail)s; border-right: 1px solid %(border)s; }
QLabel { background: transparent; }
QLabel#title { font-size: 25pt; font-weight: 650; }
QLabel#brand { font-size: 16pt; font-weight: 700; }
QLabel#section { font-size: 13pt; font-weight: 650; }
QLabel#muted { color: %(muted)s; }
QLabel#metric { font-size: 22pt; font-weight: 650; color: %(accent)s; }
QLabel#mark { font-size: 15pt; font-weight: 750; color: white; background: #2659b9; border-radius: 10px; }
QFrame#panel, QFrame#drop { background: %(panel)s; border: 1px solid %(border)s; border-radius: 12px; }
QFrame#drop { border: 1px dashed %(accent)s; }
QFrame#drop QLabel { border: none; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
 background: %(panel)s; border: 1px solid %(border)s; border-radius: 7px; padding: 8px;
}
QPushButton { padding: 9px 15px; font-weight: 600; }
QPushButton:hover { background: %(hover)s; }
QPushButton:disabled { color: %(muted)s; }
QPushButton#primary { background: #285ec8; color: #ffffff; border-color: #5281df; }
QPushButton#primary:hover { background: #346dda; }
QPushButton#primary:disabled { background: %(panel)s; color: %(muted)s; border-color: %(border)s; }
QPushButton#nav { background: transparent; border: 1px solid transparent; text-align: left; }
QPushButton#nav:checked, QPushButton#nav:hover { background: %(hover)s; color: %(accent)s; }
QListView, QScrollArea { border: none; }
QListWidget { background: %(panel)s; border-radius: 8px; padding: 4px; }
QListWidget::item { padding: 8px; }
QProgressBar { border: 1px solid %(border)s; border-radius: 7px; background: %(panel)s; text-align: center; }
QProgressBar::chunk { background: #4479e0; border-radius: 5px; }
QToolTip { color: %(text)s; background: %(panel)s; }
""" % p
