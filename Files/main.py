import logging
from logging.handlers import RotatingFileHandler
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from app.config import DATA
from app.ui import Window


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("OOH Intelligence")
    app.setStyle("Fusion")
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(DATA / "application.log", maxBytes=2_000_000,
                                      backupCount=2, encoding="utf-8")
        logging.basicConfig(handlers=[handler], level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s")
        window = Window()
    except OSError as exc:
        QMessageBox.critical(None, "OOH Intelligence", f"Could not open application data. {exc}")
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
