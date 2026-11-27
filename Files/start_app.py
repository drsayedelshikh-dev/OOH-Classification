"""Start the portable desktop application and surface startup failures."""
import ctypes
import os
from pathlib import Path
import traceback


def launch():
    try:
        from main import main
        return main()
    except Exception:
        details = traceback.format_exc()
        folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "OOH Intelligence"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            log = folder / "startup.log"
            log.write_text(details, encoding="utf-8")
            notice = f"OOH Intelligence could not start. Details are in:\n{log}"
        except OSError:
            notice = details[-1800:]
        ctypes.windll.user32.MessageBoxW(None, notice, "OOH Intelligence", 0x10)
        return 1


if __name__ == "__main__":
    raise SystemExit(launch())
