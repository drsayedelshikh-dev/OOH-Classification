"""SQLite cache and session history with per-thread connections."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

from .config import DATA

class Store:
    def __init__(self, directory=DATA):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.thumbnails = directory / "thumbnails"
        self.thumbnails.mkdir(exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, result TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
                    source TEXT NOT NULL, result TEXT NOT NULL);
            """)

    def connect(self):
        return sqlite3.connect(self.directory / "analysis.sqlite3", timeout=15)

    def get(self, db, key):
        row = db.execute("SELECT result FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache(self, db, key, result):
        with db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(result)))

    def remember(self, source, results):
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO sessions(source,result) VALUES (?,?)", (str(source), json.dumps(results)))
            db.execute("DELETE FROM sessions WHERE id NOT IN (SELECT id FROM sessions ORDER BY id DESC LIMIT 20)")

    def recent(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT id, created, source FROM sessions ORDER BY id DESC").fetchall()

    def restore(self, index):
        with closing(self.connect()) as db:
            source, results = db.execute("SELECT source,result FROM sessions WHERE id=?", (index,)).fetchone()
        return Path(source), json.loads(results)

    def clear(self):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM cache")
        for path in self.thumbnails.glob("*.jpg"):
            path.unlink(missing_ok=True)
