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
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, result TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
                    source TEXT NOT NULL, result TEXT NOT NULL, statistics TEXT);
            """)
            existing = {row[1] for row in db.execute("PRAGMA table_info(sessions)")}
            if "statistics" not in existing:
                try:
                    db.execute("ALTER TABLE sessions ADD COLUMN statistics TEXT")
                except sqlite3.OperationalError:
                    if "statistics" not in {row[1] for row in db.execute("PRAGMA table_info(sessions)")}:
                        raise

    def connect(self):
        return sqlite3.connect(self.directory / "analysis.sqlite3", timeout=15)

    def get(self, db, key):
        row = db.execute("SELECT result FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache(self, db, key, result):
        with db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(result)))

    def cache_many(self, db, items):
        if items:
            with db:
                db.executemany("INSERT OR REPLACE INTO cache VALUES (?, ?)",
                               ((key, json.dumps(result)) for key, result in items.items()))

    def remember(self, source, results, statistics=None):
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO sessions(source,result,statistics) VALUES (?,?,?)",
                       (str(source), json.dumps(results), json.dumps(statistics) if statistics is not None else None))
            db.execute("DELETE FROM sessions WHERE id NOT IN (SELECT id FROM sessions ORDER BY id DESC LIMIT 20)")

    def recent(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT id, created, source FROM sessions ORDER BY id DESC").fetchall()

    def restore(self, index, *, include_statistics=False):
        with closing(self.connect()) as db:
            source, results, statistics = db.execute(
                "SELECT source,result,statistics FROM sessions WHERE id=?", (index,)).fetchone()
        data = Path(source), json.loads(results)
        return (*data, json.loads(statistics) if statistics else {}) if include_statistics else data

    def disk_size(self):
        paths = [*self.directory.glob("analysis.sqlite3*"), *self.thumbnails.glob("*.jpg")]
        size = 0
        for path in paths:
            try:
                size += path.stat().st_size
            except FileNotFoundError:
                pass
        return size

    def clear(self):
        with closing(self.connect()) as db:
            with db:
                db.execute("DELETE FROM cache")
            db.execute("VACUUM")
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for path in self.thumbnails.glob("*.jpg"):
            path.unlink(missing_ok=True)
