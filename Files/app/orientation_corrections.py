"""Local placement folder corrections keyed by the original photo digest."""
from contextlib import closing

AUTOMATIC = "Automatic"
ORIENTATION_CHOICES = (AUTOMATIC, "Vertical", "Horizontal", "Uncertain")

_TABLE = """
    CREATE TABLE IF NOT EXISTS orientation_corrections (
        digest TEXT PRIMARY KEY,
        orientation TEXT NOT NULL CHECK(orientation IN ('Vertical','Horizontal','Uncertain'))
    )
"""


def corrected_row(row, orientation):
    """Keep machine orientation, artwork evidence and score intact."""
    out = dict(row)
    if orientation == AUTOMATIC:
        out.pop("orientation_override", None)
    else:
        out["orientation_override"] = orientation
    return out


def save_orientation(store, digest, orientation):
    if not digest or orientation not in ORIENTATION_CHOICES:
        raise ValueError("A photo and a valid orientation are required.")
    with closing(store.connect()) as db, db:
        db.execute(_TABLE)
        if orientation == AUTOMATIC:
            db.execute("DELETE FROM orientation_corrections WHERE digest=?", (digest,))
        else:
            db.execute(
                """INSERT INTO orientation_corrections(digest, orientation) VALUES (?,?)
                   ON CONFLICT(digest) DO UPDATE SET orientation=excluded.orientation""",
                (digest, orientation),
            )


def apply_orientation_corrections(store, rows):
    if not rows:
        return rows
    with closing(store.connect()) as db:
        db.execute(_TABLE)
        corrections = dict(db.execute("SELECT digest, orientation FROM orientation_corrections"))
    return [
        corrected_row(row, corrections.get(row.get("digest"), AUTOMATIC))
        if row.get("digest") in corrections or "orientation_override" in row else row
        for row in rows
    ]
