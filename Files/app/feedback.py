"""Store campaign review corrections locally, scoped to exact image content."""
from contextlib import closing
from pathlib import Path
import json
import re
import sqlite3
import tempfile


_DIGEST = re.compile(r"[0-9a-fA-F]{64}\Z")
_FLAGS = frozenset({"reject_artwork", "reject_quality", "quality_ok", "distinct"})
_TEXT = {"reference_id": 256, "format": 200}
_MAX_IMPORT_BYTES = 16 * 1024 * 1024


def _digest(value):
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError("Feedback requires a valid SHA-256 image digest.")
    return value.lower()


def _campaign(value):
    if not isinstance(value, str) or len(value) > 400:
        raise ValueError("The campaign name must be at most 400 characters.")
    return value.strip().casefold()


def _values(value, image_digest):
    if not isinstance(value, dict) or not value.keys() <= (_FLAGS | _TEXT.keys() | {"duplicate_of"}):
        raise ValueError("The file contains an unsupported feedback field.")
    result = {}
    for name, item in value.items():
        if name in _FLAGS:
            if type(item) is not bool:
                raise ValueError(f"{name} must be true or false.")
            if item:
                result[name] = True
        elif item is not None and item != "":
            if name == "duplicate_of":
                result[name] = _digest(item)
            elif isinstance(item, str) and len(item) <= _TEXT[name] and item.strip():
                result[name] = item.strip()
            else:
                raise ValueError(f"Invalid value for {name}.")
    if result.get("duplicate_of") == image_digest:
        raise ValueError("Choose a different image as the duplicate representative.")
    if result.get("distinct") and result.get("duplicate_of"):
        raise ValueError("Choose either a duplicate representative or mark the image as distinct.")
    if result.get("reject_quality") and result.get("quality_ok"):
        raise ValueError("Choose a single quality correction.")
    if result.get("reject_artwork") and result.get("reference_id"):
        raise ValueError("Choose either an expected artwork or reject the artwork match.")
    return result


class Feedback:
    """A portable corrections store independent of the analysis cache."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "feedback.sqlite3"
        with closing(self._connect()) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    campaign TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    result TEXT NOT NULL,
                    PRIMARY KEY (campaign, digest)
                )
            """)

    def _connect(self):
        return sqlite3.connect(self.database, timeout=10)

    def get(self, campaign, digest):
        with closing(self._connect()) as db:
            row = db.execute("SELECT result FROM feedback WHERE campaign=? AND digest=?",
                             (_campaign(campaign), _digest(digest))).fetchone()
        return json.loads(row[0]) if row else None

    def for_campaign(self, campaign):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT digest, result FROM feedback WHERE campaign=?", (_campaign(campaign),))
            return {digest: json.loads(result) for digest, result in rows}

    @staticmethod
    def _write(db, campaign, digest, correction):
        if correction:
            db.execute("""
                INSERT INTO feedback(campaign, digest, result) VALUES (?, ?, ?)
                ON CONFLICT(campaign, digest) DO UPDATE SET result=excluded.result
            """, (campaign, digest, json.dumps(correction, ensure_ascii=False)))
        else:
            db.execute("DELETE FROM feedback WHERE campaign=? AND digest=?", (campaign, digest))

    def put(self, campaign, digest, values):
        scope = _campaign(campaign)
        identity = _digest(digest)
        validated = _values(values, identity)
        with closing(self._connect()) as db, db:
            self._write(db, scope, identity, validated)

    def dump(self, path, campaign):
        path = Path(path)
        corrections = self.for_campaign(campaign)
        payload = {"version": 1, "campaign": campaign.strip(), "corrections": corrections}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(payload, output, ensure_ascii=False, indent=2, sort_keys=True)
                output.write("\n")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return len(corrections)

    def load(self, path, campaign):
        scope = _campaign(campaign)
        with Path(path).open("rb") as source:
            contents = source.read(_MAX_IMPORT_BYTES + 1)
        if len(contents) > _MAX_IMPORT_BYTES:
            raise ValueError("The feedback file is larger than 16 MB.")
        payload = json.loads(contents)
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("This feedback file is not a supported version.")
        if _campaign(payload.get("campaign")) != scope:
            raise ValueError("The feedback file belongs to a different campaign.")
        entries = payload.get("corrections")
        if not isinstance(entries, dict):
            raise ValueError("The feedback file has no valid correction list.")
        validated = {}
        for digest, values in entries.items():
            identity = _digest(digest)
            validated[identity] = _values(values, identity)
        with closing(self._connect()) as db, db:
            for identity, correction in validated.items():
                self._write(db, scope, identity, correction)
        return len(validated)

    @staticmethod
    def apply(corrections, row, valid_formats):
        apply_feedback(row, corrections.get(row.get("digest")), valid_formats)


def apply_feedback(row, correction, valid_formats):
    """Apply local review choices without upgrading algorithmic eligibility."""
    if not correction or row.get("status") in {"Duplicate", "Error"}:
        return
    chosen_format = correction.get("format")
    notes = []
    if row.get("type") == "Execution" and chosen_format and (
        chosen_format == "Unclassified" or chosen_format in valid_formats
    ):
        if chosen_format != row.get("format"):
            row["automatic_format"] = row.get("format")
            row["automatic_format_confidence"] = row.get("confidence")
            row["format"] = chosen_format
            row["confidence"] = None
            notes.append("OOH format set by campaign feedback.")
    expected = correction.get("reference_id")
    if correction.get("reject_artwork") or (expected and expected != row.get("reference_id")):
        notes.append("Campaign feedback excludes this artwork identification.")
        row["feedback_artwork_rejected"] = True
        if row.get("reference_status") in {"Confirmed match", "Verified"}:
            row["automatic_reference_status"] = row["reference_status"]
            row["reference_status"] = "Uncertain match"
    if correction.get("reject_quality"):
        notes.append("Campaign feedback excludes this photo for execution quality.")
        row["feedback_quality_rejected"] = True
    elif correction.get("quality_ok"):
        notes.append("A reviewer marked the execution quality as acceptable.")
    if row.get("status") == "Selected" and (
        row.get("feedback_artwork_rejected") or row.get("feedback_quality_rejected")
    ):
        row["status"] = "Rejected"
        row["reason"] = " ".join(notes)
    if notes:
        row["feedback_notes"] = notes


def apply_duplicate_feedback(rows, corrections):
    """Use manual relationship labels for current photos and preserve exact-copy decisions."""
    current = {row["digest"]: row for row in rows if row.get("digest")
               and row.get("status") not in {"Duplicate", "Error"}}
    graph = {}
    for digest, correction in corrections.items():
        row = current.get(digest)
        if row is None:
            continue
        if correction.get("distinct"):
            row.pop("similar_to", None)
            row.pop("duplicate_cluster", None)
            continue
        target = correction.get("duplicate_of")
        representative = current.get(target)
        if representative is None or corrections.get(target, {}).get("distinct"):
            continue
        if row.get("reference_id") != representative.get("reference_id"):
            continue
        row["similar_to"] = representative.get("path")
        graph.setdefault(digest, set()).add(target)
        graph.setdefault(target, set()).add(digest)
    seen = set()
    for digest in graph:
        if digest in seen:
            continue
        component = set()
        pending = [digest]
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(graph[node] - component)
        seen.update(component)
        cluster = "feedback-" + min(component)[:16]
        for member in component:
            current[member]["duplicate_cluster"] = cluster
