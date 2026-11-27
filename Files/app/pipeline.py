"""Batch processing, interruption and conservative duplicate policy."""
from contextlib import closing
from pathlib import Path
from threading import Condition
import hashlib
import json
import logging
import time
import tempfile

import cv2
import numpy as np

from .analysis import evaluate
from .config import MODELS
from .imaging import discover, file_digest, load, perceptual
from .models import Models
from .references import Reference, artwork, select_best

CACHE_VERSION = 7
REFERENCE_CACHE_VERSION = 8


class Cancelled(Exception):
    pass


class Control:
    def __init__(self):
        self.condition = Condition()
        self.paused = False
        self.cancelled = False

    def pause(self, state):
        with self.condition:
            self.paused = state
            self.condition.notify_all()

    def cancel(self):
        with self.condition:
            self.cancelled = True
            self.condition.notify_all()

    def check(self):
        with self.condition:
            self.condition.wait_for(lambda: self.cancelled or not self.paused)
            if self.cancelled:
                raise Cancelled()


def analyze(root, reference, output, settings, store, control, progress, model_factory=Models,
            model_folder=MODELS):
    settings.validate()
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Choose an existing input folder.")
    if reference and reference.resolve() == root:
        raise ValueError("Choose a separate reference folder.")
    output_exclusions = (output,) if output and root in output.resolve().parents else ()
    if reference and any(p == reference.resolve() for p in root.parents):
        raise ValueError("The reference folder cannot contain the input folder.")
    started = time.monotonic()
    progress({"stage": "Scanning folders"})
    scan_errors = []
    files = list(discover(root, (*output_exclusions, reference, store.directory), control.check,
                          lambda error: scan_errors.append(str(error))))
    rows, exact, pixels, similar = [], {}, {}, []
    selected = duplicates = verified = 0
    if not files:
        return rows, ["No supported images were found.", *scan_errors]
    progress({"stage": "Loading local models", "total": len(files), "done": 0})
    control.check()
    models = model_factory(settings.gpu, model_folder)
    model_signature = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                       for p in sorted(model_folder.glob("*")) if p.is_file()]
    reference_hashes, reference_ids = set(), set()
    references = [] if reference else None
    if reference:
        progress({"stage": "Indexing supplied reference artwork", "total": len(files), "done": 0})
        with closing(store.connect()) as db:
            for path in discover(reference, checkpoint=control.check):
                control.check()
                try:
                    digest = file_digest(path)
                    key = "artwork-v1:" + digest
                    cached = store.get(db, key)
                    if cached is None:
                        image, _, identity = load(path, identity=True)
                        cached = {"identity": identity, "features": artwork(image)}
                        store.cache(db, key, cached)
                    identity = cached["identity"]
                    if identity not in reference_hashes and cached["features"] is not None:
                        references.append(Reference(path.name, identity, cached["features"]))
                    reference_hashes.add(identity)
                    reference_ids.add(digest)
                except (OSError, ValueError, cv2.error):
                    logging.warning("Could not index reference %s", path, exc_info=True)
                    scan_errors.append(f"Skipped unreadable reference artwork {path.name}.")
        if not references:
            scan_errors.append("No matchable artwork could be indexed. Reference verification remains required.")
    analysis_settings = [settings.threshold, settings.confidence, settings.traffic, settings.weights, settings.formats]
    version = [REFERENCE_CACHE_VERSION if reference else CACHE_VERSION, model_signature, models.notes,
               analysis_settings, [(r.identity, r.name) for r in references] if reference else None, sorted(reference_ids)]
    previous_version = [CACHE_VERSION, *version[1:]]
    setup_elapsed = time.monotonic() - started
    last_progress = 0.0
    with closing(store.connect()) as db:
        for i, path in enumerate(files, 1):
            control.check()
            row = {"path": str(path), "name": path.name}
            try:
                if not path.resolve(strict=True).is_relative_to(root) or path.is_symlink():
                    raise ValueError("The source is no longer inside the input folder.")
                digest = file_digest(path)
                row["digest"] = digest
                if digest in exact:
                    copy_duplicate(row, exact[digest], "Identical file bytes")
                else:
                    hint = str(path.relative_to(root))
                    cache_key = hashlib.sha256(json.dumps([version, digest, hint]).encode()).hexdigest()
                    analysis = store.get(db, cache_key)
                    if analysis is None and reference:
                        legacy_key = hashlib.sha256(json.dumps([previous_version, digest, hint]).encode()).hexdigest()
                        cached = store.get(db, legacy_key)
                        # V03 checked artwork only after classifying a likely execution.
                        if cached and cached.get("reference_status") in ("Verified", "Unverified"):
                            analysis = cached
                    thumb = store.thumbnails / f"{digest}.jpg"
                    if analysis is None or not thumb.is_file():
                        image, dimensions, identity = load(path, identity=True)
                        if analysis is None:
                            analysis = evaluate(image, dimensions, hint, models, settings, references,
                                                digest in reference_ids or identity in reference_hashes)
                            analysis.update(pixel_digest=identity, phash=perceptual(image), dimensions=list(dimensions))
                            store.cache(db, cache_key, analysis)
                        image.thumbnail((460, 320))
                        with tempfile.NamedTemporaryFile(dir=thumb.parent, suffix=".partial", delete=False) as stream:
                            partial = Path(stream.name)
                        try:
                            image.save(partial, format="JPEG", quality=83)
                            partial.replace(thumb)
                        finally:
                            partial.unlink(missing_ok=True)
                    row.update(analysis, thumbnail=str(thumb))
                    identity = row["pixel_digest"]
                    if identity in pixels:
                        copy_duplicate(row, pixels[identity], "Identical decoded pixels")
                    else:
                        pixels[identity] = row
                        score = row["score"]
                        row["status"] = ("Selected" if score >= settings.threshold else "Rejected") if score is not None else row["type"]
                        if row.get("reference_status") == "Unverified":
                            row["status"] = "Rejected"
                        elif row["status"] == "Execution":
                            row["status"] = "Uncertain"
                        if not reference or row.get("reference_status") == "Verified":
                            find_similar(row, similar, settings.sensitivity)
                    exact[digest] = row
            except Exception:
                logging.warning("Analysis failed for %s", path, exc_info=True)
                row.update(status="Error", type="Error", format="Unclassified", score=None,
                           reason="Could not read or analyze this image. Check the local log for details.")
            row.pop("embedding", None)
            row.pop("phash", None)
            row.pop("pixel_digest", None)
            rows.append(row)
            selected += row["status"] == "Selected"
            duplicates += row["status"] == "Duplicate"
            verified += row["status"] != "Duplicate" and row.get("reference_status") == "Verified"
            elapsed = time.monotonic() - started
            if i <= 3 or i == len(files) or elapsed - last_progress >= .20:
                progress(dict(stage="Checking reference artwork and scoring verified photos" if reference else
                                    "Analyzing images and classifying placements",
                              total=len(files), done=i, current=row, elapsed=elapsed,
                              eta=((elapsed-setup_elapsed)/i)*(len(files)-i) if i >= 3 else None,
                              selected=selected, duplicates=duplicates, verified=verified if reference else None))
                last_progress = elapsed
    control.check()
    if reference:
        select_best(rows)
        scan_errors.append(f"{verified:,} photos matched supplied artwork. "
                           "Export is limited to the highest-scoring qualifying photo per verified artwork.")
    return rows, [*models.notes, *scan_errors]


def copy_duplicate(row, previous, reason):
    row.update({k: previous.get(k) for k in (
        "thumbnail", "type", "format", "dimensions", "confidence", "region", "size", "ratio", "light")})
    row.update(status="Duplicate", score=None, duplicate_of=previous.get("duplicate_of") or previous["path"],
               reason=f"{reason}. An equivalent source is already represented.")


def find_similar(row, candidates, sensitivity):
    embedding = row.get("embedding")
    vector = np.asarray(embedding, dtype=np.float32) if embedding is not None else None
    phash = row["phash"]
    for other_hash, other_vector, other in candidates:
        distance = (phash ^ other_hash).bit_count()
        if distance <= sensitivity and (vector is None or other_vector is None or vector @ other_vector >= .97):
            row["similar_to"] = other
            break
    candidates.append((phash, vector, row["path"]))
