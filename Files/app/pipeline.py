"""Bounded local batch analysis with independent selection and feature caches."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Condition
import hashlib
import json
import logging
import os
import tempfile
import time

import cv2

from .analysis import evaluate, rescore, timed
from .config import MODELS
from .duplicates import SimilarityIndex, select_diverse
from .feedback import Feedback, apply_duplicate_feedback, apply_feedback
from .imaging import EXTENSIONS, discover, file_digest, load, perceptual
from .models import Models
from .references import ARTWORK_CACHE_VERSION, CampaignMatcher, Reference, artwork

ANALYSIS_VERSION = 22
ORIENTATION_REVISION = 3
FEATURE_VERSION = 20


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


def stable_key(namespace, values):
    return namespace + ":" + hashlib.sha256(
        json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def source_stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def fingerprint(path, root, control):
    start = time.perf_counter()
    # Pause is applied by the consumer. Never block a queued worker on
    # pause while the owner might be closing the executor after an error.
    if control.cancelled:
        raise Cancelled()
    try:
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("The source is no longer inside the input folder.")
        stamp = source_stamp(path)
        digest = file_digest(path)
        if source_stamp(path) != stamp:
            raise ValueError("The image changed during scanning.")
        return path, digest, stamp, time.perf_counter()-start, None
    except (OSError, ValueError) as exc:
        return path, None, None, time.perf_counter()-start, exc


def fingerprints(files, root, control, workers, queue_size):
    if workers == 1:
        for path in files:
            yield fingerprint(path, root, control)
        return
    paths = iter(files)
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ooh-files")
    try:
        queue = deque(pool.submit(fingerprint, path, root, control)
                      for path in (next(paths, None) for _ in range(queue_size)) if path is not None)
        while queue:
            control.check()
            item = queue.popleft().result()
            path = next(paths, None)
            if path is not None:
                queue.append(pool.submit(fingerprint, path, root, control))
            yield item
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


class DeferredModels:
    """Skip ONNX initialization entirely when cache or screening settles a run."""
    def __init__(self, factory, settings, folder, profile):
        self.factory, self.settings, self.folder, self.profile = factory, settings, folder, profile
        self.instance = None

    def __getattr__(self, name):
        if self.instance is None:
            with timed(self.profile, "Model initialization"):
                if self.factory is Models:
                    self.instance = self.factory(self.settings.gpu, self.folder,
                                                 workers=self.settings.workers, memory=self.settings.memory)
                else:
                    self.instance = self.factory(self.settings.gpu, self.folder)
        return getattr(self.instance, name)

    def run_notes(self):
        return self.instance.notes if self.instance is not None else ["No new AI inference was needed."]

    def provider(self):
        vision = getattr(self.instance, "vision", None)
        if vision is not None and hasattr(vision, "get_providers"):
            return vision.get_providers()[0]
        return "Unavailable" if self.instance is not None else "Not used this run"


def reference_paths(reference, root):
    if not reference:
        return ()
    paths = (reference,) if isinstance(reference, (str, os.PathLike)) else reference
    selected = tuple(dict.fromkeys(Path(value).resolve(strict=True) for value in paths))
    for path in selected:
        if path == root or path in root.parents:
            raise ValueError("Choose reference artwork outside the input root, or a dedicated subfolder.")
        if path.is_file() and path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f"Unsupported reference image: {path.name}")
    return selected


def index_references(selected, store, control, profile, notes):
    refs, records, pixels, digests = [], [], set(), set()
    files = tuple(dict.fromkeys(path for entry in selected for path in
                               (discover(entry, checkpoint=control.check) if entry.is_dir() else [entry])))
    with timed(profile, "Reference indexing"), closing(store.connect()) as db:
        for path in files:
            control.check()
            try:
                if path.is_symlink():
                    continue
                digest = file_digest(path)
                key = ARTWORK_CACHE_VERSION + digest
                cached = store.get(db, key)
                if cached is None:
                    image, _, identity = load(path, limit=1600, identity=True)
                    cached = {"identity": identity, "features": artwork(image)}
                    store.cache(db, key, cached)
                identity = cached["identity"]
                if identity not in pixels:
                    records.append({"id": identity, "name": path.name, "path": str(path),
                                    "matchable": cached["features"] is not None})
                    if cached["features"] is not None:
                        refs.append(Reference(path.name, identity, cached["features"], str(path)))
                    else:
                        notes.append(f"Too little distinctive detail to verify {path.name}.")
                pixels.add(identity)
                digests.add(digest)
            except (OSError, ValueError, cv2.error):
                logging.warning("Could not index reference %s", path, exc_info=True)
                notes.append(f"Skipped unreadable reference artwork {path.name}.")
    return refs, records, pixels, digests


def save_thumbnail(image, path):
    image.thumbnail((460, 320))
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
        partial = Path(stream.name)
    try:
        image.save(partial, format="JPEG", quality=83)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def copy_duplicate(row, previous, reason):
    row.update({k: previous.get(k) for k in (
        "thumbnail", "type", "format", "dimensions", "confidence", "region", "size", "ratio", "light",
        "reference_id", "reference_name", "reference_path", "reference_status", "reference_score",
        "display_orientation", "orientation_basis", "display_face_count", "artwork_aspect_ratio")})
    row.update(status="Duplicate", score=None, duplicate_of=previous.get("duplicate_of") or previous["path"],
               duplicate_cluster=previous.setdefault("duplicate_cluster", previous["digest"][:16]),
               reason=f"{reason}. An equivalent source is already represented.")


def decide(row, settings, required):
    if required and row.get("type") != "Artwork" and row.get("reference_status") != "Confirmed match":
        status = row.get("reference_status")
        if status in ("Probable match", "Uncertain match", "Unable to analyze"):
            return "Uncertain"
        return "Rejected"
    score = row.get("score")
    if score is not None and row.get("type") == "Execution":
        return "Selected" if score >= settings.threshold else "Rejected"
    if row.get("type") == "Execution":
        return "Uncertain"
    return row.get("type", "Uncertain")


def analyze(root, reference, output, settings, store, control, progress, model_factory=Models,
            model_folder=MODELS, *, statistics=None):
    settings.validate()
    started = time.perf_counter()
    cpu_started = time.process_time()
    profile = defaultdict(float)
    notes = []
    stats = statistics if statistics is not None else {}
    stats.update(cache_hits=0, cache_misses=0, cache_saved_seconds=0.0)
    progress({"stage": "Scanning folders"})
    with timed(profile, "Folder scanning"):
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Choose an existing input folder.")
        selected_refs = reference_paths(reference, root)
        exclusions = [store.directory, *(p for p in selected_refs if p.is_dir())]
        if output and root in Path(output).resolve().parents:
            exclusions.append(Path(output))
        selected_files = {p for p in selected_refs if p.is_file()}
        files = [p for p in discover(root, exclusions, control.check, lambda err: notes.append(str(err)))
                 if p not in selected_files]
    required = bool(selected_refs)
    campaign = settings.campaign.strip() or root.name
    stats.update(reference_required=required, campaign=campaign, reference_names=[], references=[],
                 total=len(files), orientation_revision=ORIENTATION_REVISION)
    if not files:
        stats.update(profile=dict(profile), elapsed=time.perf_counter()-started, cache_size=store.disk_size())
        return [], ["No supported images were found.", *notes]

    refs, records, ref_pixels, ref_digests = [], [], set(), set()
    if required:
        progress({"stage": "Indexing supplied reference artwork", "total": len(files), "done": 0})
        refs, records, ref_pixels, ref_digests = index_references(selected_refs, store, control, profile, notes)
        if not refs:
            notes.append("No matchable artwork could be indexed. Strict reference verification is still required.")
    stats["reference_names"] = records
    stats["references"] = [{f"reference_{key}": row[key] for key in ("id", "name", "path")} for row in records]
    matcher = CampaignMatcher(refs, mode=settings.mode, threshold=settings.match_threshold) if required else None
    models = DeferredModels(model_factory, settings, model_folder, profile)
    signature = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                 for p in sorted(model_folder.glob("*"))
                 if p.is_file() and p.suffix in (".onnx", ".json")]
    feature_settings = [FEATURE_VERSION, signature, model_factory.__module__, model_factory.__qualname__, settings.mode, settings.gpu]
    analysis_settings = [ANALYSIS_VERSION, feature_settings, settings.confidence, settings.formats,
                         [(r.identity, r.path) for r in refs] if required else None,
                         sorted(ref_pixels), settings.match_threshold if required else None]
    correction_db = Feedback(store.directory)
    feedback = correction_db.for_campaign(campaign)
    workers = settings.workers or min(3, max(1, (os.cpu_count() or 2)//2))
    if settings.memory == "Low":
        workers = min(2, workers)
    queue_size = max(2, workers*2)
    similar = SimilarityIndex(settings.sensitivity)
    rows, exact, pixels = [], {}, {}
    qualified = duplicates = confirmed = unmatched = uncertain = 0
    last_progress = 0.
    processing_started = time.perf_counter()
    with closing(store.connect()) as db, closing(fingerprints(files, root, control, workers, queue_size)) as stream:
        pending = {}
        def cached(key):
            return pending[key] if key in pending else store.get(db, key)
        try:
            for i, (path, digest, stamp, io_time, error) in enumerate(stream, 1):
                control.check()
                profile["File hashing"] += io_time
                row = {"path": str(path), "name": path.name, "campaign": campaign,
                       "reference_required": required}
                try:
                    if error:
                        raise error
                    row["digest"] = digest
                    if digest in exact:
                        with timed(profile, "Duplicate detection"):
                            copy_duplicate(row, exact[digest], "Identical file bytes")
                    else:
                        hint = str(path.relative_to(root))
                        thumb = store.thumbnails / f"{digest}.jpg"
                        with timed(profile, "Cache lookup"):
                            cache_key = stable_key("analysis", [analysis_settings, digest, hint])
                            feature_key = stable_key("features", [feature_settings, digest])
                            result = cached(cache_key)
                        if result is not None:
                            stats["cache_hits"] += 1
                            stats["cache_saved_seconds"] += result.get("work_seconds", 0)
                            identity = result["pixel_digest"]
                            if not thumb.is_file():
                                with timed(profile, "Image decoding"):
                                    image, _, _ = load(path)
                                with timed(profile, "Thumbnail generation"):
                                    save_thumbnail(image, thumb)
                        else:
                            stats["cache_misses"] += 1
                            work_start = time.perf_counter()
                            with timed(profile, "Image decoding"):
                                limit = {"Fast": 1000, "Balanced": 1200, "Deep Analysis": 1600}[settings.mode]
                                image, dimensions, identity = load(path, limit=limit, identity=True)
                            if source_stamp(path) != stamp:
                                raise ValueError("The image changed during analysis.")
                            if identity not in pixels:
                                features = cached(feature_key) or {}
                                previous_keys = set(features)
                                result = evaluate(image, dimensions, hint, models, settings, matcher,
                                                  digest in ref_digests or identity in ref_pixels,
                                                  profile=profile, checkpoint=control.check, image_features=features)
                                result.update(pixel_digest=identity, phash=perceptual(image),
                                              dimensions=list(dimensions), work_seconds=time.perf_counter()-work_start)
                                pending[cache_key] = result
                                if set(features) != previous_keys:
                                    pending[feature_key] = features
                            if not thumb.is_file():
                                with timed(profile, "Thumbnail generation"):
                                    save_thumbnail(image, thumb)
                        if identity in pixels:
                            with timed(profile, "Duplicate detection"):
                                copy_duplicate(row, pixels[identity], "Identical decoded pixels")
                        else:
                            row.update(result, thumbnail=str(thumb))
                            with timed(profile, "Selection and scoring"):
                                rescore(row, settings)
                                row["status"] = decide(row, settings, required)
                                correction = feedback.get(digest, {})
                                apply_feedback(row, correction, settings.formats)
                            pixels[identity] = row
                            if (not required or row.get("reference_status") == "Confirmed match") and not correction.get("distinct"):
                                with timed(profile, "Duplicate detection"):
                                    similar.add(row)
                        exact[digest] = row
                except Cancelled:
                    raise
                except Exception:
                    logging.warning("Analysis failed for %s", path, exc_info=True)
                    row.update(status="Error", type="Error", format="Unclassified", score=None,
                               reference_status="Unable to analyze" if required else None,
                               reason="Could not read or analyze this image. Check the local log for details.")
                for internal in ("embedding", "phash", "pixel_digest", "work_seconds"):
                    row.pop(internal, None)
                rows.append(row)
                if len(pending) >= 24:
                    with timed(profile, "Cache writes"):
                        store.cache_many(db, pending)
                    pending.clear()
                qualified += row["status"] == "Selected"
                duplicates += row["status"] == "Duplicate"
                match_status = row.get("reference_status") if row["status"] != "Duplicate" else None
                confirmed += match_status == "Confirmed match"
                unmatched += match_status == "No match"
                uncertain += match_status in ("Probable match", "Uncertain match", "Unable to analyze")
                now = time.perf_counter()
                rate = i / max(.001, now-processing_started)
                if i <= 3 or i == len(files) or now-last_progress >= .2:
                    progress(dict(stage="Checking artwork and scoring verified photos" if required else
                                        "Screening and analyzing execution photos", total=len(files), done=i,
                                  current=row, elapsed=now-started, eta=(len(files)-i)/rate if i >= 5 else None,
                                  selected=qualified, duplicates=duplicates, verified=confirmed if required else None,
                                  confirmed=confirmed, unmatched=unmatched, uncertain=uncertain,
                                  cache_hits=stats["cache_hits"], cache_misses=stats["cache_misses"],
                                  rate=rate, profile=dict(profile)))
                    last_progress = now
        finally:
            with timed(profile, "Cache writes"):
                store.cache_many(db, pending)
    control.check()
    with timed(profile, "Selection and scoring"):
        apply_duplicate_feedback(rows, feedback)
        if settings.diversity:
            select_diverse(rows)
    elapsed = time.perf_counter()-started
    stats.update(profile=dict(profile), elapsed=elapsed, rate=len(rows)/max(.001, elapsed),
                 cache_size=store.disk_size(), gpu_provider=models.provider(),
                 confirmed=confirmed, unmatched=unmatched, uncertain=uncertain, duplicates=duplicates,
                 selected=sum(row["status"] == "Selected" for row in rows), workers=workers)
    from .diagnostics import process_resources
    stats.update(process_resources())
    if stats.get("cpu_seconds") is not None:
        stats["cpu_seconds"] = max(0, stats["cpu_seconds"]-cpu_started)
        stats["cpu_average_percent"] = 100*stats["cpu_seconds"]/max(.001, elapsed)
    if required:
        notes.append(f"{confirmed:,} photos matched supplied artwork. Only confirmed, qualifying photos can export.")
    return rows, [*models.run_notes(), *notes]
