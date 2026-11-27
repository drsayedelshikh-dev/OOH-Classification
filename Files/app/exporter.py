"""Copy selected originals into a uniquely reserved output folder."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import csv
import json
import re
import shutil
import hashlib
import logging
import stat

from .imaging import OUTPUT_PREFIX


def safe_name(text, limit=75):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text).strip(" .")[:limit].rstrip(" .") or "Unclassified"
    if re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])", value.split(".")[0]):
        value = "_" + value
    return value


def export_plan(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["status"] == "Selected" and row["type"] == "Execution" and row["score"] is not None:
            grouped[row["format"]].append(row)
    used_format_names = set()
    for name, selected in sorted(grouped.items()):
        group = safe_name(name.replace(" ", "_"))
        suffix = 2
        while group.casefold() in used_format_names:
            group = f"{safe_name(name.replace(' ', '_'))}_{suffix}"
            suffix += 1
        used_format_names.add(group.casefold())
        sizes = {r.get("size") for r in selected if r.get("size")}
        for row in selected:
            nested = row.get("size") if len(sizes) > 1 else None
            directory = Path(group)
            if nested:
                directory /= safe_name(nested.replace(" ", "_"))
            yield row, directory


def export(root, destination, rows, report, control, progress):
    plan = list(export_plan(rows))
    if not plan:
        return None
    destination.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    sources = []
    for row, group in plan:
        control.check()
        original = Path(row["path"])
        resolved = original.resolve(strict=True)
        if original.is_symlink() or not resolved.is_relative_to(root):
            raise ValueError(f"Source is outside the input folder: {original.name}")
        sources.append((row, group, resolved))
    if sum(path.stat().st_size for _, _, path in sources) > shutil.disk_usage(destination).free:
        raise OSError("The output destination has insufficient free space.")
    prefix = OUTPUT_PREFIX + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    published = None
    for i in range(1, 10_000):
        candidate = destination / (prefix if i == 1 else f"{prefix}_{i}")
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        except PermissionError as exc:
            raise PermissionError(f"Cannot create an export folder in {destination}. Choose a writable folder.") from exc
        published = candidate
        break
    if published is None:
        raise OSError("Could not reserve an export folder.")
    seen = set()
    try:
        for i, (row, group, path) in enumerate(sources, 1):
            control.check()
            target_dir = published / group
            target_dir.mkdir(parents=True, exist_ok=True)
            stem, ext = safe_name(path.stem, 130), path.suffix
            filename, number = stem + ext, 2
            while str(group / filename).casefold() in seen:
                filename = f"{stem}_{number}{ext}"
                number += 1
            target = target_dir / filename
            checksum = hashlib.sha256()
            with path.open("rb") as original, target.open("xb") as copied:
                while block := original.read(1024 * 1024):
                    control.check()
                    copied.write(block)
                    checksum.update(block)
            if checksum.hexdigest() != row["digest"]:
                raise ValueError(f"Source changed since analysis: {path.name}")
            shutil.copystat(path, target)
            seen.add(str(group / filename).casefold())
            progress(dict(stage="Copying and verifying originals", done=i, total=len(plan)))
        if report == "JSON":
            (published / "analysis.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        if report == "CSV":
            with (published / "analysis.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                fields = "path name status type format score confidence traffic dimensions reference_name reference_status reference_inliers reference_agreement reason".split()
                writer = csv.DictWriter(stream, fields, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: ("'" + v if isinstance(v, str) and v.lstrip().startswith(
                        ("=", "+", "-", "@")) else v) for k, v in row.items() if k in fields})
        control.check()
        return published
    except BaseException:
        try:
            shutil.rmtree(published, onexc=remove_readonly)
        except OSError:
            logging.exception("Could not remove incomplete export %s", published)
        raise


def remove_readonly(function, path, error):
    if not isinstance(error, PermissionError):
        raise error
    Path(path).chmod(stat.S_IWRITE | stat.S_IREAD)
    function(path)
