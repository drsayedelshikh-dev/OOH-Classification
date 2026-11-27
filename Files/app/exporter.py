"""Export selected images with optional encoding for HEIC and HEIF inputs."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import csv
from tempfile import SpooledTemporaryFile
import json
import re
import shutil
import hashlib
import logging
import stat

from PIL import Image, ImageOps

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


def export(root, destination, rows, report, control, progress, *, heic_format="JPEG"):
    if heic_format not in ("JPEG", "PNG"):
        raise ValueError("Choose JPEG or PNG for HEIC export.")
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
    exported_paths = {}
    try:
        for i, (row, group, path) in enumerate(sources, 1):
            control.check()
            target_dir = published / group
            target_dir.mkdir(parents=True, exist_ok=True)
            stem, ext = safe_name(path.stem, 130), path.suffix
            convert = ext.lower() in {".heic", ".heif", ".hif"}
            if convert:
                ext = ".jpg" if heic_format == "JPEG" else ".png"
            filename, number = stem + ext, 2
            while str(group / filename).casefold() in seen:
                filename = f"{stem}_{number}{ext}"
                number += 1
            target = target_dir / filename
            with target.open("xb") as output:
                if convert:
                    try:
                        with SpooledTemporaryFile(max_size=16 * 1024 * 1024) as snapshot:
                            copy_verified(path, snapshot, row["digest"], control)
                            snapshot.seek(0)
                            encode_heic(snapshot, output, heic_format, control)
                    except OSError as exc:
                        raise OSError(f"Could not export {path.name} as {heic_format}: {exc}") from exc
                else:
                    copy_verified(path, output, row["digest"], control)
            shutil.copystat(path, target)
            exported_paths[row["path"]] = (group / filename).as_posix()
            seen.add(str(group / filename).casefold())
            progress(dict(stage="Exporting selected images", done=i, total=len(plan)))
        if report in ("JSON", "CSV"):
            rows = [dict(row, exported_file=exported_paths.get(row["path"])) for row in rows]
        if report == "JSON":
            (published / "analysis.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        if report == "CSV":
            with (published / "analysis.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                fields = "path name status type format score confidence traffic dimensions reference_name reference_status reference_inliers reference_agreement exported_file reason".split()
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


def copy_verified(path, output, expected_digest, control):
    checksum = hashlib.sha256()
    with path.open("rb") as original:
        while block := original.read(1024 * 1024):
            control.check()
            output.write(block)
            checksum.update(block)
    if checksum.hexdigest() != expected_digest:
        raise ValueError(f"Source changed since analysis: {path.name}")


def encode_heic(snapshot, output, image_format, control):
    with Image.open(snapshot) as source:
        if source.width * source.height > 65_000_000:
            raise ValueError("HEIC export exceeds the 65 megapixel decoding limit.")
        oriented = ImageOps.exif_transpose(source)
        has_alpha = "A" in oriented.getbands()
        image = oriented.convert("RGBA" if has_alpha else "RGB")
        options = {}
        if profile := oriented.info.get("icc_profile"):
            options["icc_profile"] = profile
        if image_format == "JPEG":
            if has_alpha:
                background = Image.new("RGB", image.size, "white")
                background.paste(image, mask=image.getchannel("A"))
                image = background
            options.update(quality=95, subsampling=0)
        control.check()
        image.save(output, format=image_format, **options)


def remove_readonly(function, path, error):
    if not isinstance(error, PermissionError):
        raise error
    Path(path).chmod(stat.S_IWRITE | stat.S_IREAD)
    function(path)
