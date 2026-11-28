"""Export selected images with optional encoding for HEIC and HEIF inputs."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import SpooledTemporaryFile
from time import perf_counter
import csv
import hashlib
import json
import logging
import re
import shutil
import stat

from PIL import Image, ImageOps

from .config import DEFAULT_HEIC_EXPORT, LEGACY_CAMPAIGN_FORMAT_SIZE, ORGANIZATIONS
from .html_report import write_campaign_report
from .imaging import OUTPUT_PREFIX
from .orientation import display_orientation


ORGANIZATION_MODES = ORGANIZATIONS
(CAMPAIGN_ARTWORK_FORMAT, ARTWORK_FORMAT, FORMAT_ARTWORK, CAMPAIGN_FORMAT,
 FORMAT_ONLY, ORIENTATION_ONLY) = ORGANIZATION_MODES
CAMPAIGN_FORMAT_SIZE = CAMPAIGN_FORMAT
HEIC_EXTENSIONS = {".heic", ".heif", ".hif"}
CONFIRMED = "Confirmed match"
_REPORT_FILENAMES = {"JSON": "analysis.json", "CSV": "analysis.csv", "HTML": "campaign_report.html"}


def safe_name(text, limit=75):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text).strip(" .")[:limit].rstrip(" .") or "Unclassified"
    if re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])", value.split(".")[0]):
        value = "_" + value
    return value


def _folder_component(label, names, identity=None):
    key = identity if identity is not None else label
    if key not in names:
        base = safe_name(label.replace(" ", "_"))
        taken = {name.casefold() for name in names.values()}
        name, suffix = base, 2
        while name.casefold() in taken:
            name = f"{base}_{suffix}"
            suffix += 1
        names[key] = name
    return names[key]


def _artwork_match(data):
    return data.get("reference_status") == CONFIRMED and data.get("reference_id") and data.get("reference_name")


def export_plan(rows, *, organization=CAMPAIGN_ARTWORK_FORMAT, campaign_name="",
                reference_required=False, multi_artwork=False):
    if organization == LEGACY_CAMPAIGN_FORMAT_SIZE:
        organization = CAMPAIGN_FORMAT
    if organization not in ORGANIZATION_MODES:
        raise ValueError("Choose a supported export organization.")
    rows = list(rows)
    strict = reference_required or any(row.get("reference_required") is True for row in rows)
    grouped = defaultdict(list)
    selected_sources = set()
    for row in rows:
        if row["status"] != "Selected" or row["type"] != "Execution" or row["score"] is None:
            continue
        if strict and not _artwork_match(row):
            continue
        identity = row.get("digest") or row["path"]
        if identity in selected_sources:
            continue
        selected_sources.add(identity)
        grouped[_export_format(row.get("format"))].append(row)

    names = {}
    artwork_names = {}
    campaign = safe_name((campaign_name or "Campaign").replace(" ", "_"))
    artwork_folders = strict and organization in (CAMPAIGN_ARTWORK_FORMAT, ARTWORK_FORMAT, FORMAT_ARTWORK)
    for fmt, selected in sorted(grouped.items()):
        format_folder = Path(_folder_component(fmt, names)) if fmt else Path()
        for row in selected:
            if not artwork_folders:
                group = _orientation_folder(row)
                if organization == ORIENTATION_ONLY:
                    yield row, group
                    continue
                if organization == CAMPAIGN_FORMAT:
                    group /= campaign
                yield row, group / format_folder
                continue

            matches = [row]
            if multi_artwork:
                matches.extend(match for match in row.get("additional_matches") or () if _artwork_match(match))
            used_artworks = set()
            for match in matches:
                artwork_id = match["reference_id"]
                if artwork_id in used_artworks:
                    continue
                used_artworks.add(artwork_id)
                artwork_folder = _folder_component(Path(match["reference_name"]).stem, artwork_names, artwork_id)
                # Secondary regions are normalized in the same photograph.
                evidence = match if match is row else {"dimensions": row.get("dimensions"), **match}
                if match is not row and row.get("orientation_override"):
                    evidence["orientation_override"] = row["orientation_override"]
                group = _orientation_folder(evidence)
                if organization == FORMAT_ARTWORK:
                    yield row, group / format_folder / artwork_folder
                else:
                    if organization == CAMPAIGN_ARTWORK_FORMAT:
                        group /= campaign
                    yield row, group / artwork_folder / format_folder


def _export_format(value):
    if not isinstance(value, str) or not value.strip():
        return ""
    label = value.strip()
    if safe_name(label.replace(" ", "_")).casefold() in ("unknown", "unclassified"):
        return ""
    return label


def _orientation_folder(row):
    return Path(display_orientation(row) or "Uncertain_Orientation")


def export(root, destination, rows, report, control, progress, *, heic_format=DEFAULT_HEIC_EXPORT,
           organization=CAMPAIGN_ARTWORK_FORMAT, campaign_name="", reference_required=False,
           multi_artwork=False, statistics=None):
    if heic_format not in ("Original", "JPEG", "PNG"):
        raise ValueError("Choose Original, JPEG, or PNG for HEIC export.")
    if report not in {*_REPORT_FILENAMES, "None"}:
        raise ValueError("Choose a supported export report.")
    export_start = perf_counter()
    rows = list(rows)
    plan = list(export_plan(rows, organization=organization, campaign_name=campaign_name,
                            reference_required=reference_required, multi_artwork=multi_artwork))
    if not plan and report != "HTML":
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
    exported_paths = defaultdict(list)
    try:
        for i, (row, group, path) in enumerate(sources, 1):
            control.check()
            target_dir = published / group
            target_dir.mkdir(parents=True, exist_ok=True)
            stem, ext = safe_name(path.stem, 130), path.suffix
            convert = heic_format != "Original" and ext.lower() in HEIC_EXTENSIONS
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
            exported_paths[row["path"]].append((group / filename).as_posix())
            seen.add(str(group / filename).casefold())
            progress(dict(stage="Exporting selected images", done=i, total=len(plan)))
        control.check()
    except BaseException:
        try:
            shutil.rmtree(published, onexc=remove_readonly)
        except OSError:
            logging.exception("Could not remove incomplete export %s", published)
        raise

    if statistics is not None:
        statistics.setdefault("profile", {})["Export"] = perf_counter() - export_start
    if report != "None":
        from .pipeline import Cancelled

        report_start = perf_counter()
        progress(dict(stage="Preparing optional report", done=len(plan), total=len(plan)))
        try:
            _write_report(published, rows, report, exported_paths, statistics or {}, control)
        except (OSError, ValueError):
            logging.exception("Images exported, but the optional report could not be written")
            progress(dict(stage="Images exported", done=len(plan), total=len(plan),
                          report_error="The optional analysis report could not be written."))
        except Cancelled:
            progress(dict(stage="Images exported", done=len(plan), total=len(plan),
                          report_error="The optional analysis report was cancelled."))
        if statistics is not None:
            statistics["profile"]["Report"] = perf_counter() - report_start
    return published


def _write_report(destination, rows, report, exported_paths, statistics, control):
    report_file = destination / _REPORT_FILENAMES[report]
    partial = report_file.with_suffix(".partial")
    report_rows = []
    for row in rows:
        paths = exported_paths.get(row["path"], [])
        report_rows.append(dict(row, display_orientation=display_orientation(row),
                                exported_file=paths[0] if paths else None, exported_files=paths))
    try:
        with partial.open("x", encoding="utf-8-sig" if report == "CSV" else "utf-8", newline="") as stream:
            if report == "JSON":
                json.dump(report_rows, stream, ensure_ascii=False, indent=2)
            elif report == "CSV":
                fields = (
                    "path name status type format score confidence traffic dimensions reference_name "
                    "reference_status reference_score reference_inliers reference_agreement display_orientation orientation_basis "
                    "exported_file exported_files reason"
                ).split()
                writer = csv.DictWriter(stream, fields, extrasaction="ignore")
                writer.writeheader()
                for row in report_rows:
                    control.check()
                    writer.writerow({key: "'" + value if isinstance(value, str) and value.lstrip().startswith(
                        ("=", "+", "-", "@")) else value for key, value in row.items() if key in fields})
            else:
                write_campaign_report(stream, destination, report_rows, statistics, control)
        control.check()
        partial.replace(report_file)
    finally:
        partial.unlink(missing_ok=True)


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
