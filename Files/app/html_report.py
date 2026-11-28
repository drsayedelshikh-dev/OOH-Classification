"""Build a self-contained local HTML campaign report."""
from base64 import b64encode
from collections import defaultdict
from html import escape
from io import BytesIO
from urllib.parse import quote

from PIL import Image, ImageOps


def _display(value):
    return escape("—" if value is None or value == "" else str(value))


def _thumbnail(path):
    if not path:
        return ""
    try:
        with Image.open(path) as image:
            if image.width * image.height > 65_000_000:
                return ""
            image.thumbnail((200, 120))
            data = BytesIO()
            ImageOps.exif_transpose(image).convert("RGB").save(data, "JPEG", quality=75)
        return f'<img alt="" src="data:image/jpeg;base64,{b64encode(data.getvalue()).decode()}">'
    except (OSError, ValueError, Image.DecompressionBombError):
        return ""


def _open_table(stream, headings):
    stream.write("<table><thead><tr>")
    for heading in headings:
        stream.write(f"<th scope='col'>{_display(heading)}</th>")
    stream.write("</tr></thead><tbody>")


def _row(stream, escaped_values):
    stream.write("<tr>")
    for value in escaped_values:
        stream.write(f"<td>{value}</td>")
    stream.write("</tr>")


def _reference_items(statistics):
    for data in statistics.get("references") or statistics.get("reference_names") or ():
        if not isinstance(data, dict):
            continue
        yield (data.get("reference_id", data.get("id")), data.get("reference_name", data.get("name")),
               data.get("reference_path", data.get("path")))


def _coverage(stream, rows, statistics, control):
    refs = {identity: (name, path) for identity, name, path in _reference_items(statistics) if identity}
    slots = defaultdict(list)
    formats = set()
    for row in rows:
        fmt = row.get("format")
        for match in (row, *(row.get("additional_matches") or ())):
            identity = match.get("reference_id")
            if not identity:
                continue
            refs.setdefault(identity, (match.get("reference_name"), match.get("reference_path")))
            if fmt and row.get("status") != "Duplicate":
                formats.add(fmt)
                slots[identity, fmt].append((match.get("reference_status"), bool(row.get("exported_files"))))
    if not refs:
        return
    formats = sorted(formats)
    stream.write("<h2>Campaign coverage</h2><p>Cells show qualifying, rejected confirmed, and uncertain photos "
                 "in the supplied files. A blank combination provides no photographic evidence for that format.</p>")
    _open_table(stream, ["Reference artwork", *formats])
    for identity, (name, path) in sorted(refs.items(), key=lambda item: str(item[1][0])):
        control.check()
        cells = [_thumbnail(path) + "<div>" + _display(name) + "</div>"]
        for fmt in formats:
            entries = slots[identity, fmt]
            if not entries:
                cells.append("—")
                continue
            qualifying = sum(status == "Confirmed match" and exported for status, exported in entries)
            rejected = sum(status == "Confirmed match" and not exported for status, exported in entries)
            uncertain = sum(status in ("Probable match", "Uncertain match") for status, _ in entries)
            cells.append(f"{qualifying} qualifying<br>{rejected} rejected<br>{uncertain} uncertain")
        _row(stream, cells)
    stream.write("</tbody></table>")


def write_campaign_report(stream, destination, rows, statistics, control):
    """Stream diagnostic rows and embed previews with no external browser requests."""
    stream.write("""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>OOH Intelligence campaign report</title><style>
body{font:15px system-ui,sans-serif;background:#f3f6fa;color:#142135;max-width:1440px;margin:2rem auto;padding:0 1.5rem}
h1,h2{color:#0e314a}table{border-collapse:collapse;width:100%;margin-bottom:2rem;background:white}
th,td{text-align:left;padding:.65rem;border-bottom:1px solid #d9e3ed;vertical-align:top;overflow-wrap:anywhere}
th{background:#15334b;color:white}img{display:block;max-width:160px;max-height:120px;border-radius:5px;margin:.3rem 0}
a{color:#0c657b}
</style></head><body><h1>OOH Intelligence campaign report</h1>""")
    stream.write(f"<p>Output folder <code>{_display(destination)}</code></p>")
    exported = sum(bool(row.get("exported_files")) for row in rows)
    stream.write(f"<p>{len(rows):,} analyzed images · {exported:,} exported photographs</p>")
    profile = statistics.get("profile") or {}
    if statistics:
        stream.write("<h2>Processing statistics</h2>")
        _open_table(stream, ("Measurement", "Value"))
        for key, value in statistics.items():
            if isinstance(value, (str, int, float)) and key != "profile":
                _row(stream, [_display(key.replace("_", " ").capitalize()), _display(value)])
        for stage, duration in sorted(profile.items()):
            _row(stream, [_display(stage), f"{duration:.3f} s"])
        stream.write("</tbody></table>")
    _coverage(stream, rows, statistics, control)
    stream.write("<h2>Execution and matching decisions</h2>")
    _open_table(stream, ("Photograph", "Reference artwork", "Match status", "Match score", "Quality",
                         "OOH format", "Display orientation", "Visible traffic", "Decision", "Output"))
    for row in rows:
        control.check()
        files = row.get("exported_files") or ()
        photo_cell = _display(row.get("name") or row["path"])
        if files:
            photo_cell += _thumbnail(row.get("thumbnail"))
        outputs = "<br>".join(
            f'<a href="{escape(quote(path, safe="/"), quote=True)}">{_display(path)}</a>' for path in files
        )
        _row(stream, [
            photo_cell, _display(row.get("reference_name")), _display(row.get("reference_status")),
            _display(row.get("reference_score")), _display(row.get("score")), _display(row.get("format")),
            _display(row.get("display_orientation") or "Uncertain"),
            _display(row.get("traffic")), _display(row.get("status")) + "<br>" + _display(row.get("reason")),
            outputs,
        ])
    stream.write("</tbody></table></body></html>")
