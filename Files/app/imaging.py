"""Image decoding, compact working images and placement proposals."""
import hashlib
import os
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageOps

from .orientation import order_panel_corners

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIF = {".heic", ".heif", ".hif"}
except ImportError:
    HEIF = set()

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"} | HEIF
OUTPUT_PREFIX = "Best_OOH_Executions_"
cv2.setNumThreads(2)


def discover(root, excluded=(), checkpoint=lambda: None, on_error=None):
    canonical_root = root.resolve()
    exclusions = {p.resolve() for p in excluded if p} - {canonical_root}
    for base, dirs, files in os.walk(root, onerror=on_error):
        checkpoint()
        here = Path(base)
        canonical = canonical_root / here.relative_to(root)
        dirs[:] = sorted(d for d in dirs if not d.casefold().startswith(
            (OUTPUT_PREFIX.casefold(), ".ooh-stage-")) and canonical / d not in exclusions
            and not (here / d).is_symlink() and not getattr(here / d, "is_junction", lambda: False)())
        for name in sorted(files):
            path = here / name
            if path.suffix.lower() in EXTENSIONS and canonical / name not in exclusions and not path.is_symlink():
                yield path


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path, limit=1200, identity=False):
    with Image.open(path) as source:
        if source.width * source.height > 65_000_000:
            raise ValueError("Image exceeds the 65 megapixel decoding limit.")
        ImageOps.exif_transpose(source, in_place=True)
        full = source if source.mode == "RGB" else source.convert("RGB")
        dimensions = full.size
        digest = None
        if identity:
            hasher = hashlib.sha256(str(dimensions).encode())
            for start in range(0, full.height, 128):
                hasher.update(full.crop((0, start, full.width, min(start + 128, full.height))).tobytes())
            digest = hasher.hexdigest()
        full.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        # Exiting the Image.open context leaves a materialized image usable, including RGB inputs.
        return full, dimensions, digest


def perceptual(image):
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low = cv2.dct(gray)[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def panel_edges(image):
    """Find display boundaries in luminance and chroma, including lit screens."""
    lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
    gray, first_color, second_color = cv2.split(cv2.GaussianBlur(lab, (5, 5), 0))
    edges = cv2.Canny(gray, 44, 130)
    for channel in (first_color, second_color):
        if np.ptp(channel) >= 25:
            edges = cv2.bitwise_or(edges, cv2.Canny(channel, 29, 87))
    return edges


def panel_boundary(edge_map, region):
    """Measure traceable boundary on each edge of a normalized panel proposal."""
    height, width = edge_map.shape
    quad = np.asarray(region) * [width, height]
    locations = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        coordinates = np.rint(np.linspace(start, end, 32)).astype(int)[2:-2]
        xs, ys = coordinates.T
        hits = edge_map[np.clip(ys, 0, height-1), np.clip(xs, 0, width-1)] > 0
        locations.append(float(hits.mean()))
    # One obstructed edge is tolerable. A crop made around content inside a
    # display often lacks evidence along several edges.
    return float(np.mean(sorted(locations)[1:]))


def proposals(image, limit=12, edges=None):
    rgb = np.asarray(image)
    blurred = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    if edges is None:
        edges = panel_edges(image)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    width, height = image.size
    outlines = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:180]:
        if not .009 <= cv2.contourArea(contour) / (width * height) <= .72:
            continue
        quad = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
        if len(quad) == 4 and cv2.isContourConvex(quad):
            outlines.append(quad.reshape(4, 2))
        if len(outlines) == 18:
            break
    outlines.extend(parallel_surfaces(blurred))
    surfaces = []
    for quad in outlines:
        x, y, w, h = cv2.boundingRect(quad)
        if min(w, h) < 26 or w*h/(width*height) > .72 or cv2.contourArea(quad)/(w*h) < .55:
            continue
        box = [x / width, y / height, (x+w) / width, (y+h) / height]
        if any(iou(box, item[0]) > .76 for item in surfaces):
            continue
        points = order_panel_corners(quad)
        spans = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        if min(spans) < 12:
            continue
        horizontal, vertical = (spans[0]+spans[2])/2, (spans[1]+spans[3])/2
        perspective = min(spans[0], spans[2])/max(spans[0], spans[2]) * min(
            spans[1], spans[3])/max(spans[1], spans[3])
        surfaces.append((box, points, horizontal, vertical, perspective))

    # Reserve the strongest shape-diverse crops for semantic analysis even
    # when architectural contours dominate the proposal budget.
    distinctive = {}
    for index, (_, _, horizontal, vertical, _) in enumerate(surfaces):
        ratio = horizontal/vertical
        shape = "tall" if ratio <= .80 else "wide" if ratio >= 1.25 else "square"
        distinctive.setdefault(shape, index)
    indices = list(dict.fromkeys((*distinctive.values(), *range(len(surfaces)))))[:limit]
    candidates = []
    for index in indices:
        box, points, horizontal, vertical, perspective = surfaces[index]
        target = np.float32([[0, 0], [horizontal-1, 0], [horizontal-1, vertical-1], [0, vertical-1]])
        transform = cv2.getPerspectiveTransform(points, target)
        crop = Image.fromarray(cv2.warpPerspective(rgb, transform,
                                                  (round(horizontal), round(vertical))))
        normalized = (points / [width, height]).tolist()
        candidates.append((box, normalized, float(horizontal / vertical), float(perspective), crop))
    return candidates


def parallel_surfaces(gray):
    """Propose surfaces with two visible opposing borders, including partly occluded ones."""
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return []
    h, w = gray.shape
    lines = detected.reshape(-1, 2, 2)
    lengths = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1)
    lines = lines[np.argsort(lengths)[-35:]]
    matches = []
    for first, second in combinations(lines, 2):
        delta = first[1] - first[0]
        axis = int(abs(delta[1]) > abs(delta[0]))
        first = first[np.argsort(first[:, axis])]
        second = second[np.argsort(second[:, axis])]
        span1, span2 = first[1] - first[0], second[1] - second[0]
        length = max(span1[axis], span2[axis])
        if min(span1[axis], span2[axis]) < max(.73*length, .095*min(h, w)):
            continue
        if abs(span1[1-axis]/span1[axis] - span2[1-axis]/span2[axis]) > .16:
            continue
        edge_offset = np.abs(first[:, axis] - second[:, axis]).max() / length
        if edge_offset > .17:
            continue
        points = np.float32([first[0], first[1], second[1], second[0]])
        coverage = cv2.contourArea(points) / (w*h)
        if .02 <= coverage <= .57 and cv2.isContourConvex(points):
            matches.append((coverage*(1-edge_offset*2), points))
    return [q for _, q in sorted(matches, key=lambda item: item[0], reverse=True)[:14]]


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    overlap = intersection(a, b)
    return overlap / max(area(a) + area(b) - overlap, 1e-9)
