"""Orientation of the localized advertising display."""
import math

import cv2
import numpy as np


ORIENTATIONS = {"Vertical", "Horizontal"}
MEASURED_LABELS = {
    "Portrait": "Vertical",
    "Vertical": "Vertical",
    "Landscape": "Horizontal",
    "Horizontal": "Horizontal",
    "Wide Format": "Horizontal",
    "Ultra Wide": "Horizontal",
}


def orientation_from_ratio(ratio):
    try:
        ratio = float(ratio)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(ratio) or ratio <= 0:
        return None
    if ratio <= .80:
        return "Vertical"
    if ratio >= 1.25:
        return "Horizontal"
    return None


def panel_quad(region, dimensions=None):
    """Check cyclic corners and restore pixel units from normalized coordinates."""
    try:
        corners = np.asarray(region, dtype=np.float32)
        scale = (1, 1) if dimensions is None else dimensions
        if corners.shape != (4, 2) or not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
            return None
        if len(scale) != 2 or any(not math.isfinite(x) or x <= 0 for x in scale):
            return None
        if cv2.contourArea(corners) < .0005:
            return None
        return corners * np.float32(scale)
    except (TypeError, ValueError):
        return None


def order_panel_corners(corners):
    """Order a detected quad by its width edges, even with a perspective slant."""
    points = np.asarray(corners, dtype=np.float32)
    offset = points - points.mean(axis=0)
    angles = np.arctan2(offset[:, 1], offset[:, 0])
    points = points[np.argsort(angles)]
    vectors = np.roll(points, -1, axis=0) - points
    normalized_x = np.abs(vectors[:, 0]) / np.maximum(np.linalg.norm(vectors, axis=1), 1e-6)
    if normalized_x[1]+normalized_x[3] > normalized_x[0]+normalized_x[2]:
        points = np.roll(points, -1, axis=0)
    if points[:2, 1].mean() > points[2:, 1].mean():
        points = np.roll(points, -2, axis=0)
    return points


def edge_geometry(corners):
    spans = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    if min(spans) <= 0:
        return None, 0.
    width, height = spans[::2].mean(), spans[1::2].mean()
    perspective = min(spans[0], spans[2])/max(spans[0], spans[2]) * min(spans[1], spans[3])/max(spans[1], spans[3])
    return float(width/height), float(perspective)


def single_face(region, ratio, perspective, *, artwork_ratio=None, visible_share=None):
    if panel_quad(region) is None:
        return None, "No reliable advertising surface was localized."
    geometry = orientation_from_ratio(ratio)
    artwork = orientation_from_ratio(artwork_ratio)
    if artwork_ratio and (visible_share is None or visible_share >= .70):
        if artwork is None:
            return None, "Verified artwork has a near-square aspect ratio."
        if geometry and geometry != artwork and perspective >= .82:
            return None, "Verified artwork and localized panel edges disagree."
        return artwork, "Verified artwork shape on the localized advertising face."
    if geometry and perspective >= .58:
        return geometry, "Localized advertising surface proportions."
    return None, "Localized surface is near-square or too distorted to establish orientation."


def display_orientation(row):
    """Read a resolved orientation, or recover it from legacy display measurements."""
    override = row.get("orientation_override")
    if isinstance(override, str):
        if override in ORIENTATIONS:
            return override
        if override == "Uncertain":
            return None
    if "display_orientation" in row:
        value = row["display_orientation"]
        return value if isinstance(value, str) and value in ORIENTATIONS else None
    region = row.get("region")
    if panel_quad(region) is None:
        return None
    corners = panel_quad(region, row["dimensions"]) if row.get("dimensions") is not None else None
    if corners is not None:
        measured_ratio, perspective = edge_geometry(order_panel_corners(corners))
    else:
        # Historical aspect ratios can stand alone when historical grouping already
        # established usable geometry. Photo proportions alone never indicate display orientation.
        label = row.get("surface_orientation") or row.get("size")
        measured_ratio, perspective = None, float(label in MEASURED_LABELS)
    ratio = measured_ratio or row.get("ratio")
    artwork = row.get("artwork_aspect_ratio") if row.get("reference_status") in ("Confirmed match", "Verified") else None
    share = (row.get("reference_evidence") or {}).get("visible_share")
    if not ratio and not artwork:
        return MEASURED_LABELS.get(row.get("surface_orientation") or row.get("size"))
    return single_face(region, ratio, perspective, artwork_ratio=artwork, visible_share=share)[0]


def paired_faces(primary, secondary, dimensions):
    """Recognize two similarly sized neighboring faces of a folded horizontal fixture.

    Both candidates must already be plausible advertisements. Similar scale and a
    shared inward fold separate this pattern from distant ads or coincidental grids.
    """
    first, second = panel_quad(primary, dimensions), panel_quad(secondary, dimensions)
    if first is None or second is None:
        return False
    left, right = sorted((first, second), key=lambda quad: quad[:, 0].mean())
    left_ratio, left_perspective = edge_geometry(left)
    right_ratio, right_perspective = edge_geometry(right)
    if (left_ratio is None or right_ratio is None or not (.70 <= left_ratio <= 1.65 and .70 <= right_ratio <= 1.65)
            or min(left_perspective, right_perspective) < .55):
        return False
    left_height, right_height = np.ptp(left[:, 1]), np.ptp(right[:, 1])
    left_width, right_width = np.ptp(left[:, 0]), np.ptp(right[:, 0])
    height, width = max(left_height, right_height), min(left_width, right_width)
    gap = right[:, 0].min() - left[:, 0].max()
    if not -.04*width <= gap <= .42*width:
        return False
    if min(left_height, right_height) < .74*height or width < .68*max(left_width, right_width):
        return False
    if abs(left[:, 1].mean() - right[:, 1].mean()) > .15*height:
        return False
    # The near edges face one another and form the high point of the top edges.
    left_fold = left[0, 1] - left[1, 1]
    right_fold = right[1, 1] - right[0, 1]
    if min(left_fold, right_fold) < .045*height or abs(left[1, 1]-right[0, 1]) > .16*height:
        return False
    outer_span = right[:, 0].max() - left[:, 0].min()
    return bool(outer_span / np.ptp(np.concatenate((left, right))[:, 1]) >= 1.30)
