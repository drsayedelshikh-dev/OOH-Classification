"""Offline campaign matching with indexed local descriptors and independent alignment checks."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .imaging import area

ARTWORK_CACHE_VERSION = "artwork-v2:"
CONFIRMED = "Confirmed match"
PROBABLE = "Probable match"
UNCERTAIN = "Uncertain match"
NO_MATCH = "No match"
UNABLE = "Unable to analyze"


def features(image, limit=1000, budget=750, *, normalize=False):
    preview = image.copy()
    preview.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    gray = np.asarray(preview.convert("L"))
    detector_input = (cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
                      if normalize else gray)
    points, descriptors = cv2.SIFT_create(nfeatures=budget).detectAndCompute(detector_input, None)
    return gray, np.float32([p.pt for p in points]).reshape(-1, 2), descriptors


def artwork(image):
    gray, points, descriptors = features(image)
    if descriptors is None or len(points) < 12:
        return None
    preview = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
    layout = np.asarray(image.convert("RGB").resize((24, 18), Image.Resampling.BOX))
    dct = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].ravel()[1:]
    phash = np.packbits(dct > np.median(dct)).tobytes().hex()
    return dict(shape=list(gray.shape), points=points.tolist(), descriptors=descriptors.tolist(),
                preview=preview.tolist(), color_layout=layout.tolist(), phash=phash,
                aspect_ratio=image.width / image.height)


def detail(image):
    values = image.astype(np.float32)
    return values - cv2.GaussianBlur(values, (0, 0), 2.0)


def align(gray, quad, preview, reference_detail):
    height, width = preview.shape
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    transform = cv2.getPerspectiveTransform(quad, target)
    aligned = cv2.warpPerspective(gray, transform, (width, height))
    spans = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    sampled_size = (max(12, min(width, round((spans[0]+spans[2])/2))),
                    max(12, min(height, round((spans[1]+spans[3])/2))))
    if sampled_size != (width, height):
        # Compare detail at the spatial bandwidth actually captured by the camera.
        sampled = cv2.resize(preview, sampled_size, interpolation=cv2.INTER_AREA)
        reference_detail = detail(cv2.resize(sampled, (width, height), interpolation=cv2.INTER_LINEAR))
    mask = cv2.warpPerspective(np.ones(gray.shape, np.uint8), transform, (width, height))
    photo_detail = detail(aligned)

    def grid(rows, columns):
        result = np.full((rows, columns), np.nan, dtype=np.float32)
        for row in range(rows):
            for column in range(columns):
                y = slice(row*height//rows, (row+1)*height//rows)
                x = slice(column*width//columns, (column+1)*width//columns)
                valid = mask[y, x].astype(bool)
                if valid.mean() < .86:
                    continue
                a, b = reference_detail[y, x][valid], photo_detail[y, x][valid]
                if np.std(a) >= 2.5:
                    result[row, column] = a @ b / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-6)
        return result

    coarse = grid(3, 4)
    fine = grid(6, 8)
    # Guard against replaced creative text or graphics in an otherwise matching template.
    # A narrow band traversing the panel can be an obstruction. A block of disagreement
    # bounded by matching detail within the panel leaves the exact creative uncertain.
    conflicts = np.uint8(fine < .24)
    _, _, regions, _ = cv2.connectedComponentsWithStats(conflicts, connectivity=4)
    interior_conflict = any(
        left > 0 and top > 0 and left + span_x < 8 and top + span_y < 6 and
        span_x >= 2 and span_y >= 2 and cells >= 3
        for left, top, span_x, span_y, cells in regions[1:]
    )
    return coarse[np.isfinite(coarse)], interior_conflict



@dataclass
class GeometricMatch:
    reference: "Reference"
    quad: np.ndarray
    score: int
    inliers: int
    agreement: float
    evidence: dict
    sufficient: bool


@dataclass
class ArtworkMatch:
    reference: "Reference"
    candidate: tuple
    inliers: int
    agreement: float
    score: int
    evidence: dict


@dataclass
class MatchResult:
    status: str
    score: int | None
    reason: str
    primary: ArtworkMatch | None = None
    additional: tuple = ()
    possible: "Reference | None" = None


class Reference:
    def __init__(self, name, identity, data, path=None):
        self.name, self.identity = name, identity
        self.path = str(path) if path is not None else None
        self.h, self.w = data["shape"]
        self.aspect_ratio = data.get("aspect_ratio", self.w/self.h)
        self.points = np.asarray(data["points"], np.float32)
        self.descriptors = np.asarray(data["descriptors"], np.float32)
        self.preview = np.asarray(data["preview"], np.uint8)
        self.preview_detail = detail(self.preview)
        self.color_layout = (np.asarray(data["color_layout"], np.uint8)
                             if "color_layout" in data else None)
        self.matcher = None

    def verify(self, gray, points, descriptors):
        if self.matcher is None:
            self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=24))
            self.matcher.add([self.descriptors])
            self.matcher.train()
        pairs = self.matcher.knnMatch(descriptors, k=2)
        unique = {}
        for pair in pairs:
            if len(pair) != 2 or pair[0].distance >= .74 * pair[1].distance:
                continue
            first = pair[0]
            previous = unique.get(first.trainIdx)
            if previous is None or previous.distance > first.distance:
                unique[first.trainIdx] = first
        if len(unique) < 9:
            return None
        source = np.float32([self.points[m.trainIdx] for m in unique.values()])
        destination = np.float32([points[m.queryIdx] for m in unique.values()])
        transform, mask = cv2.findHomography(source, destination, cv2.RANSAC, 3.0, maxIters=1500)
        if transform is None or mask is None:
            return None
        inliers = mask.ravel().astype(bool)
        count = int(inliers.sum())
        inlier_ratio = count/len(unique)
        if count < 9 or inlier_ratio < .34:
            return None
        covered = source[inliers]
        coverage = cv2.contourArea(cv2.convexHull(covered))/(self.w*self.h)
        if coverage < .08 or np.ptp(covered[:, 0]) < .32*self.w or np.ptp(covered[:, 1]) < .32*self.h:
            return None
        corners = np.float32([[0, 0], [self.w-1, 0], [self.w-1, self.h-1], [0, self.h-1]])
        quad = cv2.perspectiveTransform(corners[None], transform)[0]
        height, width = gray.shape
        normalized = np.float32(quad/[width, height])
        if (not np.isfinite(normalized).all() or (normalized < -.36).any() or
            (normalized > 1.36).any() or not cv2.isContourConvex(normalized)):
            return None
        projected = cv2.contourArea(normalized, oriented=True)
        if not .003 <= projected <= .86 or area(np.r_[normalized.min(0), normalized.max(0)]) > .89:
            return None
        frame = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        visible, _ = cv2.intersectConvexConvex(frame, normalized)
        if visible/projected < .63:
            return None
        reprojection = cv2.perspectiveTransform(covered[None], transform)[0]
        error = float(np.median(np.linalg.norm(reprojection-destination[inliers], axis=1)))
        scores, interior_conflict = align(gray, quad, self.preview, self.preview_detail)
        agreement = float(np.mean(scores >= .39)) if len(scores) else 0.
        texture = float(np.mean(scores)) if len(scores) else 0.
        conflicting = int(np.sum(scores < .12))
        geometry = (.30*min(1., count/20) + .25*min(1., inlier_ratio/.60) +
                    .25*min(1., coverage/.23) + .20*max(0., 1-error/5))
        visual = .54*agreement + .46*float(np.clip(texture/.70, 0, 1))
        score = round(100*(.51*geometry + .49*visual))
        sufficient = (count >= 12 and inlier_ratio >= .43 and coverage >= .12 and
                      np.ptp(covered[:, 0]) >= .40*self.w and np.ptp(covered[:, 1]) >= .40*self.h and
                      error <= 1.90 and len(scores) >= 4 and agreement >= .72 and
                      texture >= .47 and conflicting <= max(1, len(scores)//7) and not interior_conflict)
        evidence = {"inlier_ratio": round(inlier_ratio, 3), "coverage": round(coverage, 3),
                    "reprojection_error_px": round(error, 2), "visible_share": round(visible/projected, 3),
                    "layout_correlation": round(texture, 3), "conflicting_cells": conflicting,
                    "interior_conflict": interior_conflict,
                    "reference_points": (destination[inliers][:160]/[width, height]).tolist()}
        return GeometricMatch(self, normalized, score, count, agreement, evidence, sufficient)


class CampaignMatcher:
    """Retrieve candidate references once per image and verify local artwork geometry."""

    def __init__(self, references, mode="Balanced", threshold=85):
        self.references = tuple(references)
        self.mode = mode
        # A strict proof floor applies at every setting.
        self.threshold = max(85, threshold)
        self.index = None
        if len(self.references) >= 6:
            self.index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=28))
            self.index.add([reference.descriptors for reference in self.references])
            self.index.train()

    def __bool__(self):
        return bool(self.references)

    def _shortlist(self, descriptors):
        if self.index is None:
            return self.references, ()
        votes = np.zeros(len(self.references), dtype=np.int32)
        # Pool nearest neighbors across artwork, while counting at most one vote
        # per query feature and reference. Absolute distance keeps weak evidence
        # from crowding out geometrically plausible placements.
        for neighbors in self.index.knnMatch(descriptors, k=6):
            seen = set()
            for match in neighbors:
                if match.distance <= 320 and match.imgIdx not in seen:
                    votes[match.imgIdx] += 1
                    seen.add(match.imgIdx)
        order = np.argsort(-votes, kind="stable")
        limit = 5 if self.mode == "Fast" else 8
        main = order[:limit]
        fallback = order[limit:]
        first = tuple(self.references[i] for i in main if votes[i] >= 5)
        if self.mode == "Deep Analysis":
            return first, tuple(reference for reference in self.references if reference not in first)
        if self.mode == "Fast":
            return first, ()
        return first, tuple(self.references[i] for i in fallback if votes[i] >= 7)

    def _pass(self, gray, points, descriptors, checkpoint):
        if descriptors is None or len(points) < 9:
            return []
        first, fallback = self._shortlist(descriptors)
        matches = []
        for reference in first:
            checkpoint()
            match = reference.verify(gray, points, descriptors)
            if match is not None:
                matches.append(match)
        if self.mode == "Deep Analysis" or not any(m.sufficient and m.score >= self.threshold for m in matches):
            for reference in fallback:
                checkpoint()
                match = reference.verify(gray, points, descriptors)
                if match is not None:
                    matches.append(match)
        return matches

    def evaluate(self, image, checkpoint=lambda: None):
        if not self.references:
            return MatchResult(UNABLE, None, "No matchable reference artwork is available.")
        checkpoint()
        limit, budget = {"Fast": (720, 525), "Balanced": (850, 750),
                         "Deep Analysis": (1000, 850)}[self.mode]
        gray, points, descriptors = features(image, limit, budget)
        matches = self._pass(gray, points, descriptors, checkpoint)
        confirmed = any(m.sufficient and m.score >= self.threshold for m in matches)
        # Higher resolution and contrast recovery help smaller, dark and slightly
        # cropped placements. Balanced retries only when the first pass finds evidence.
        retry = self.mode == "Deep Analysis" or (
            self.mode == "Balanced" and any(not m.evidence["interior_conflict"] for m in matches)
        )
        if retry and not confirmed and max(image.size) > 600:
            checkpoint()
            gray, points, extra = features(image, 1600, 1280, normalize=True)
            matches.extend(self._pass(gray, points, extra, checkpoint))
        if (descriptors is None or len(points) < 20) and not matches:
            return MatchResult(UNCERTAIN, None, "Too few distinctive features were visible to verify a campaign.")
        if not matches:
            return MatchResult(NO_MATCH, None, "No supplied artwork had sufficient geometric correspondence.")
        best_by_artwork = {}
        rank = lambda item: (item.sufficient and item.score >= self.threshold, item.score,
                             item.agreement, item.inliers)
        for item in matches:
            previous = best_by_artwork.get(item.reference.identity)
            if previous is None or rank(item) > rank(previous):
                best_by_artwork[item.reference.identity] = item
        ranked = sorted(best_by_artwork.values(), key=rank, reverse=True)
        best = ranked[0]
        if not best.sufficient or best.score < self.threshold:
            status = PROBABLE if best.score >= 70 else UNCERTAIN
            return MatchResult(status, best.score,
                               "Artwork features aligned, but layout or geometry did not meet strict verification.",
                               possible=best.reference)
        disjoint = []
        for alternative in ranked[1:]:
            if not alternative.sufficient or alternative.score < self.threshold:
                continue
            overlap = any(_overlapping(a.quad, alternative.quad) for a in (best, *disjoint))
            if overlap and best.score-alternative.score <= 4 and alternative.inliers >= .67*best.inliers:
                return MatchResult(UNCERTAIN, best.score,
                                   "Similar references matched the same surface without a clear distinction.")
            if not overlap:
                disjoint.append(alternative)
        primary = _placement(image, best)
        if primary is None:
            return MatchResult(UNCERTAIN, best.score, "Matched artwork surface could not be cropped reliably.", possible=best.reference)
        additional = tuple(match for item in disjoint if (match := _placement(image, item)) is not None)
        return MatchResult(CONFIRMED, best.score,
                           f"{best.inliers} geometric inliers and {best.agreement:.0%} aligned detail cells.",
                           primary, additional)


def _overlapping(first, second):
    overlap, _ = cv2.intersectConvexConvex(first, second)
    smaller = min(cv2.contourArea(first), cv2.contourArea(second))
    return overlap > .25*smaller


def _placement(image, match):
    quad = match.quad
    box = np.clip(np.r_[quad.min(0), quad.max(0)], 0, 1).tolist()
    points = np.float32(quad * image.size)
    spans = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    if min(spans) < 12:
        return None
    width, height = (spans[0]+spans[2])/2, (spans[1]+spans[3])/2
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    transform = cv2.getPerspectiveTransform(points, target)
    crop = Image.fromarray(cv2.warpPerspective(np.asarray(image), transform, (round(width), round(height))))
    perspective = min(spans[0], spans[2])/max(spans[0], spans[2]) * min(spans[1], spans[3])/max(spans[1], spans[3])
    candidate = (box, quad.tolist(), float(width/height), float(perspective), crop)
    evidence = dict(match.evidence)
    if match.reference.color_layout is not None:
        palette = match.reference.color_layout
        aligned = np.asarray(crop.resize((palette.shape[1], palette.shape[0]), Image.Resampling.BOX))
        a = cv2.cvtColor(palette, cv2.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)
        b = cv2.cvtColor(aligned, cv2.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)
        a = a - np.median(a, axis=(0, 1))
        b = b - np.median(b, axis=(0, 1))
        norm = np.linalg.norm(a)*np.linalg.norm(b)
        if np.std(a) >= 2 and np.std(b) >= 2:
            evidence["color_layout_correlation"] = round(float(np.sum(a*b)/norm), 3)
    return ArtworkMatch(match.reference, candidate, match.inliers, match.agreement, match.score, evidence)


def locate(image, references):
    """Historical single confirmed placement interface."""
    result = CampaignMatcher(references).evaluate(image)
    if result.primary is not None:
        match = result.primary
        return match.candidate, match.reference, match.inliers, match.agreement


def select_best(rows):
    """Keep the strongest qualifying photo per supplied artwork."""
    winners = {}
    for row in rows:
        if row["status"] != "Selected":
            continue
        identity = row.get("reference_id")
        if not identity:
            row.update(status="Rejected", reason="No supplied reference artwork could be verified.")
            continue
        previous = winners.get(identity)
        rank = lambda r: (r["score"], r["reference_agreement"], r["reference_inliers"])
        if previous is None or rank(row) > rank(previous):
            winners[identity] = row
    for row in rows:
        if row["status"] == "Selected" and winners.get(row["reference_id"]) is not row:
            winner = winners[row["reference_id"]]
            row.update(status="Rejected", reason=f"A higher-ranked photo was selected for {row['reference_name']}: {winner['name']}.")
