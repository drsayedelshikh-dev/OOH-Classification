"""Match specific artwork using local visual features and projective alignment."""
import cv2
import numpy as np
from PIL import Image

from .imaging import area


def features(image):
    preview = image.copy()
    preview.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    gray = np.asarray(preview.convert("L"))
    points, descriptors = cv2.SIFT_create(nfeatures=750).detectAndCompute(gray, None)
    return gray, np.float32([p.pt for p in points]), descriptors


def artwork(image):
    gray, points, descriptors = features(image)
    if descriptors is None or len(points) < 12:
        return None
    return dict(shape=list(gray.shape), points=points.tolist(), descriptors=descriptors.tolist(),
                preview=cv2.resize(gray, (120, 90), interpolation=cv2.INTER_AREA).tolist())


class Reference:
    def __init__(self, name, identity, data):
        self.name, self.identity = name, identity
        self.h, self.w = data["shape"]
        self.points = np.asarray(data["points"], np.float32)
        self.preview = np.asarray(data["preview"], np.uint8)
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=24))
        self.matcher.add([np.asarray(data["descriptors"], np.float32)])
        self.matcher.train()

    def match(self, gray, points, descriptors):
        pairs = self.matcher.knnMatch(descriptors, k=2)
        unique = {}
        for pair in pairs:
            if len(pair) != 2 or pair[0].distance >= .74 * pair[1].distance:
                continue
            first = pair[0]
            previous = unique.get(first.trainIdx)
            if previous is None or previous.distance > first.distance:
                unique[first.trainIdx] = first
        if len(unique) < 12:
            return None
        source = np.float32([self.points[m.trainIdx] for m in unique.values()])
        destination = np.float32([points[m.queryIdx] for m in unique.values()])
        transform, mask = cv2.findHomography(source, destination, cv2.RANSAC, 3.0)
        if transform is None or mask is None:
            return None
        inliers = mask.ravel().astype(bool)
        count = int(inliers.sum())
        if count < 12 or count / len(unique) < .43:
            return None
        covered = source[inliers]
        if (cv2.contourArea(cv2.convexHull(covered)) / (self.w * self.h) < .12 or
            np.ptp(covered[:, 0]) < .43*self.w or np.ptp(covered[:, 1]) < .43*self.h):
            return None
        corners = np.float32([[0, 0], [self.w-1, 0], [self.w-1, self.h-1], [0, self.h-1]])
        quad = cv2.perspectiveTransform(corners[None], transform)[0]
        height, width = gray.shape
        if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
            return None
        if (quad.min(axis=0) < [-.025*width, -.025*height]).any() or (
            quad.max(axis=0) > [width*1.025, height*1.025]).any():
            return None
        if cv2.contourArea(quad, oriented=True) < .006*width*height:
            return None
        target = np.float32([[0, 0], [119, 0], [119, 89], [0, 89]])
        aligned = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(quad, target), (120, 90))
        # Compare distributed image detail after alignment. Logo-only matches lack coverage.
        def detail(image):
            values = image.astype(np.float32)
            return values - cv2.GaussianBlur(values, (0, 0), 2.0)
        a, b = detail(self.preview), detail(aligned)
        scores = []
        for y in range(0, 90, 30):
            for x in range(0, 120, 30):
                aa, bb = a[y:y+30, x:x+30].ravel(), b[y:y+30, x:x+30].ravel()
                if np.std(aa) >= 2:
                    scores.append(float(aa @ bb / max(np.linalg.norm(aa)*np.linalg.norm(bb), 1e-6)))
        agreement = sum(score >= .40 for score in scores)/max(len(scores), 1)
        if len(scores) < 4 or agreement < .68:
            return None
        return count, agreement, quad / [width, height]


def locate(image, references):
    gray, points, descriptors = features(image)
    if descriptors is None or len(points) < 12:
        return None
    matches = []
    for reference in references:
        match = reference.match(gray, points, descriptors)
        if match is not None:
            matches.append((*match, reference))
    if not matches:
        return None
    matches.sort(key=lambda m: (m[1], m[0]), reverse=True)
    count, agreement, quad, reference = matches[0]
    if len(matches) > 1 and agreement - matches[1][1] < .12 and count < 1.35*matches[1][0]:
        return None
    x, y = quad.min(axis=0)
    xx, yy = quad.max(axis=0)
    box = [float(v) for v in np.clip([x, y, xx, yy], 0, 1)]
    if area(box) > .82:
        return None
    points = np.float32(quad * image.size)
    spans = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    if min(spans) < 12:
        return None
    width, height = (spans[0]+spans[2])/2, (spans[1]+spans[3])/2
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    crop = Image.fromarray(cv2.warpPerspective(np.asarray(image), cv2.getPerspectiveTransform(points, target),
                                              (round(width), round(height))))
    perspective = min(spans[0], spans[2])/max(spans[0], spans[2]) * min(spans[1], spans[3])/max(spans[1], spans[3])
    return (box, quad.tolist(), float(width/height), float(perspective), crop), reference, count, agreement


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
