"""Measurements and policy for execution eligibility."""
from collections import Counter
import math
import re

import cv2
import numpy as np

from .references import locate
from .imaging import area, intersection, proposals
from .models import LIGHT_PROMPTS, REGION_PROMPTS, SCENE_PROMPTS, TYPE_GROUPS, VEHICLES, evidence

ROADSIDE = {"Unipole", "Double Unipole", "Megacom", "Bridge Banner", "Digital Billboard",
            "Large Format Billboard", "Lamppost Banner"}
INDOOR = {"Mall Advertising", "Airport Advertising"}
TYPES = ("Execution", "Artwork", "Mockup", "Other image")
LIGHT = ("Daytime", "Nighttime", "Interior")


def bounded(value):
    return float(np.clip(value, 0, 100))


def weighted(components, settings):
    weights = {k: settings.weights[k] * (settings.traffic/100 if k == "Context" else 1)
               for k, v in components.items() if v is not None}
    total = sum(weights.values())
    return round(sum(components[k] * w for k, w in weights.items()) / total, 2) if total else None


def crisp(gray):
    return bounded(25 * math.log10(1 + cv2.Laplacian(gray, cv2.CV_32F).var()))


def quality(image, dimensions):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    # Reduce resolution bias and avoid rewarding high-frequency noise alone.
    soft = cv2.GaussianBlur(gray, (3, 3), .55)
    blur_score = crisp(soft)
    flat = cv2.Laplacian(cv2.GaussianBlur(gray, (5, 5), 0), cv2.CV_32F)
    residual = np.abs(gray.astype(np.float32) - soft)
    noise = float(np.median(residual[np.abs(flat) < 2])) if np.any(np.abs(flat) < 2) else 0
    resolution = bounded(100 * math.sqrt(math.prod(dimensions) / 1_500_000))
    return round(bounded(.85 * blur_score + .15 * resolution - min(20, noise*3)), 1)


def exposure(image):
    rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = np.mean(gray <= 8)
    bright = np.mean(gray >= 250)
    contrast = np.subtract(*np.percentile(gray, [95, 5]))
    return bounded(100 - dark * 55 - bright * 70 - max(0, 55 - contrast)*.55)


def proportion(ratio):
    if ratio < .82:
        return "Portrait"
    if ratio <= 1.2:
        return "Square"
    if ratio < 2.25:
        return "Landscape"
    if ratio < 3.6:
        return "Wide Format"
    return "Ultra Wide"


def stated_size(hint):
    match = re.search(r"(?<![\d.])(\d{1,3}(?:\.\d{1,2})?)\s*(?:m\s*)?[x×]\s*(\d{1,3}(?:\.\d{1,2})?)\s*m(?![^\W_])",
                      hint, re.IGNORECASE)
    if match and all(0 < float(value) <= 200 for value in match.groups()):
        return " × ".join(match.groups()) + " m"
    return None


def format_decision(path_hint, vector, models, settings):
    names = list(settings.formats)
    descriptions = ["a photograph of " + values[-1] for values in settings.formats.values()]
    similarity = vector @ models.texts(descriptions).T
    norm = lambda s: " " + re.sub(r"[\W_]+", " ", s.casefold()).strip() + " "
    path_hint = norm(path_hint)
    matches = [(len(norm(a)), i) for i, values in enumerate(settings.formats.values())
               for a in values if len(norm(a).strip()) > 3 and norm(a) in path_hint]
    if matches:
        _, index = max(matches)
        similarity[index] += .016
    index, strength, reliable = evidence(similarity, .18, .009)
    return (names[index] if reliable and strength >= settings.confidence else "Unclassified", strength)


def context(objects, box, scene, fmt):
    if objects is None:
        return None, None, None, None
    counts = Counter(obj["name"] for obj in objects)
    overlap = [intersection(box, obj["box"]) / area(box) for obj in objects] if box else []
    # Intersection is a potential obstruction. Location and depth are uncertain.
    obstruction = bounded(100 - 170 * max(overlap, default=0)) if any(overlap) else None
    roadside = fmt not in INDOOR and (scene == 0 or (fmt in ROADSIDE and scene not in (1, 2)))
    if roadside:
        visible = sum(obj["name"] in VEHICLES and overlap[i] < .10
                      for i, obj in enumerate(objects)) if box else 0
        return bounded(70 + 8 * math.log2(1 + visible)), counts, visible, obstruction
    if scene in (1, 2):
        people = sum(obj["name"] == "person" and overlap[i] < .10
                     for i, obj in enumerate(objects)) if box else 0
        return bounded(75 + 6 * math.log2(1 + people)), counts, None, obstruction
    return None, counts, None, obstruction


def evaluate(image, dimensions, hint, models, settings, references, reference_exact):
    result = {"dimensions": dimensions, "type": "Uncertain", "format": "Unclassified",
              "confidence": None, "score": None, "components": {},
              "traffic": None, "light": "Uncertain", "region": None, "objects": None,
              "display": "Unknown", "structure": "Unknown", "physical_size": None,
              "reason": "The local visual model is unavailable. Execution eligibility is undetermined."}
    if reference_exact:
        result.update(type="Artwork", reason="The decoded image matches supplied reference artwork.")
        return result
    if not models.vision:
        result["components"]["Sharpness"] = quality(image, dimensions)
        return result
    if references is not None:
        match = locate(image, references) if references else None
        if match is None:
            result.update(reference_status="Unverified", reason="No supplied artwork could be verified in this image.")
            return result
        candidate, reference, inliers, agreement = match
        result.update(reference_status="Verified", reference_name=reference.name, reference_id=reference.identity,
                      reference_inliers=inliers, reference_agreement=round(agreement, 3))
        full, crop_vector = models.images([image, candidate[-1]])
    else:
        full = models.images([image])[0]
    sharpness = quality(image, dimensions)
    result["components"]["Sharpness"] = sharpness
    result["embedding"] = full.tolist()
    # The best-matching context prompt represents a diverse OOH execution class.
    # Negative groups also include multiple phrasings to reduce prompt sensitivity.
    type_scores = np.array([float((full @ models.texts(group).T).max()) for group in TYPE_GROUPS])
    index, confidence, reliable = evidence(type_scores, .20, .012)
    result["type_strength"] = confidence
    # A minimum margin is always required, even at the most permissive setting.
    min_strength = max(16, round(settings.confidence * .40))
    if not reliable or confidence < min_strength:
        result["reason"] = "The visual model could not reliably distinguish execution, artwork, mockup or another scene."
        return result
    result["type"] = TYPES[index]
    if index:
        result["reason"] = f"The visual model favors {TYPES[index].lower()} over documentary execution."
        return result

    fmt, strength = format_decision(hint, full, models, settings)
    light, _, light_ok = evidence(full @ models.texts(LIGHT_PROMPTS).T, .18, .018)
    result.update(format=fmt, confidence=strength, light=LIGHT[light] if light_ok else "Uncertain")
    display_idx, _, display_ok = evidence(full @ models.texts([
        "a digital LED billboard or electronic advertising screen",
        "a printed advertising billboard or paper poster installation",
    ]).T, .20, .022)
    if references is None:
        candidates = proposals(image)
        if not candidates:
            result["reason"] = "Likely execution photo. No advertising surface could be localized."
            return result
        vectors = models.images([c[-1] for c in candidates])
        region_scores = vectors @ models.texts(REGION_PROMPTS).T
        margins = region_scores[:, 0] - region_scores[:, 1]
        candidate_index = int(margins.argmax())
        if margins[candidate_index] < .018 or region_scores[candidate_index, 0] < .20:
            result["reason"] = "Likely execution photo. The estimated placement lacked sufficient visual evidence."
            return result
        candidate, crop_vector = candidates[candidate_index], vectors[candidate_index]
    box, quad, ratio, perspective, crop = candidate
    scene, _, scene_ok = evidence(full @ models.texts(SCENE_PROMPTS).T, .18, .012)
    objects = models.objects(image)
    # A detector can find a person or vehicle printed inside the creative.
    # Require a footprint outside the inferred panel for contextual evidence.
    if objects is not None:
        objects = [obj for obj in objects if intersection(box, obj["box"]) / area(obj["box"]) < .85]
    activity, counts, vehicles, obstruction = context(objects, box, scene if scene_ok else None, fmt)
    clipping = min(box[0], box[1], 1-box[2], 1-box[3]) < .015
    # Composition measures placement balance and opposing-edge consistency.
    center_offset = math.hypot((box[0]+box[2])/2-.5, ((box[1]+box[3])/2-.40)*.72)
    composition = bounded(100 - 32 * (1-perspective) - 85 * max(0, center_offset-.10))
    # Prominence measures footprint, separately from visible edge detail and cut-off.
    prominence = bounded(55 + 47 * math.sqrt(area(box)/.32))
    visibility = bounded(40 + .62 * crisp(cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY))
                         - (30 if clipping else 0))
    presentation_index, presentation_strength, presentation_ok = evidence(
        crop_vector @ models.texts([
            "an advertising panel with clean smoothly installed material and an intact display",
            "an advertising panel with visibly torn wrinkled material or a broken display",
        ]).T, .23, .032)
    presentation = (min(95, 66+presentation_strength*.27) if presentation_index == 0
                    else max(25, 62-presentation_strength*.28)) if presentation_ok else None
    components = {"Sharpness": sharpness, "Visibility": visibility, "Composition": composition,
                  "Context": activity, "Lighting": exposure(crop), "Prominence": prominence,
                  "Obstruction": obstruction, "Presentation": presentation}
    components = {k: round(v, 1) if v is not None else None for k, v in components.items()}
    score = weighted(components, settings)
    physical = stated_size(hint)
    result.update(region=quad, ratio=round(ratio, 2), physical_size=physical,
                  size=physical or (proportion(ratio) if perspective >= .62 else None),
                  display=("Digital", "Static")[display_idx] if display_ok else "Unknown",
                  structure=fmt if fmt in ROADSIDE or fmt in {
                      "Building Wrap", "Street Furniture", "Rooftop Billboard", "Wall Billboard", "Hoarding",
                      "Mupi", "Digital Street Furniture"} else "Unknown",
                  score=score, components=components, traffic=vehicles,
                  light=LIGHT[light] if light_ok else "Uncertain", objects=objects,
                  object_counts=counts, placement_may_be_cropped=clipping,
                  reason="No weighted criteria apply." if score is None else explanation(
                      score, settings.threshold, components, vehicles, clipping))
    return result


def explanation(score, threshold, values, vehicles, clipping):
    decision = "Selected" if score >= threshold else "Below threshold"
    strongest = sorted(((v, k) for k, v in values.items() if v is not None), reverse=True)[:2]
    weakest = min((v, k) for k, v in values.items() if v is not None)
    summary = " and ".join(f"{k.lower()} {v:g}/100" for v, k in strongest)
    text = f"{decision} at {score:g}/100. Strongest measured criteria were {summary}."
    if weakest[0] < 75:
        text += f" Lowest was {weakest[1].lower()} at {weakest[0]:g}/100."
    if vehicles is not None:
        text += f" Detected {vehicles} clearly separate road vehicle(s)."
    if clipping:
        text += " The estimated surface may touch the photo edge."
    return text
