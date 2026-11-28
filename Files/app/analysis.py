"""Measurements and policy for execution eligibility."""
from collections import Counter
from contextlib import contextmanager
from time import perf_counter
import math
import re

import cv2
import numpy as np

from .references import locate
from .orientation import orientation_from_ratio, paired_faces, single_face
from .imaging import area, intersection, panel_boundary, panel_edges, proposals
from .models import LIGHT_PROMPTS, REGION_PROMPTS, SCENE_PROMPTS, TYPE_GROUPS, TYPE_PROMPTS, VEHICLES, evidence

ROADSIDE = {"Unipole", "Double Unipole", "Megacom", "Bridge Banner", "Digital Billboard",
            "Large Format Billboard", "Lamppost Banner"}
INDOOR = {"Mall Advertising", "Airport Advertising"}
PEDESTRIAN = {"Mupi", "Street Furniture", "Digital Street Furniture", *INDOOR}
STRUCTURES = {
    "Digital Billboard": "Roadside billboard",
    "Digital LED Screen": "Public display",
    "Digital Street Furniture": "Street Furniture",
    "Mall Advertising": "Indoor placement",
    "Airport Advertising": "Indoor placement",
}
VERTICAL_FORMATS = {"Mupi", "Digital Street Furniture", "Lamppost Banner"}
ESSENTIAL_COMPONENTS = ("Sharpness", "Visibility", "Lighting")
DISPLAY_PROMPTS = [
    "a digital LED billboard or electronic advertising screen",
    "a printed advertising billboard or paper poster installation",
]
PLACEMENT_PROMPTS = [
    *REGION_PROMPTS,
    "a bounded commercial promotional design on a freestanding digital advertising kiosk or wall-mounted screen",
    "a hanging promotional advertising banner with campaign lettering or product graphics",
    "an architectural beam or column, a storefront entrance, a glass balustrade or ceiling lights without advertising",
    "floor, escalator, ceiling, window or wall surfaces of a shopping center without a commercial display",
]
PRESENTATION_PROMPTS = [
    "an advertising panel with clean smoothly installed material and an intact display",
    "an advertising panel with visibly torn wrinkled material or a broken display",
]
TYPES = ("Execution", "Artwork", "Mockup", "Other image")
LIGHT = ("Daytime", "Nighttime", "Interior")


def bounded(value):
    return float(np.clip(value, 0, 100))


def weighted(components, settings, format_name=None):
    weights = {k: settings.weights[k] * (settings.traffic/100 if k == "Context" else 1)
               for k, v in components.items() if v is not None}
    if format_name in PEDESTRIAN:
        for criterion, factor in (("Context", .7), ("Visibility", 1.10), ("Composition", 1.15)):
            if criterion in weights:
                weights[criterion] *= factor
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


def exposure(gray):
    histogram = np.bincount(gray.ravel(), minlength=256)
    total = gray.size
    dark = histogram[:9].sum() / total
    bright = histogram[250:].sum() / total
    cumulative = histogram.cumsum()
    low, high = np.searchsorted(cumulative, [total*.05, total*.95])
    return bounded(100 - dark * 55 - bright * 70 - max(0, 55 - (high-low))*.55)


def screening(image, dimensions):
    if min(dimensions) < 48 or math.prod(dimensions) < 4096:
        return "Original resolution is too small to assess an advertising placement."
    low, high = image.convert("L").getextrema()
    if high-low <= 6 and all(maximum-minimum <= 6 for minimum, maximum in image.convert("RGB").getextrema()):
        if high <= 12 or low >= 243:
            return "Image is almost uniformly dark or overexposed."
        return "Image contains essentially no visible contrast."
    return None


@contextmanager
def timed(profile, name):
    start = perf_counter()
    try:
        yield
    finally:
        if profile is not None:
            profile[name] = profile.get(name, 0.) + perf_counter() - start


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


def format_decision(path_hint, vector, models, settings, ratio=None):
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
    if ratio is not None:
        for position, name in enumerate(names):
            if name in VERTICAL_FORMATS:
                similarity[position] += .006 if ratio < .83 else (-.010 if ratio > 1.30 else 0)
    index, strength, reliable = evidence(similarity, .18, .009)
    return (names[index] if reliable and strength >= settings.confidence else "Unclassified", strength)


def context(objects, box, scene, fmt, details=None):
    if objects is None:
        return None, None, None, None
    counts = Counter(obj["name"] for obj in objects)
    overlap = [intersection(box, obj["box"]) / area(box) for obj in objects] if box else []
    # Intersection is a potential obstruction. Location and depth are uncertain.
    obstruction = bounded(100 - 170 * max(overlap, default=0)) if any(overlap) else None
    roadside = fmt not in PEDESTRIAN and (scene == 0 or (fmt in ROADSIDE and scene not in (1, 2)))
    if roadside:
        road_zone = [0., max(.36, box[3] - .08), 1., 1.] if box else [.0, .40, 1., 1.]
        visible_vehicles = [obj["box"] for i, obj in enumerate(objects) if obj["name"] in VEHICLES
                            and box and overlap[i] < .10 and area(obj["box"]) > 0
                            and intersection(road_zone, obj["box"]) / area(obj["box"]) >= .45]
        visible = len(visible_vehicles)
        occupied = min(1., sum(intersection(road_zone, vehicle) for vehicle in visible_vehicles) / area(road_zone))
        near_sign = sum(box[0]-.18 <= (vehicle[0]+vehicle[2])/2 <= box[2]+.18
                        for vehicle in visible_vehicles)
        parked_like = sum(
            any(abs(other[3]-vehicle[3]) < .026 and
                abs((other[0]+other[2])-(vehicle[0]+vehicle[2])) < .30
                for j, other in enumerate(visible_vehicles) if j != i)
            for i, vehicle in enumerate(visible_vehicles) if (vehicle[0]+vehicle[2])/2 < .18
            or (vehicle[0]+vehicle[2])/2 > .82
        )
        if details is not None:
            details.update(vehicle_presence="Busy appearance" if visible >= 5 else "Sparse appearance" if visible else "None detected",
                           road_zone_occupancy=round(occupied, 3), vehicles_near_placement=near_sign,
                           roadside_parked_like=parked_like, motion="Undetermined from a single photograph",
                           road_zone_method="Lower scene estimate; no road or lane segmentation")
        context_score = 68 + 6 * math.log2(1 + visible) + min(13, occupied*110) + min(4, near_sign)
        return bounded(context_score), counts, visible, obstruction
    if scene in (1, 2) or fmt in PEDESTRIAN:
        people = sum(obj["name"] == "person" and overlap[i] < .10
                     for i, obj in enumerate(objects)) if box else 0
        if details is not None:
            details["pedestrian_presence"] = people
        return bounded(72 + 7 * math.log2(1 + people)), counts, None, obstruction
    return None, counts, None, obstruction


def match_details(match):
    reference = match.reference
    _, region, ratio, perspective, _ = match.candidate
    artwork_ratio = getattr(reference, "aspect_ratio", None)
    orientation, basis = single_face(region, ratio, perspective, artwork_ratio=artwork_ratio,
                                     visible_share=match.evidence.get("visible_share"))
    return dict(reference_id=reference.identity, reference_name=reference.name,
                reference_path=str(reference.path) if getattr(reference, "path", None) else None,
                reference_inliers=match.inliers, reference_agreement=round(match.agreement, 3),
                reference_score=match.score, reference_status="Confirmed match",
                artwork_aspect_ratio=artwork_ratio, ratio=round(ratio, 2),
                display_orientation=orientation, orientation_basis=basis, display_face_count=1,
                reference_evidence=match.evidence, reference_points=match.evidence.get("reference_points"),
                region=region)


def rank_display_candidates(candidates, similarities, edges):
    """Rank independently plausible display faces and flag competing orientations."""
    supported = []
    nearby_edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    for index, candidate in enumerate(candidates):
        box, region, ratio, perspective, _ = candidate
        base_ad, base_other, kiosk, banner, architecture, surroundings = similarities[index]
        ad = max(base_ad, kiosk, banner)
        other = max(base_other, architecture, surroundings)
        margin = ad-other
        general_match = base_ad >= .20 and base_ad-base_other >= .018
        specific_match = ad >= .21 and margin >= .026 and base_ad >= base_other-.018
        if (not general_match and not specific_match) or margin < -.025:
            continue
        boundary = panel_boundary(nearby_edges, region)
        center_x, center_y = (box[0]+box[2])*.5, (box[1]+box[3])*.5
        centrality = max(0., 1 - math.hypot(center_x-.5, .72*(center_y-.45))*2)
        bounded_area = min(area(box)/.11, 1.)
        rank = (.45*(base_ad-base_other) + .55*margin + .032*boundary +
                .015*centrality + .007*bounded_area)
        orientation = orientation_from_ratio(ratio) if perspective >= .58 else None
        supported.append((index, float(rank), orientation, boundary))
    supported.sort(key=lambda entry: entry[1], reverse=True)
    if not supported:
        return None, (), False
    index, rank, orientation, boundary = supported[0]
    rival_orientations = (entry for entry in supported[1:] if entry[2] and entry[2] != orientation)
    competing = orientation is not None and any(
        rank-rival[1] <= (.014 if min(boundary, rival[3]) >= .35 else .008)
        for rival in rival_orientations
    )
    return index, tuple(entry[0] for entry in supported[1:]), competing


def display_faces(image, candidate, result, models, references, other_candidates, profile, checkpoint):
    """Find a plausible companion only when it can clarify the primary orientation."""
    _, region, ratio, perspective, _ = candidate
    orientation, basis = single_face(region, ratio, perspective, artwork_ratio=result.get("artwork_aspect_ratio"),
                                     visible_share=(result.get("reference_evidence") or {}).get("visible_share"))
    if orientation == "Vertical" or not .70 <= ratio <= 1.65:
        return orientation, basis, 1
    companions = result.get("additional_matches", ())
    with timed(profile, "Advertisement localization"):
        matching_faces = [match for match in companions if paired_faces(region, match["region"], image.size)]
        paired = matching_faces or (references is None and
                                    any(paired_faces(region, proposed[1], image.size) for proposed in other_candidates))
        if paired:
            basis = "Two neighboring advertising faces form a folded horizontal fixture."
            for match in matching_faces:
                match.update(display_orientation="Horizontal", orientation_basis=basis, display_face_count=2)
            return "Horizontal", basis, 2
        if references is None or orientation is not None or result.get("scene") not in ("Roadside", "Uncertain"):
            return orientation, basis, 1
        # Verified reference mode normally skips generic localization. A near-square
        # roadside face can warrant one targeted search for a second panel.
        candidates = [c for c in proposals(image, limit=12) if paired_faces(region, c[1], image.size)][:3]
    if candidates:
        checkpoint()
        with timed(profile, "AI inference"):
            scores = models.images([c[-1] for c in candidates]) @ models.texts(REGION_PROMPTS).T
        if np.any((scores[:, 0] >= .20) & ((scores[:, 0]-scores[:, 1]) >= .018)):
            return "Horizontal", "Two neighboring advertising faces form a folded horizontal fixture.", 2
    return orientation, basis, 1



def evaluate(image, dimensions, hint, models, settings, references, reference_exact,
             *, profile=None, checkpoint=lambda: None, image_features=None):
    features = image_features if image_features is not None else {}
    result = {"dimensions": dimensions, "type": "Uncertain", "format": "Unclassified",
              "confidence": None, "score": None, "components": {},
              "traffic": None, "light": "Uncertain", "region": None, "objects": None,
              "display": "Unknown", "structure": "Unknown", "physical_size": None,
              "reason": "The local visual model is unavailable. Execution eligibility is undetermined."}
    if reference_exact:
        result.update(type="Artwork", reason="The decoded image matches supplied reference artwork.")
        return result
    with timed(profile, "Lightweight screening"):
        reject = screening(image, dimensions)
    if reject:
        result.update(analysis_status="Unusable", reason=reject)
        return result
    if references is not None:
        with timed(profile, "Reference matching"):
            if hasattr(references, "evaluate"):
                match = references.evaluate(image, checkpoint=checkpoint)
                result.update(reference_status=match.status, reference_score=match.score, reason=match.reason)
                if match.primary is None or match.status != "Confirmed match":
                    possible = getattr(match, "possible", None)
                    if possible:
                        result.update(possible_reference_id=possible.identity, possible_reference_name=possible.name,
                                      possible_reference_path=possible.path)
                    return result
                result.update(match_details(match.primary), match_reason=match.reason,
                              additional_matches=[match_details(item) for item in match.additional])
                candidate = match.primary.candidate
            else:
                # V04 test and third-party callers may still supply a list of references.
                match = locate(image, references) if references else None
                if match is None:
                    result.update(reference_status="Unverified", reason="No supplied artwork could be verified in this image.")
                    return result
                candidate, reference, inliers, agreement = match
                result.update(reference_status="Verified", reference_name=reference.name, reference_id=reference.identity,
                              reference_inliers=inliers, reference_agreement=round(agreement, 3))
    if not models.vision:
        with timed(profile, "Quality scoring"):
            result["components"]["Sharpness"] = quality(image, dimensions)
        result["reason"] = "The local visual model is unavailable. Execution eligibility is undetermined."
        return result
    checkpoint()
    with timed(profile, "AI inference"):
        whole = features.get("full_embedding")
        if references is not None and whole is None:
            full, crop_vector = models.images([image, candidate[-1]])
        elif whole is None:
            full = models.images([image])[0]
        else:
            full = np.asarray(whole, dtype=np.float32)
            if references is not None:
                crop_vector = models.images([candidate[-1]])[0]
        features["full_embedding"] = full.tolist()
        result["embedding"] = features["full_embedding"]
        all_scores = full @ models.texts(TYPE_PROMPTS).T
        type_scores, offset = [], 0
        for group in TYPE_GROUPS:
            type_scores.append(float(all_scores[offset:offset+len(group)].max()))
            offset += len(group)
        index, confidence, reliable = evidence(np.asarray(type_scores), .20, .012)
        result["type_strength"] = confidence
    min_strength = max(16, round(settings.confidence * .40))
    if not reliable or confidence < min_strength:
        result["reason"] = "The visual model could not reliably distinguish execution, artwork, mockup or another scene."
        return result
    result["type"] = TYPES[index]
    if index:
        result["reason"] = f"The visual model favors {TYPES[index].lower()} over documentary execution."
        return result
    other_candidates = ()
    competing_orientation = False
    if references is None:
        mode = getattr(settings, "mode", "Balanced")
        candidate_limit = {"Fast": 6, "Balanced": 12, "Deep Analysis": 16}.get(mode, 12)
        with timed(profile, "Advertisement localization"):
            edges = panel_edges(image)
            candidates = proposals(image, limit=candidate_limit, edges=edges)
            if not candidates:
                result["reason"] = "Likely execution photo. No advertising surface could be localized."
                return result
        checkpoint()
        with timed(profile, "AI inference"):
            vectors = models.images([c[-1] for c in candidates])
            region_scores = vectors @ models.texts(PLACEMENT_PROMPTS).T
        with timed(profile, "Advertisement localization"):
            candidate_index, alternatives, competing_orientation = rank_display_candidates(candidates, region_scores, edges)
            if candidate_index is None:
                result["reason"] = "Likely execution photo. The estimated placement lacked sufficient visual evidence."
                return result
            candidate, crop_vector = candidates[candidate_index], vectors[candidate_index]
            other_candidates = [candidates[i] for i in alternatives]
    box, quad, ratio, perspective, crop = candidate
    checkpoint()
    with timed(profile, "OOH classification"):
        fmt, strength = format_decision(hint, full, models, settings, ratio=ratio)
        light, _, light_ok = evidence(full @ models.texts(LIGHT_PROMPTS).T, .18, .018)
        display_idx, display_strength, display_ok = evidence(full @ models.texts(DISPLAY_PROMPTS).T, .20, .022)
        scene, _, scene_ok = evidence(full @ models.texts(SCENE_PROMPTS).T, .18, .012)
        result.update(format=fmt, confidence=strength, light=LIGHT[light] if light_ok else "Uncertain",
                      scene=("Roadside", "Pedestrian", "Indoor", "Close-up")[scene] if scene_ok else "Uncertain",
                      display=("Digital", "Static")[display_idx] if display_ok else "Unknown",
                      display_confidence=display_strength)
    orientation, orientation_basis, face_count = display_faces(
        image, candidate, result, models, references, other_candidates, profile, checkpoint)
    if competing_orientation and face_count == 1:
        orientation = None
        orientation_basis = "Two plausible advertising surfaces disagree on orientation."
    result.update(display_orientation=orientation, orientation_basis=orientation_basis, display_face_count=face_count)
    with timed(profile, "Traffic detection"):
        if "objects" not in features:
            features["objects"] = models.objects(image)
        objects = features["objects"]
        if objects is not None:
            objects = [obj for obj in objects if area(obj["box"]) > 0 and
                       intersection(box, obj["box"]) / area(obj["box"]) < .85]
        contextual_details = {}
        activity, counts, vehicles, obstruction = context(objects, box, scene if scene_ok else None, fmt,
                                                           contextual_details)
    checkpoint()
    with timed(profile, "Quality scoring"):
        if "sharpness" not in features:
            features["sharpness"] = quality(image, dimensions)
        clipping = min(box[0], box[1], 1-box[2], 1-box[3]) < .015
        center_offset = math.hypot((box[0]+box[2])/2-.5, ((box[1]+box[3])/2-.40)*.72)
        composition = bounded(100 - 32 * (1-perspective) - 85 * max(0, center_offset-.10))
        footprint = area(box)
        prominence = bounded(55 + 47 * math.sqrt(footprint/.32))
        gray_crop = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
        resolution_penalty = max(0., 18 * (1 - min(crop.size)/110))
        visibility = bounded(40 + .62 * crisp(gray_crop) - resolution_penalty - (30 if clipping else 0))
        appearance, appearance_strength, appearance_ok = evidence(crop_vector @ models.texts(PRESENTATION_PROMPTS).T,
                                                                 .23, .032)
        presentation = (min(95, 66+appearance_strength*.27) if appearance == 0
                        else max(25, 62-appearance_strength*.28)) if appearance_ok else None
        components = {"Sharpness": features["sharpness"], "Visibility": visibility, "Composition": composition,
                      "Context": activity, "Lighting": exposure(gray_crop), "Prominence": prominence,
                      "Obstruction": obstruction, "Presentation": presentation}
        components = {k: round(v, 1) if v is not None else None for k, v in components.items()}
        physical = stated_size(hint)
        inferred_orientation = proportion(ratio) if perspective >= .62 else None
        artwork_ratio = result.get("artwork_aspect_ratio")
        structure = STRUCTURES.get(fmt, fmt) if fmt not in ("Unclassified", "Other OOH Formats") else "Unknown"
        result.update(region=quad, ratio=round(ratio, 2), physical_size=physical,
                      size=physical or inferred_orientation, structure=structure,
                      artwork_orientation=proportion(artwork_ratio) if artwork_ratio else None,
                      surface_orientation=inferred_orientation, surface_footprint=round(footprint, 4),
                      camera="Angled" if perspective < .72 else "Front-facing appearance",
                      analysis_status="Complete", components=components, traffic=vehicles, objects=objects,
                      object_counts=counts, context_details=contextual_details, placement_may_be_cropped=clipping)
        rescore(result, settings)
    return result


def rescore(result, settings):
    """Apply current quality settings to measurements without invoking models."""
    if result.get("analysis_status") != "Complete":
        return result.get("score")
    values = result["components"]
    if any(values.get(key) is None for key in ESSENTIAL_COMPONENTS):
        result.update(score=None, reason="The advertising surface lacks essential quality measurements.")
        return None
    score = weighted(values, settings, result.get("format"))
    result.update(score=score,
                  reason="No weighted criteria apply." if score is None else explanation(
                      score, settings.threshold, values, result.get("traffic"), result.get("placement_may_be_cropped")))
    return score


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
