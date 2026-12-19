"""One-to-one canonical point matching for human-reviewed audit proposals."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Sequence

from neural_network.archery_ml.evaluate import _match
from neural_network.archery_ml.postprocess import ImpactPrediction


@dataclass(frozen=True)
class MatchThresholds:
    match_radius: float
    move_min: float
    move_max: float
    confidence_min: float
    ambiguity_margin: float

    def __post_init__(self) -> None:
        if (not all(math.isfinite(v) for v in vars(self).values())
                or not 0 < self.match_radius <= 2
                or not 0 <= self.move_min <= self.move_max <= self.match_radius
                or not 0 <= self.confidence_min <= 1 or self.ambiguity_margin < 0):
            raise ValueError("invalid matching thresholds")


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    kind: str
    face_index: int
    annotation_index: int | None
    prediction_index: int | None
    old_position: tuple[float, float] | None
    proposed_position: tuple[float, float] | None
    confidence: float | None
    distance: float | None
    reason: str
    status: str = "PENDING"


def propose(*, sample_id: str, face_index: int,
            annotations: Sequence[tuple[float, float]], predictions: Sequence[ImpactPrediction],
            thresholds: MatchThresholds, model_sha256: str,
            annotation_revision: str, geometry_revision: str) -> list[Proposal]:
    """Classify candidates without changing labels or declaring unmatched GT false.

    Points use the existing [-1, 1] canonical coordinates. Inference failures
    must be raised by the caller; an empty successful prediction is only a hint
    to review existing annotations, never a deletion.
    """
    if not sample_id or not model_sha256 or not annotation_revision or not geometry_revision:
        raise ValueError("sample and provenance identities are required")
    if type(face_index) is not int or face_index < 0:
        raise ValueError("invalid face index")
    for point in annotations:
        if len(point) != 2 or not all(math.isfinite(v) and -1 <= v <= 1 for v in point):
            raise ValueError("invalid canonical annotation")
    for pred in predictions:
        if (pred.face_index != face_index or not all(math.isfinite(v) for v in
            (pred.x_norm, pred.y_norm, pred.confidence)) or not 0 <= pred.confidence <= 1):
            raise ValueError("invalid prediction or mismatched face")
    candidates = [i for i, pred in enumerate(predictions) if pred.confidence >= thresholds.confidence_min]
    selected = [predictions[i] for i in candidates]
    matched = _match(selected, annotations, thresholds.match_radius)
    result = []

    def append(kind: str, annotation: int | None, prediction: int | None,
               distance: float | None, reason: str) -> None:
        old = tuple(annotations[annotation]) if annotation is not None else None
        new = (predictions[prediction].x_norm, predictions[prediction].y_norm) if prediction is not None else None
        payload = {"sample_id": sample_id, "face_index": face_index, "annotation": annotation,
                   "prediction": prediction, "kind": kind, "model": model_sha256,
                   "annotation_revision": annotation_revision, "geometry_revision": geometry_revision}
        identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        result.append(Proposal(identity, kind, face_index, annotation, prediction, old, new,
                    predictions[prediction].confidence if prediction is not None else None,
                    distance, reason))

    matched_predictions = set()
    matched_annotations = set()
    for p, a, distance in matched:
        index = candidates[p]
        matched_predictions.add(index)
        matched_annotations.add(a)
        alternatives = sorted(math.hypot(predictions[index].x_norm - point[0],
                                         predictions[index].y_norm - point[1])
                              for j, point in enumerate(annotations) if j != a)
        ambiguous = bool(alternatives and alternatives[0] <= thresholds.match_radius
                         and alternatives[0] - distance <= thresholds.ambiguity_margin)
        if ambiguous or distance > thresholds.move_max:
            append("AMBIGUOUS_MATCH", a, index, distance, "competing or distant association")
        elif distance >= thresholds.move_min:
            append("MOVE_IMPACT", a, index, distance, "canonical localization differs")
    for index in candidates:
        if index not in matched_predictions:
            append("ADD_IMPACT", None, index, None, "unmatched model prediction")
    for index in range(len(annotations)):
        if index not in matched_annotations:
            append("REVIEW_EXTRA_IMPACT", index, None, None,
                   "model did not match an existing point; no deletion implied")
    return result


def as_documents(proposals: Sequence[Proposal]) -> list[dict]:
    return [asdict(proposal) for proposal in proposals]
