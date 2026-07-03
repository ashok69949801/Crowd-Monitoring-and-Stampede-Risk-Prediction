from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackedObject:
    track_id: int
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    velocity: tuple[float, float]


@dataclass
class _TrackState:
    track_id: int
    bbox: np.ndarray
    center: np.ndarray
    velocity: np.ndarray
    hits: int = 1
    missed: int = 0


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])

    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


class SortTracker:
    """Simple SORT-style tracker with IoU + Hungarian matching."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 20, min_hits: int = 2) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits

        self.next_id = 1
        self.tracks: dict[int, _TrackState] = {}

    def update(self, boxes: list[tuple[int, int, int, int]]) -> list[TrackedObject]:
        det_boxes = np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 4), dtype=np.float32)

        track_ids = list(self.tracks.keys())
        unmatched_tracks = set(track_ids)
        unmatched_detections = set(range(len(det_boxes)))
        matches: list[tuple[int, int]] = []

        if track_ids and len(det_boxes) > 0:
            track_boxes = np.stack([self.tracks[track_id].bbox for track_id in track_ids])
            iou_matrix = np.zeros((len(track_ids), len(det_boxes)), dtype=np.float32)

            for row, track_box in enumerate(track_boxes):
                for col, det_box in enumerate(det_boxes):
                    iou_matrix[row, col] = _iou(track_box, det_box)

            row_idx, col_idx = linear_sum_assignment(1.0 - iou_matrix)
            for row, col in zip(row_idx, col_idx):
                if iou_matrix[row, col] < self.iou_threshold:
                    continue
                track_id = track_ids[row]
                matches.append((track_id, col))
                unmatched_tracks.discard(track_id)
                unmatched_detections.discard(col)

        for track_id, det_id in matches:
            state = self.tracks[track_id]
            new_box = det_boxes[det_id]
            new_center = np.array(
                [
                    (new_box[0] + new_box[2]) / 2.0,
                    (new_box[1] + new_box[3]) / 2.0,
                ],
                dtype=np.float32,
            )
            state.velocity = new_center - state.center
            state.center = new_center
            state.bbox = new_box
            state.hits += 1
            state.missed = 0

        for track_id in list(unmatched_tracks):
            self.tracks[track_id].missed += 1

        for det_id in unmatched_detections:
            box = det_boxes[det_id]
            center = np.array(
                [
                    (box[0] + box[2]) / 2.0,
                    (box[1] + box[3]) / 2.0,
                ],
                dtype=np.float32,
            )
            self.tracks[self.next_id] = _TrackState(
                track_id=self.next_id,
                bbox=box,
                center=center,
                velocity=np.array([0.0, 0.0], dtype=np.float32),
            )
            self.next_id += 1

        expired = [track_id for track_id, state in self.tracks.items() if state.missed > self.max_age]
        for track_id in expired:
            del self.tracks[track_id]

        active_tracks: list[TrackedObject] = []
        for track_id, state in self.tracks.items():
            if state.hits < self.min_hits or state.missed > 0:
                continue
            x1, y1, x2, y2 = state.bbox.astype(int)
            cx, cy = state.center.astype(int)
            vx, vy = state.velocity.astype(float)
            active_tracks.append(
                TrackedObject(
                    track_id=track_id,
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                    velocity=(vx, vy),
                )
            )

        return active_tracks
