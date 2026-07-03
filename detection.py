import os
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

if "YOLO_CONFIG_DIR" not in os.environ:
    local_cfg = os.path.abspath(os.path.join(os.getcwd(), ".yolo_config"))
    os.makedirs(local_cfg, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = local_cfg

from ultralytics import YOLO


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int


class PersonDetector:
    """YOLO person detector with optional tiled dense-crowd inference."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        imgsz: int = 960,
        classes: Iterable[int] = (0,),
        device: str | None = None,
        dense_mode: bool = False,
        tile_size: int = 640,
        tile_overlap: float = 0.30,
        merge_iou: float = 0.65,
        max_det: int = 2000,
        model_iou: float = 0.65,
        tile_conf_threshold: float | None = None,
        min_box_width: int = 12,
        min_box_height: int = 18,
        min_box_area_ratio: float = 0.00004,
        min_aspect_ratio: float = 0.35,
        max_aspect_ratio: float = 6.0,
        single_person_correction: bool = True,
        single_person_max_detections: int = 12,
        close_face_area_ratio: float = 0.025,
        max_people: int = 0,
    ) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.classes = list(classes)
        self.device = device
        self.dense_mode = dense_mode
        self.tile_size = max(256, int(tile_size))
        self.tile_overlap = float(np.clip(tile_overlap, 0.0, 0.7))
        self.merge_iou = float(np.clip(merge_iou, 0.1, 0.9))
        self.max_det = max(1, int(max_det))
        self.model_iou = float(np.clip(model_iou, 0.05, 0.95))
        if tile_conf_threshold is None:
            tile_conf_threshold = max(0.08, self.conf_threshold * 0.75)
        self.tile_conf_threshold = float(np.clip(tile_conf_threshold, 0.01, 1.0))
        self.min_box_width = max(1, int(min_box_width))
        self.min_box_height = max(1, int(min_box_height))
        self.min_box_area_ratio = float(max(0.0, min_box_area_ratio))
        self.min_aspect_ratio = float(max(0.01, min_aspect_ratio))
        self.max_aspect_ratio = float(max(self.min_aspect_ratio, max_aspect_ratio))
        self.single_person_correction = single_person_correction
        self.single_person_max_detections = max(1, int(single_person_max_detections))
        self.close_face_area_ratio = float(max(0.0, close_face_area_ratio))
        self.face_cascades = self._load_face_cascades() if single_person_correction else []
        self.max_people = max(0, int(max_people))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        detections = self._infer_frame(frame, 0, 0, self.conf_threshold)

        if self.dense_mode:
            h, w = frame.shape[:2]
            if max(h, w) > self.tile_size:
                detections.extend(self._infer_tiles(frame))

        deduplicated = self._deduplicate(detections, self.merge_iou)
        filtered = self._filter_plausible_people(deduplicated, frame.shape[:2])
        if self.single_person_correction:
            filtered = self._correct_closeup_single_person(frame, filtered)
        return self._limit_people(filtered)

    def _infer_frame(self, image: np.ndarray, offset_x: int, offset_y: int, conf: float) -> list[Detection]:
        results = self.model.predict(
            source=image,
            conf=conf,
            imgsz=self.imgsz,
            classes=self.classes,
            iou=self.model_iou,
            max_det=self.max_det,
            verbose=False,
            device=self.device,
        )
        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return []

        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)

        detections: list[Detection] = []
        height, width = image.shape[:2]
        for box, score, class_id in zip(xyxy, confs, classes):
            x1, y1, x2, y2 = box
            x1 = int(np.clip(round(x1) + offset_x, offset_x, offset_x + width - 1))
            y1 = int(np.clip(round(y1) + offset_y, offset_y, offset_y + height - 1))
            x2 = int(np.clip(round(x2) + offset_x, offset_x + 1, offset_x + width))
            y2 = int(np.clip(round(y2) + offset_y, offset_y + 1, offset_y + height))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(score),
                    class_id=int(class_id),
                )
            )

        return detections

    def _infer_tiles(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        step = max(64, int(self.tile_size * (1.0 - self.tile_overlap)))

        xs = list(range(0, max(1, w - self.tile_size + 1), step))
        ys = list(range(0, max(1, h - self.tile_size + 1), step))
        if not xs or xs[-1] != max(0, w - self.tile_size):
            xs.append(max(0, w - self.tile_size))
        if not ys or ys[-1] != max(0, h - self.tile_size):
            ys.append(max(0, h - self.tile_size))

        detections: list[Detection] = []
        for y in ys:
            for x in xs:
                tile = frame[y : y + self.tile_size, x : x + self.tile_size]
                if tile.size == 0:
                    continue
                detections.extend(self._infer_frame(tile, x, y, self.tile_conf_threshold))

        return detections

    def _filter_plausible_people(
        self,
        detections: list[Detection],
        frame_shape: tuple[int, int],
    ) -> list[Detection]:
        height, width = frame_shape
        frame_area = float(max(1, height * width))
        filtered: list[Detection] = []

        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            box_width = max(0, x2 - x1)
            box_height = max(0, y2 - y1)
            box_area = float(box_width * box_height)
            aspect_ratio = box_height / max(1.0, float(box_width))

            if box_width < self.min_box_width or box_height < self.min_box_height:
                continue
            if box_area < self.min_box_area_ratio * frame_area:
                continue
            if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
                continue

            filtered.append(detection)

        return filtered

    def _limit_people(self, detections: list[Detection]) -> list[Detection]:
        if self.max_people <= 0 or len(detections) <= self.max_people:
            return detections

        return sorted(
            detections,
            key=lambda detection: (detection.confidence, self._area(detection.bbox)),
            reverse=True,
        )[: self.max_people]

    @staticmethod
    def _load_face_cascades() -> list[cv2.CascadeClassifier]:
        cascade_names = [
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        ]
        cascades: list[cv2.CascadeClassifier] = []
        base_dir = getattr(cv2.data, "haarcascades", "")

        for cascade_name in cascade_names:
            path = os.path.join(base_dir, cascade_name)
            cascade = cv2.CascadeClassifier(path)
            if not cascade.empty():
                cascades.append(cascade)

        return cascades

    def _detect_large_faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if not self.face_cascades:
            return []

        height, width = frame.shape[:2]
        min_face = max(24, int(min(height, width) * 0.08))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)

        faces: list[tuple[int, int, int, int]] = []
        for cascade in self.face_cascades:
            detected = cascade.detectMultiScale(
                equalized,
                scaleFactor=1.08,
                minNeighbors=5,
                minSize=(min_face, min_face),
            )
            for x, y, face_w, face_h in detected:
                faces.append((int(x), int(y), int(x + face_w), int(y + face_h)))

        deduplicated = self._deduplicate_faces(faces)
        frame_area = float(max(1, height * width))
        return [
            face
            for face in deduplicated
            if self._area(face) / frame_area >= self.close_face_area_ratio
        ]

    def _correct_closeup_single_person(
        self,
        frame: np.ndarray,
        detections: list[Detection],
    ) -> list[Detection]:
        large_faces = self._detect_large_faces(frame)
        if not large_faces:
            return detections

        if len(detections) > self.single_person_max_detections:
            return detections

        if len(large_faces) != 1:
            return detections

        height, width = frame.shape[:2]
        frame_area = float(max(1, height * width))
        largest_detection_area = max((self._area(det.bbox) for det in detections), default=0.0)
        if largest_detection_area / frame_area >= 0.18:
            return detections

        person_box = self._person_box_from_face(large_faces[0], frame.shape[:2])
        confidence = max((det.confidence for det in detections), default=self.conf_threshold)
        confidence = float(np.clip(max(confidence, 0.60), 0.0, 1.0))
        return [Detection(bbox=person_box, confidence=confidence, class_id=0)]

    @staticmethod
    def _person_box_from_face(
        face_box: tuple[int, int, int, int],
        frame_shape: tuple[int, int],
    ) -> tuple[int, int, int, int]:
        height, width = frame_shape
        x1, y1, x2, y2 = face_box
        face_w = max(1, x2 - x1)
        face_h = max(1, y2 - y1)

        px1 = int(np.clip(x1 - 1.20 * face_w, 0, width - 1))
        py1 = int(np.clip(y1 - 0.55 * face_h, 0, height - 1))
        px2 = int(np.clip(x2 + 1.20 * face_w, px1 + 1, width))
        py2 = int(np.clip(y2 + 2.80 * face_h, py1 + 1, height))
        return px1, py1, px2, py2

    def _deduplicate_faces(self, faces: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        ranked = sorted(faces, key=self._area, reverse=True)
        kept: list[tuple[int, int, int, int]] = []

        for face in ranked:
            if all(self._iou(face, existing) <= 0.35 for existing in kept):
                kept.append(face)

        return kept

    @staticmethod
    def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        x1 = max(ax1, bx1)
        y1 = max(ay1, by1)
        x2 = min(ax2, bx2)
        y2 = min(ay2, by2)

        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter = inter_w * inter_h

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        if union <= 0:
            return 0.0
        return inter / union

    @staticmethod
    def _intersection_area(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
        inter_h = max(0, min(ay2, by2) - max(ay1, by1))
        return float(inter_w * inter_h)

    @staticmethod
    def _area(box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = box
        return float(max(0, x2 - x1) * max(0, y2 - y1))

    @staticmethod
    def _center_distance_ratio(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        acx = (ax1 + ax2) / 2.0
        acy = (ay1 + ay2) / 2.0
        bcx = (bx1 + bx2) / 2.0
        bcy = (by1 + by2) / 2.0
        center_distance = float(np.hypot(acx - bcx, acy - bcy))

        diag_a = float(np.hypot(max(1, ax2 - ax1), max(1, ay2 - ay1)))
        diag_b = float(np.hypot(max(1, bx2 - bx1), max(1, by2 - by1)))
        return center_distance / max(1.0, min(diag_a, diag_b))

    def _is_duplicate(self, detection: Detection, existing: Detection, iou_thr: float) -> bool:
        iou = self._iou(detection.bbox, existing.bbox)
        if iou <= iou_thr:
            return False

        center_ratio = self._center_distance_ratio(detection.bbox, existing.bbox)
        if center_ratio <= 0.35:
            return True

        inter = self._intersection_area(detection.bbox, existing.bbox)
        smaller_area = min(self._area(detection.bbox), self._area(existing.bbox))
        containment = inter / max(1.0, smaller_area)
        return containment >= 0.92 and center_ratio <= 0.55

    def _deduplicate(self, detections: list[Detection], iou_thr: float) -> list[Detection]:
        """
        Merge duplicate boxes from overlapping tiles.

        Standard NMS can remove a real person in dense crowds when two people overlap.
        This merge is stricter: boxes must overlap and have nearby centers before one
        is treated as a duplicate.
        """
        if not detections:
            return []

        ranked = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept: list[Detection] = []

        for det in ranked:
            keep = True
            for existing in kept:
                if self._is_duplicate(det, existing, iou_thr):
                    keep = False
                    break
            if keep:
                kept.append(det)

        return kept
