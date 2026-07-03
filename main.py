import argparse
import csv
import os
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from crowdguard.density import DensityEstimator
from crowdguard.detection import PersonDetector
from crowdguard.prediction import CrowdLSTMPredictor
from crowdguard.tracking import SortTracker, TrackedObject


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


@dataclass
class ZoneMetric:
    zone_id: str
    rect: tuple[int, int, int, int]
    count: int
    area_m2: float
    density: float
    status: str


class ScalarKalmanFusion:
    """Fuses video count and optional sensor count into one stable estimate."""

    def __init__(self, process_noise: float = 0.05, video_noise: float = 1.2, sensor_noise: float = 3.5) -> None:
        self.x = 0.0
        self.p = 1.0
        self.q = process_noise
        self.r_video = video_noise
        self.r_sensor = sensor_noise

    def update(self, video_measurement: float, sensor_measurement: float | None = None) -> float:
        self.p += self.q

        self.x, self.p = self._measurement_update(self.x, self.p, video_measurement, self.r_video)
        if sensor_measurement is not None:
            self.x, self.p = self._measurement_update(self.x, self.p, sensor_measurement, self.r_sensor)

        return self.x

    @staticmethod
    def _measurement_update(state: float, uncertainty: float, measurement: float, noise: float) -> tuple[float, float]:
        kalman_gain = uncertainty / (uncertainty + noise)
        state = state + kalman_gain * (measurement - state)
        uncertainty = (1.0 - kalman_gain) * uncertainty
        return state, uncertainty


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time crowd stampede risk monitoring")
    parser.add_argument("--source", default="0", help="Camera index (0), video path, or image path")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.16, help="YOLO confidence threshold (lower improves dense-crowd recall)")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO image size")
    parser.add_argument("--dense-mode", dest="dense_mode", action="store_true", default=True, help="Enable tiled high-recall detection (default)")
    parser.add_argument("--fast-mode", dest="dense_mode", action="store_false", help="Disable tiled detection for faster, lower-recall runs")
    parser.add_argument("--tile-size", type=int, default=640, help="Tile size for dense-mode inference")
    parser.add_argument("--tile-overlap", type=float, default=0.35, help="Tile overlap ratio for dense-mode [0-0.7]")
    parser.add_argument("--tile-conf", type=float, default=None, help="Tile confidence threshold; default is auto-lower than --conf")
    parser.add_argument("--merge-iou", type=float, default=0.65, help="IoU threshold for merging tiled detections")
    parser.add_argument("--model-iou", type=float, default=0.65, help="YOLO internal NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=2000, help="Maximum YOLO detections per full frame or tile")
    parser.add_argument("--min-box-width", type=int, default=12, help="Reject person boxes narrower than this many pixels")
    parser.add_argument("--min-box-height", type=int, default=18, help="Reject person boxes shorter than this many pixels")
    parser.add_argument("--min-box-area-ratio", type=float, default=0.00004, help="Reject tiny boxes below this frame-area ratio")
    parser.add_argument("--min-person-aspect", type=float, default=0.35, help="Minimum person box height/width ratio")
    parser.add_argument("--max-person-aspect", type=float, default=6.0, help="Maximum person box height/width ratio")
    parser.add_argument("--single-person-correction", dest="single_person_correction", action="store_true", default=True, help="Collapse close-up face/body fragments into one person")
    parser.add_argument("--no-single-person-correction", dest="single_person_correction", action="store_false", help="Disable close-up single-person correction")
    parser.add_argument("--max-people", type=int, default=0, help="Limit visible detections; 0 means no limit")
    parser.add_argument("--single-person-mode", dest="max_people", action="store_const", const=1, help="Shortcut for --max-people 1")
    parser.add_argument("--rows", type=int, default=3, help="Zone grid rows")
    parser.add_argument("--cols", type=int, default=3, help="Zone grid columns")
    parser.add_argument("--meters-per-pixel", type=float, default=0.04, help="Approximate scene calibration")
    parser.add_argument("--safe-density", type=float, default=2.0, help="Safe threshold (persons/m^2)")
    parser.add_argument("--warning-density", type=float, default=4.0, help="Danger threshold (persons/m^2)")
    parser.add_argument("--max-width", type=int, default=0, help="Resize input width for speed; 0 keeps original width")
    parser.add_argument("--trail", type=int, default=20, help="History length for each tracked ID")
    parser.add_argument("--min-track-hits", type=int, default=1, help="Minimum hits before showing a track ID")
    parser.add_argument("--min-movement-tracks", type=int, default=3, help="Minimum active tracks before movement can be abnormal")
    parser.add_argument("--min-risk-people", type=int, default=3, help="Minimum people before stampede risk can scale to full strength")
    parser.add_argument("--speed-threshold", type=float, default=18.0, help="Abnormal speed threshold (pixels/frame)")
    parser.add_argument("--predict-horizon", type=int, default=45, help="Future horizon (frames)")
    parser.add_argument("--sensor-csv", default="", help="Optional sensor count CSV (device_count column or single column)")
    parser.add_argument("--output", default="", help="Optional output video or image path")
    parser.add_argument("--log-interval", type=int, default=25, help="Console report interval")
    parser.add_argument("--max-frames", type=int, default=0, help="Process only the first N frames; 0 means full source")
    parser.add_argument("--no-display", action="store_true", help="Disable cv2.imshow")
    args = parser.parse_args()
    validate_args(parser, args)
    return args


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    checks = [
        (0.01 <= args.conf <= 1.0, "--conf must be between 0.01 and 1.0"),
        (args.tile_conf is None or 0.01 <= args.tile_conf <= 1.0, "--tile-conf must be between 0.01 and 1.0"),
        (args.imgsz >= 320, "--imgsz must be at least 320"),
        (args.tile_size >= 256, "--tile-size must be at least 256"),
        (0.0 <= args.tile_overlap <= 0.7, "--tile-overlap must be between 0.0 and 0.7"),
        (0.1 <= args.merge_iou <= 0.9, "--merge-iou must be between 0.1 and 0.9"),
        (0.05 <= args.model_iou <= 0.95, "--model-iou must be between 0.05 and 0.95"),
        (args.max_det >= 1, "--max-det must be at least 1"),
        (args.min_box_width >= 1, "--min-box-width must be at least 1"),
        (args.min_box_height >= 1, "--min-box-height must be at least 1"),
        (args.min_box_area_ratio >= 0, "--min-box-area-ratio must be 0 or greater"),
        (args.min_person_aspect > 0, "--min-person-aspect must be greater than 0"),
        (args.max_person_aspect >= args.min_person_aspect, "--max-person-aspect must be greater than or equal to --min-person-aspect"),
        (args.max_people >= 0, "--max-people must be 0 or greater"),
        (args.rows >= 1, "--rows must be at least 1"),
        (args.cols >= 1, "--cols must be at least 1"),
        (args.meters_per_pixel > 0, "--meters-per-pixel must be greater than 0"),
        (args.safe_density >= 0, "--safe-density must be greater than or equal to 0"),
        (args.warning_density > args.safe_density, "--warning-density must be greater than --safe-density"),
        (args.max_width >= 0, "--max-width must be 0 or greater"),
        (args.trail >= 2, "--trail must be at least 2"),
        (args.min_track_hits >= 1, "--min-track-hits must be at least 1"),
        (args.min_movement_tracks >= 1, "--min-movement-tracks must be at least 1"),
        (args.min_risk_people >= 1, "--min-risk-people must be at least 1"),
        (args.speed_threshold > 0, "--speed-threshold must be greater than 0"),
        (args.predict_horizon >= 0, "--predict-horizon must be 0 or greater"),
        (args.log_interval >= 1, "--log-interval must be at least 1"),
        (args.max_frames >= 0, "--max-frames must be 0 or greater"),
    ]
    for ok, message in checks:
        if not ok:
            parser.error(message)


def parse_source(source: str) -> int | str:
    normalized = source.strip().strip("\"").strip("'")
    if normalized.isdigit():
        return int(normalized)

    normalized = os.path.expanduser(normalized)
    return normalized if os.path.isabs(normalized) else os.path.abspath(normalized)


def is_image_path(path: str | int) -> bool:
    if not isinstance(path, str):
        return False
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS


def list_available_sources(data_dir: str = "data") -> list[str]:
    extensions = IMAGE_EXTENSIONS | {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".wmv"}
    if not os.path.isdir(data_dir):
        return []

    sources: list[str] = []
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in extensions:
            sources.append(path)

    return sources


def missing_source_message(provided: str, resolved: str) -> str:
    available_sources = list_available_sources()
    lines = [
        "Source file not found.",
        f"Provided: {provided}",
        f"Resolved: {resolved}",
        "",
        "Fix:",
        "- Put your image/video file in the data folder, or pass the full path to --source.",
        r"- Example video: --source ""data\crowd.mp4""",
        r"- Example image: --source ""data\your_image.jpg""",
        "- Webcam mode: --source 0",
    ]

    if available_sources:
        lines.extend(["", "Available source files found:"])
        lines.extend(f"- {path}" for path in available_sources)

    return "\n".join(lines)


def preprocess_frame(frame: np.ndarray, max_width: int, clahe: cv2.CLAHE) -> tuple[np.ndarray, np.ndarray]:
    height, width = frame.shape[:2]
    if max_width > 0 and width > max_width:
        scale = max_width / width
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)

    # Contrast normalization for varying illumination.
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    normalized = enhanced.astype(np.float32) / 255.0
    return enhanced, normalized


def head_point_from_bbox(bbox: tuple[int, int, int, int]) -> tuple[int, int]:
    x1, y1, x2, y2 = bbox
    height = max(1, y2 - y1)
    head_x = int((x1 + x2) / 2)
    head_y = int(y1 + 0.16 * height)
    return head_x, head_y


def build_zones(width: int, height: int, rows: int, cols: int, meters_per_pixel: float) -> list[dict]:
    zones: list[dict] = []
    rows = max(1, min(rows, height))
    cols = max(1, min(cols, width))
    x_edges = np.linspace(0, width, cols + 1, dtype=np.int32)
    y_edges = np.linspace(0, height, rows + 1, dtype=np.int32)

    for row in range(rows):
        for col in range(cols):
            x1 = int(x_edges[col])
            y1 = int(y_edges[row])
            x2 = int(x_edges[col + 1])
            y2 = int(y_edges[row + 1])
            area_px = float((x2 - x1) * (y2 - y1))
            area_m2 = max(area_px * (meters_per_pixel**2), 1e-6)
            zones.append({"zone_id": f"Z{row + 1}-{col + 1}", "rect": (x1, y1, x2, y2), "area_m2": area_m2})

    return zones


def classify_density(density: float, safe_density: float, warning_density: float) -> str:
    if density < safe_density:
        return "SAFE"
    if density < warning_density:
        return "WARNING"
    return "DANGER"


def analyze_zones(
    head_points: list[tuple[int, int]],
    zones: list[dict],
    safe_density: float,
    warning_density: float,
) -> tuple[list[ZoneMetric], ZoneMetric]:
    counts = [0 for _ in zones]

    for cx, cy in head_points:
        for index, zone in enumerate(zones):
            x1, y1, x2, y2 = zone["rect"]
            if x1 <= cx < x2 and y1 <= cy < y2:
                counts[index] += 1
                break

    zone_metrics: list[ZoneMetric] = []
    for zone, count in zip(zones, counts):
        density = count / zone["area_m2"]
        status = classify_density(density, safe_density, warning_density)
        zone_metrics.append(
            ZoneMetric(
                zone_id=zone["zone_id"],
                rect=zone["rect"],
                count=count,
                area_m2=zone["area_m2"],
                density=density,
                status=status,
            )
        )

    hottest = max(zone_metrics, key=lambda item: item.density)
    return zone_metrics, hottest


def analyze_movement(
    history: dict[int, deque[tuple[int, int]]],
    active_track_ids: set[int],
    speed_threshold: float,
    min_active_tracks: int,
) -> dict:
    if len(active_track_ids) < min_active_tracks:
        return {
            "avg_speed": 0.0,
            "volatility": 0.0,
            "opposite_ratio": 0.0,
            "abnormal": False,
            "dominant": np.array([0.0, 0.0], dtype=np.float32),
        }

    vectors = []
    speeds = []
    direction_changes = 0
    direction_samples = 0

    for track_id, path in history.items():
        if track_id not in active_track_ids:
            continue

        if len(path) >= 2:
            p1 = np.array(path[-2], dtype=np.float32)
            p2 = np.array(path[-1], dtype=np.float32)
            v = p2 - p1
            speed = float(np.linalg.norm(v))
            if speed > 0:
                vectors.append(v)
                speeds.append(speed)

        if len(path) >= 3:
            v1 = np.array(path[-2], dtype=np.float32) - np.array(path[-3], dtype=np.float32)
            v2 = np.array(path[-1], dtype=np.float32) - np.array(path[-2], dtype=np.float32)
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 1.0 and n2 > 1.0:
                cosine = float(np.dot(v1, v2) / (n1 * n2 + 1e-6))
                angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
                direction_samples += 1
                if angle > 70.0:
                    direction_changes += 1

    avg_speed = float(np.mean(speeds)) if speeds else 0.0
    volatility = direction_changes / direction_samples if direction_samples > 0 else 0.0

    opposite_ratio = 0.0
    dominant = np.array([0.0, 0.0], dtype=np.float32)
    if vectors:
        stack = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(stack, axis=1, keepdims=True) + 1e-6
        unit = stack / norms
        dominant = unit.mean(axis=0)
        dn = float(np.linalg.norm(dominant))
        if dn > 1e-6:
            dominant /= dn
            cosine = unit @ dominant
            opposite_ratio = float(np.mean(cosine < -0.2))

    abnormal = avg_speed > speed_threshold or volatility > 0.28 or opposite_ratio > 0.25

    return {
        "avg_speed": avg_speed,
        "volatility": volatility,
        "opposite_ratio": opposite_ratio,
        "abnormal": abnormal,
        "dominant": dominant,
    }


def blend_counts(visible_count: float, density_count: float) -> float:
    if visible_count <= 0:
        return max(0.0, density_count)

    if density_count > visible_count:
        alpha = 0.55
    else:
        alpha = 0.75
    return alpha * visible_count + (1.0 - alpha) * density_count


def estimate_crowd_pressure(
    head_points: list[tuple[int, int]],
    boxes: list[tuple[int, int, int, int]],
) -> float:
    if len(head_points) < 2:
        return 0.0

    points = np.array(head_points, dtype=np.float32)
    diff = points[:, None, :] - points[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dists, np.inf)
    nearest = np.min(dists, axis=1)

    widths = [max(1, x2 - x1) for x1, _, x2, _ in boxes]
    reference_space = max(18.0, float(np.median(widths)) * 0.90) if widths else 28.0
    pressure = np.clip((reference_space - nearest) / reference_space, 0.0, 1.0)
    return float(np.mean(pressure))


def calculate_risk(
    hottest_zone: ZoneMetric,
    movement: dict,
    predicted_peak: float,
    crowd_pressure: float,
    zone_concentration: float,
    observed_count: float,
    min_risk_people: int,
    warning_density: float,
    speed_threshold: float,
) -> float:
    crowd_scale = float(np.clip(observed_count / max(1.0, float(min_risk_people)), 0.0, 1.0))
    density_component = min(1.0, hottest_zone.density / max(warning_density, 1e-6))

    movement_component = (
        0.25 * min(1.0, movement["avg_speed"] / max(speed_threshold, 1e-6))
        + 0.40 * min(1.0, movement["volatility"] / 0.40)
        + 0.35 * min(1.0, movement["opposite_ratio"] / 0.45)
    )

    prediction_component = min(1.0, predicted_peak / max(warning_density, 1e-6))
    concentration_component = float(np.clip(zone_concentration, 0.0, 1.0))
    crowd_component = max(float(np.clip(crowd_pressure, 0.0, 1.0)), 0.65 * concentration_component)
    density_fallback = max(density_component, 0.75 * crowd_component + 0.25 * concentration_component)

    risk = 100.0 * (
        0.35 * density_fallback
        + 0.28 * movement_component
        + 0.15 * prediction_component
        + 0.14 * crowd_component
        + 0.08 * concentration_component
    )
    risk *= crowd_scale
    return float(np.clip(risk, 0.0, 100.0))


def risk_level(score: float) -> str:
    if score < 30.0:
        return "LOW"
    if score < 60.0:
        return "MEDIUM"
    return "HIGH"


def load_sensor_values(csv_path: str) -> list[float]:
    if not csv_path:
        return []
    if not os.path.exists(csv_path):
        print(f"[WARN] Sensor CSV not found: {csv_path}")
        return []

    values: list[float] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames and "device_count" in reader.fieldnames:
            for row in reader:
                try:
                    values.append(float(row["device_count"]))
                except (TypeError, ValueError):
                    continue
            return values

    with open(csv_path, "r", encoding="utf-8", newline="") as file:
        reader2 = csv.reader(file)
        for row in reader2:
            if not row:
                continue
            try:
                values.append(float(row[0]))
            except ValueError:
                continue

    return values


def draw_overlay(
    frame: np.ndarray,
    density_map: np.ndarray,
    head_points: list[tuple[int, int]],
    tracks: list[TrackedObject],
    history: dict[int, deque[tuple[int, int]]],
    zones: list[ZoneMetric],
    hottest_zone: ZoneMetric,
    total_count: float,
    movement: dict,
    crowd_pressure: float,
    risk_score: float,
    alert: bool,
) -> np.ndarray:
    heatmap = DensityEstimator.to_heatmap(density_map)
    canvas = cv2.addWeighted(frame, 0.65, heatmap, 0.35, 0)

    for zone in zones:
        if zone.status == "SAFE":
            color = (60, 200, 60)
        elif zone.status == "WARNING":
            color = (0, 200, 255)
        else:
            color = (20, 20, 255)

        x1, y1, x2, y2 = zone.rect
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"{zone.zone_id} C:{zone.count} D:{zone.density:.1f}",
            (x1 + 5, y1 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    for head_x, head_y in head_points:
        cv2.circle(canvas, (head_x, head_y), 3, (0, 0, 255), -1)

    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 1)
        cv2.putText(
            canvas,
            f"ID {track.track_id}",
            (x1, max(12, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        trail = history.get(track.track_id)
        if trail and len(trail) >= 2:
            points = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [points], False, (255, 220, 0), 1)
            cv2.arrowedLine(canvas, trail[-2], trail[-1], (255, 220, 0), 1, tipLength=0.25)

    panel_h = 170
    cv2.rectangle(canvas, (0, 0), (430, panel_h), (0, 0, 0), -1)
    cv2.putText(canvas, f"People Count: {int(round(total_count))}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
    cv2.putText(canvas, f"Density: {hottest_zone.status}", (10, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
    cv2.putText(canvas, f"Location: {hottest_zone.zone_id}", (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
    cv2.putText(canvas, f"Head Points: {len(head_points)}", (10, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)

    move_label = "ABNORMAL" if movement["abnormal"] else "NORMAL"
    cv2.putText(canvas, f"Movement: {move_label}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
    cv2.putText(canvas, f"Crowd Pressure: {crowd_pressure * 100:.0f}%", (10, 131), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
    cv2.putText(canvas, f"Stampede Risk: {risk_score:.0f}% ({risk_level(risk_score)})", (10, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)

    if alert:
        h, w = canvas.shape[:2]
        cv2.rectangle(canvas, (0, h - 34), (w, h), (0, 0, 255), -1)
        cv2.putText(
            canvas,
            "ALERT SENT: Security Team | Control Room | Authorities",
            (10, h - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas


def print_report(frame_idx: int, total_count: float, hottest_zone: ZoneMetric, movement: dict, risk_score: float, alert: bool) -> None:
    move_label = "ABNORMAL" if movement["abnormal"] else "NORMAL"
    print(f"\n[Frame {frame_idx}]")
    print(f"People Count: {int(round(total_count))}")
    print(f"Density: {hottest_zone.status}")
    print(f"Location: {hottest_zone.zone_id}")
    print(f"Movement: {move_label}")
    print(f"Stampede Risk: {risk_score:.0f}%")
    if alert:
        print("ALERT SENT:")
        print("  - Security team")
        print("  - Control room")
        print("  - Authorities")


def main() -> None:
    args = parse_args()

    detector = PersonDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
        dense_mode=args.dense_mode,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        merge_iou=args.merge_iou,
        max_det=args.max_det,
        model_iou=args.model_iou,
        tile_conf_threshold=args.tile_conf,
        min_box_width=args.min_box_width,
        min_box_height=args.min_box_height,
        min_box_area_ratio=args.min_box_area_ratio,
        min_aspect_ratio=args.min_person_aspect,
        max_aspect_ratio=args.max_person_aspect,
        single_person_correction=args.single_person_correction,
        max_people=args.max_people,
    )
    density_estimator = DensityEstimator()
    tracker = SortTracker(iou_threshold=0.25, max_age=20, min_hits=max(1, args.min_track_hits))
    predictor = CrowdLSTMPredictor(sequence_len=20, train_interval=20, train_epochs=1)
    count_fusion = ScalarKalmanFusion()

    sensor_values = load_sensor_values(args.sensor_csv)

    source = parse_source(args.source)
    if isinstance(source, str) and not os.path.exists(source):
        raise FileNotFoundError(missing_source_message(args.source, source))

    if args.output:
        output_dir = os.path.dirname(os.path.abspath(args.output))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

    image_source = is_image_path(source)
    image_output = is_image_path(args.output)
    still_frame = None
    cap = None

    if image_source:
        still_frame = cv2.imread(source)
        if still_frame is None:
            raise RuntimeError(
                "OpenCV could not read the image source.\n"
                f"Source: {source}\n"
                "Verify the file is a valid image and is not locked by another app."
            )
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(
                "OpenCV could not open the video source.\n"
                f"Source: {source}\n"
                "Verify file exists, extension/codec is supported, and file is not locked by another app."
            )

    writer = None
    image_output_written = False
    zones_cache = None
    history: dict[int, deque[tuple[int, int]]] = {}
    last_seen: dict[int, int] = {}
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    frame_idx = 0
    start_time = time.time()

    while True:
        if image_source:
            if frame_idx > 0:
                break
            ok, frame = True, still_frame.copy()
        else:
            ok, frame = cap.read()

        if not ok:
            break

        frame_idx += 1
        frame, _ = preprocess_frame(frame, args.max_width, clahe)
        h, w = frame.shape[:2]

        if zones_cache is None:
            zones_cache = build_zones(w, h, args.rows, args.cols, args.meters_per_pixel)

        detections = detector.detect(frame)
        boxes = [det.bbox for det in detections]
        head_points = [head_point_from_bbox(det.bbox) for det in detections]

        density_map, density_count = density_estimator.estimate((h, w), boxes)
        visible_count = float(len(detections))
        video_count = blend_counts(visible_count, density_count)

        tracked = tracker.update(boxes)
        visible_ids = set()
        for item in tracked:
            visible_ids.add(item.track_id)
            track_path = history.setdefault(item.track_id, deque(maxlen=args.trail))
            track_path.append(head_point_from_bbox(item.bbox))
            last_seen[item.track_id] = frame_idx

        stale = [track_id for track_id, seen_frame in last_seen.items() if frame_idx - seen_frame > 120]
        for track_id in stale:
            history.pop(track_id, None)
            last_seen.pop(track_id, None)

        movement = analyze_movement(history, visible_ids, args.speed_threshold, args.min_movement_tracks)
        zone_metrics, hottest_zone = analyze_zones(
            head_points,
            zones_cache,
            safe_density=args.safe_density,
            warning_density=args.warning_density,
        )

        predictor.update(hottest_zone.density)
        predictor.train_if_ready()
        future = predictor.predict(horizon=args.predict_horizon)
        predicted_peak = max(future) if future else hottest_zone.density

        sensor_measurement = None
        if frame_idx - 1 < len(sensor_values):
            sensor_measurement = sensor_values[frame_idx - 1]

        if sensor_measurement is None:
            # Avoid undercounting in pure-vision mode: use direct fused video count.
            total_count = video_count
        else:
            total_count = count_fusion.update(video_count, sensor_measurement)

        crowd_pressure = estimate_crowd_pressure(head_points, boxes)
        zone_concentration = hottest_zone.count / max(1.0, visible_count)

        risk_score = calculate_risk(
            hottest_zone=hottest_zone,
            movement=movement,
            predicted_peak=predicted_peak,
            crowd_pressure=crowd_pressure,
            zone_concentration=zone_concentration,
            observed_count=total_count,
            min_risk_people=args.min_risk_people,
            warning_density=args.warning_density,
            speed_threshold=args.speed_threshold,
        )

        alert = (
            hottest_zone.status == "DANGER"
            or movement["abnormal"]
            or predicted_peak >= args.warning_density
            or crowd_pressure >= 0.70
            or risk_score >= 60.0
        )

        output = draw_overlay(
            frame=frame,
            density_map=density_map,
            head_points=head_points,
            tracks=tracked,
            history=history,
            zones=zone_metrics,
            hottest_zone=hottest_zone,
            total_count=total_count,
            movement=movement,
            crowd_pressure=crowd_pressure,
            risk_score=risk_score,
            alert=alert,
        )

        if image_output and args.output:
            if not image_output_written:
                if not cv2.imwrite(args.output, output):
                    raise RuntimeError(f"Could not write output image: {args.output}")
                image_output_written = True
        elif writer is None and args.output:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else 20.0
            fps = fps if fps and fps > 0 else 20.0
            writer = cv2.VideoWriter(args.output, fourcc, fps, (output.shape[1], output.shape[0]))
            if not writer.isOpened():
                raise RuntimeError(f"Could not open output writer: {args.output}")

        if writer is not None:
            writer.write(output)

        if frame_idx % args.log_interval == 0:
            print_report(frame_idx, total_count, hottest_zone, movement, risk_score, alert)

        if not args.no_display:
            try:
                cv2.imshow("Crowd Monitoring and Stampede Risk", output)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as exc:
                raise RuntimeError("OpenCV display failed. Re-run with --no-display in headless environments.") from exc
            if key == ord("q"):
                break

        if image_source or image_output or (args.max_frames and frame_idx >= args.max_frames):
            break

    if frame_idx == 0:
        raise RuntimeError(f"No frames were processed from source: {source}")

    elapsed = max(1e-6, time.time() - start_time)
    fps_avg = frame_idx / elapsed
    print(f"\nProcessed {frame_idx} frames at {fps_avg:.2f} FPS")

    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
