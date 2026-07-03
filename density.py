import cv2
import numpy as np


class DensityEstimator:
    """
    CSRNet-inspired approximation.
    Builds a smooth density map from detections and estimates hidden people
    using head-point compression (proxy for heavy occlusion).
    """

    def __init__(
        self,
        sigma: float = 18.0,
        compression_radius: float = 40.0,
        occlusion_gain: float = 0.65,
    ) -> None:
        self.sigma = sigma
        self.compression_radius = compression_radius
        self.occlusion_gain = occlusion_gain

    def estimate(
        self,
        frame_shape: tuple[int, int],
        boxes: list[tuple[int, int, int, int]],
    ) -> tuple[np.ndarray, float]:
        height, width = frame_shape
        density_base = np.zeros((height, width), dtype=np.float32)

        if not boxes:
            return density_base, 0.0

        head_points = []
        for x1, y1, x2, y2 in boxes:
            cx = int((x1 + x2) / 2)
            h = max(1, y2 - y1)
            cy = int(y1 + 0.16 * h)
            cx = int(np.clip(cx, 0, width - 1))
            cy = int(np.clip(cy, 0, height - 1))
            head_points.append((cx, cy))
            density_base[cy, cx] += 1.0

        density_map = cv2.GaussianBlur(density_base, (0, 0), self.sigma)

        raw_sum = float(density_map.sum())
        if raw_sum > 0:
            density_map *= len(head_points) / raw_sum

        visible_count = float(len(head_points))
        compression = self._compression_score(head_points)
        estimated_count = visible_count * (1.0 + self.occlusion_gain * compression)
        return density_map, estimated_count

    @staticmethod
    def to_heatmap(density_map: np.ndarray) -> np.ndarray:
        if density_map.size == 0:
            return density_map

        max_value = float(density_map.max())
        if max_value <= 0:
            normalized = np.zeros_like(density_map, dtype=np.uint8)
        else:
            normalized = np.clip((density_map / max_value) * 255.0, 0, 255).astype(np.uint8)

        return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

    def _compression_score(self, head_points: list[tuple[int, int]]) -> float:
        if len(head_points) < 2:
            return 0.0

        points = np.array(head_points, dtype=np.float32)
        diff = points[:, None, :] - points[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dists, np.inf)

        nearest = np.min(dists, axis=1)
        dense_ratio = np.clip((self.compression_radius - nearest) / self.compression_radius, 0.0, 1.0)
        return float(dense_ratio.mean())
