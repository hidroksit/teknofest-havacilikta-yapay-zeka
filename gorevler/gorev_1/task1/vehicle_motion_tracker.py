from __future__ import annotations

import logging
import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np
import supervision as sv


@dataclass(frozen=True)
class MotionResult:
    """Movement result for one input vehicle detection."""

    track_id: Optional[int]
    moving: bool
    score: Optional[float]
    homography_ok: bool


@dataclass(frozen=True)
class _HomographyResult:
    matrix: np.ndarray
    quality_ok: bool
    inlier_ratio: float
    median_error: float


class VehicleMotionTracker:
    """
    ByteTrack + camera-motion compensation for vehicle movement classification.

    The class does not run an object detector. It consumes the final, merged vehicle
    detections produced by the team's detector/SAHI/NMS pipeline. Results are returned
    in the same order as ``vehicle_boxes``.

    Important:
      * Call once per sequential frame.
      * Use the same instance throughout one session.
      * Pass all vehicle and person boxes to ``dynamic_mask_boxes`` so they are excluded
        from homography feature extraction.
      * ``move_on_threshold`` and ``move_off_threshold`` must be calibrated with labelled
        validation sequences before the scored session.
    """

    def __init__(
        self,
        *,
        fps: float = 7.5,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.80,
        homography_max_dimension: int = 960,
        homography_max_features: int = 3000,
        lowe_ratio: float = 0.75,
        ransac_threshold: float = 3.0,
        mask_margin_ratio: float = 0.12,
        minimum_mask_margin: int = 10,
        motion_window: int = 7,
        minimum_motion_samples: int = 4,
        move_on_threshold: float = 0.08,
        move_off_threshold: float = 0.05,
        fast_move_threshold: float = 0.12,
        stale_track_frames: int = 60,
    ) -> None:
        if move_off_threshold > move_on_threshold:
            raise ValueError("move_off_threshold must be <= move_on_threshold")
        if motion_window < 1:
            raise ValueError("motion_window must be positive")

        self.fps = float(fps)
        self.homography_max_dimension = int(homography_max_dimension)
        self.homography_max_features = int(homography_max_features)
        self.lowe_ratio = float(lowe_ratio)
        self.ransac_threshold = float(ransac_threshold)
        self.mask_margin_ratio = float(mask_margin_ratio)
        self.minimum_mask_margin = int(minimum_mask_margin)
        self.motion_window = int(motion_window)
        self.minimum_motion_samples = int(minimum_motion_samples)
        self.move_on_threshold = float(move_on_threshold)
        self.move_off_threshold = float(move_off_threshold)
        self.fast_move_threshold = float(fast_move_threshold)
        self.stale_track_frames = int(stale_track_frames)

        self._tracker_init_kwargs = {
            "track_activation_threshold": float(track_activation_threshold),
            "lost_track_buffer": int(lost_track_buffer),
            "minimum_matching_threshold": float(minimum_matching_threshold),
            "frame_rate": self.fps,
            "minimum_consecutive_frames": 1,
        }
        self._tracker = sv.ByteTrack(**self._tracker_init_kwargs)

        if hasattr(cv2, "SIFT_create"):
            self._feature_method = "SIFT"
            self._feature_detector = cv2.SIFT_create(
                nfeatures=self.homography_max_features,
                contrastThreshold=0.02,
                edgeThreshold=15,
            )
        else:
            self._feature_method = "ORB"
            self._feature_detector = cv2.ORB_create(
                nfeatures=self.homography_max_features,
                scaleFactor=1.2,
                nlevels=8,
                fastThreshold=10,
            )

        self._session_id: Optional[str] = None
        self._last_frame_key: Optional[str] = None
        self._last_frame_number: Optional[int] = None
        self._cached_results: list[MotionResult] = []
        self._frame_counter = 0

        self._previous_features: Optional[dict] = None
        self._previous_tracks: dict[int, dict] = {}
        self._motion_history: dict[int, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.motion_window)
        )
        self._moving_state: dict[int, bool] = {}
        self._last_seen: dict[int, int] = {}

    def reset(self, session_id: Optional[str] = None) -> None:
        """Clear all temporal state. Call at the beginning of a new session."""

        if hasattr(self._tracker, "reset"):
            self._tracker.reset()
        else:  # Defensive fallback for wrapper changes.
            self._tracker = sv.ByteTrack(**self._tracker_init_kwargs)

        self._session_id = session_id
        self._last_frame_key = None
        self._last_frame_number = None
        self._cached_results = []
        self._frame_counter = 0
        self._previous_features = None
        self._previous_tracks.clear()
        self._motion_history.clear()
        self._moving_state.clear()
        self._last_seen.clear()

    def update(
        self,
        *,
        frame_bgr: np.ndarray,
        vehicle_boxes: Sequence[Sequence[float]] | np.ndarray,
        vehicle_confidences: Sequence[float] | np.ndarray,
        dynamic_mask_boxes: Sequence[Sequence[float]] | np.ndarray,
        session_id: str,
        frame_key: str,
    ) -> list[MotionResult]:
        """
        Process one sequential frame.

        Args:
            frame_bgr: Original-resolution BGR image.
            vehicle_boxes: Final vehicle boxes in ``xyxy`` pixel coordinates.
            vehicle_confidences: Confidence for each vehicle box.
            dynamic_mask_boxes: All vehicle + person boxes, used only to mask moving
                regions during homography estimation.
            session_id: Session/video identifier, e.g. ``prediction.video_name``.
            frame_key: Unique frame identifier, e.g. ``prediction.image_url``.

        Returns:
            ``MotionResult`` list in the same order as ``vehicle_boxes``.
        """

        if frame_bgr is None or frame_bgr.ndim != 3:
            raise ValueError("frame_bgr must be a valid BGR image")

        boxes = self._as_boxes(vehicle_boxes)
        confidences = np.asarray(vehicle_confidences, dtype=np.float32).reshape(-1)
        mask_boxes = self._as_boxes(dynamic_mask_boxes)

        if len(boxes) != len(confidences):
            raise ValueError("vehicle_boxes and vehicle_confidences lengths differ")

        session_id = str(session_id)
        frame_key = str(frame_key)

        if self._session_id != session_id:
            self.reset(session_id=session_id)

        # The official client can receive the same frame again after a rejected submit.
        # Returning the cached result prevents advancing ByteTrack twice on one image.
        if self._last_frame_key == frame_key:
            if len(self._cached_results) != len(boxes):
                logging.warning(
                    "Duplicate frame %s arrived with a different detection count; "
                    "returning conservative fixed states without advancing tracker.",
                    frame_key,
                )
                return [
                    MotionResult(None, False, None, False) for _ in range(len(boxes))
                ]
            return list(self._cached_results)

        frame_number = self._extract_frame_number(frame_key)
        if (
            frame_number is not None
            and self._last_frame_number is not None
            and frame_number != self._last_frame_number + 1
        ):
            logging.warning(
                "Non-consecutive frame sequence (%s -> %s); resetting temporal state.",
                self._last_frame_number,
                frame_number,
            )
            self.reset(session_id=session_id)

        current_features = self._compute_features(frame_bgr, mask_boxes)
        if self._previous_features is None:
            homography = self._failed_homography()
        else:
            homography = self._estimate_homography(
                self._previous_features, current_features
            )

        tracked_boxes, tracked_ids = self._update_bytetrack(boxes, confidences)
        input_track_ids = self._match_tracks_to_inputs(
            input_boxes=boxes,
            tracked_boxes=tracked_boxes,
            tracked_ids=tracked_ids,
        )

        self._frame_counter += 1
        current_tracks: dict[int, dict] = {}
        results: list[MotionResult] = []

        for box, track_id in zip(boxes, input_track_ids):
            if track_id is None:
                results.append(
                    MotionResult(
                        track_id=None,
                        moving=False,
                        score=None,
                        homography_ok=homography.quality_ok,
                    )
                )
                continue

            center, diagonal = self._center_and_diagonal(box)
            current_tracks[track_id] = {
                "center": center,
                "diagonal": diagonal,
            }
            self._last_seen[track_id] = self._frame_counter

            latest_score: Optional[float] = None
            if track_id in self._previous_tracks and homography.quality_ok:
                previous_track = self._previous_tracks[track_id]
                expected_center = self._transform_point(
                    homography.matrix, previous_track["center"]
                )
                residual_pixels = float(np.linalg.norm(center - expected_center))
                normalizer = max(
                    (previous_track["diagonal"] + diagonal) / 2.0,
                    1.0,
                )
                latest_score = residual_pixels / normalizer
                if math.isfinite(latest_score):
                    self._motion_history[track_id].append(latest_score)

            moving, score = self._classify_track(track_id, latest_score)
            results.append(
                MotionResult(
                    track_id=track_id,
                    moving=moving,
                    score=score,
                    homography_ok=homography.quality_ok,
                )
            )

        self._purge_stale_tracks()
        self._previous_features = current_features
        self._previous_tracks = current_tracks
        self._last_frame_key = frame_key
        self._last_frame_number = frame_number
        self._cached_results = list(results)
        return results

    @staticmethod
    def _as_boxes(boxes: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        array = np.asarray(boxes, dtype=np.float32)
        if array.size == 0:
            return np.empty((0, 4), dtype=np.float32)
        array = array.reshape(-1, 4)
        valid = np.all(np.isfinite(array), axis=1)
        valid &= array[:, 2] > array[:, 0]
        valid &= array[:, 3] > array[:, 1]
        if not np.all(valid):
            raise ValueError("Invalid xyxy box supplied to VehicleMotionTracker")
        return array

    @staticmethod
    def _extract_frame_number(frame_key: str) -> Optional[int]:
        name = frame_key.rsplit("/", 1)[-1]
        match = re.search(r"(\d+)(?=\.[^.]+$|$)", name)
        return int(match.group(1)) if match else None

    def _update_bytetrack(
        self, boxes: np.ndarray, confidences: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        detections = sv.Detections(
            xyxy=boxes,
            confidence=confidences,
            class_id=np.zeros(len(boxes), dtype=int),
        )
        tracked = self._tracker.update_with_detections(detections)
        if len(tracked) == 0 or tracked.tracker_id is None:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=int),
            )
        return (
            np.asarray(tracked.xyxy, dtype=np.float32).reshape(-1, 4),
            np.asarray(tracked.tracker_id, dtype=int).reshape(-1),
        )

    @staticmethod
    def _match_tracks_to_inputs(
        *,
        input_boxes: np.ndarray,
        tracked_boxes: np.ndarray,
        tracked_ids: np.ndarray,
        minimum_iou: float = 0.10,
    ) -> list[Optional[int]]:
        assignments: list[Optional[int]] = [None] * len(input_boxes)
        if len(input_boxes) == 0 or len(tracked_boxes) == 0:
            return assignments

        candidates: list[tuple[float, int, int]] = []
        for input_index, input_box in enumerate(input_boxes):
            for tracked_index, tracked_box in enumerate(tracked_boxes):
                iou = VehicleMotionTracker._iou(input_box, tracked_box)
                if iou >= minimum_iou:
                    candidates.append((iou, input_index, tracked_index))

        used_inputs: set[int] = set()
        used_tracks: set[int] = set()
        for _, input_index, tracked_index in sorted(candidates, reverse=True):
            if input_index in used_inputs or tracked_index in used_tracks:
                continue
            assignments[input_index] = int(tracked_ids[tracked_index])
            used_inputs.add(input_index)
            used_tracks.add(tracked_index)
        return assignments

    def _classify_track(
        self, track_id: int, latest_score: Optional[float]
    ) -> tuple[bool, Optional[float]]:
        history = self._motion_history[track_id]
        score = float(np.median(history)) if history else None
        previous_state = self._moving_state.get(track_id, False)

        # A strong single-frame residual gives a faster start for a newly moving track.
        if (
            len(history) < self.minimum_motion_samples
            and latest_score is not None
            and latest_score >= self.fast_move_threshold
        ):
            moving = True
        elif len(history) < self.minimum_motion_samples:
            moving = previous_state
        elif previous_state:
            moving = bool(score is not None and score > self.move_off_threshold)
        else:
            moving = bool(score is not None and score >= self.move_on_threshold)

        self._moving_state[track_id] = moving
        return moving, score

    def _purge_stale_tracks(self) -> None:
        stale_ids = [
            track_id
            for track_id, last_seen in self._last_seen.items()
            if self._frame_counter - last_seen > self.stale_track_frames
        ]
        for track_id in stale_ids:
            self._last_seen.pop(track_id, None)
            self._motion_history.pop(track_id, None)
            self._moving_state.pop(track_id, None)

    def _compute_features(self, frame_bgr: np.ndarray, mask_boxes: np.ndarray) -> dict:
        height, width = frame_bgr.shape[:2]
        scale = min(1.0, self.homography_max_dimension / max(width, height))
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized = cv2.resize(
            frame_bgr,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA,
        )
        mask = np.full((resized_height, resized_width), 255, dtype=np.uint8)

        for box in mask_boxes:
            x1, y1, x2, y2 = (float(value) * scale for value in box)
            box_width = max(1.0, x2 - x1)
            box_height = max(1.0, y2 - y1)
            margin_x = max(
                self.minimum_mask_margin,
                int(round(box_width * self.mask_margin_ratio)),
            )
            margin_y = max(
                self.minimum_mask_margin,
                int(round(box_height * self.mask_margin_ratio)),
            )
            mx1 = max(0, int(math.floor(x1)) - margin_x)
            my1 = max(0, int(math.floor(y1)) - margin_y)
            mx2 = min(resized_width - 1, int(math.ceil(x2)) + margin_x)
            my2 = min(resized_height - 1, int(math.ceil(y2)) + margin_y)
            cv2.rectangle(mask, (mx1, my1), (mx2, my2), 0, thickness=-1)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self._feature_detector.detectAndCompute(gray, mask)
        scale_matrix = np.array(
            [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return {
            "keypoints": keypoints,
            "descriptors": descriptors,
            "scale_matrix": scale_matrix,
            "width": resized_width,
            "height": resized_height,
        }

    def _estimate_homography(self, previous: dict, current: dict) -> _HomographyResult:
        descriptors_1 = previous["descriptors"]
        descriptors_2 = current["descriptors"]
        if (
            descriptors_1 is None
            or descriptors_2 is None
            or len(descriptors_1) < 4
            or len(descriptors_2) < 4
        ):
            return self._failed_homography()

        if self._feature_method == "SIFT":
            matcher = cv2.FlannBasedMatcher(
                {"algorithm": 1, "trees": 5}, {"checks": 60}
            )
        else:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        raw_matches = matcher.knnMatch(descriptors_1, descriptors_2, k=2)
        good_matches = []
        for pair in raw_matches:
            if len(pair) < 2:
                continue
            best, second = pair
            ratio = self.lowe_ratio if self._feature_method == "SIFT" else 0.80
            if best.distance < ratio * second.distance:
                good_matches.append(best)
        good_matches = sorted(good_matches, key=lambda item: item.distance)[:3000]
        if len(good_matches) < 4:
            return self._failed_homography()

        source_points = np.float32(
            [previous["keypoints"][match.queryIdx].pt for match in good_matches]
        ).reshape(-1, 1, 2)
        destination_points = np.float32(
            [current["keypoints"][match.trainIdx].pt for match in good_matches]
        ).reshape(-1, 1, 2)

        matrix_small, inlier_mask = cv2.findHomography(
            source_points,
            destination_points,
            cv2.RANSAC,
            self.ransac_threshold,
        )
        if matrix_small is None or inlier_mask is None:
            return self._failed_homography()

        inliers = inlier_mask.ravel().astype(bool)
        projected = cv2.perspectiveTransform(source_points, matrix_small)
        errors = np.linalg.norm(
            projected.reshape(-1, 2) - destination_points.reshape(-1, 2), axis=1
        )
        inlier_errors = errors[inliers]
        inlier_count = int(inliers.sum())
        inlier_ratio = inlier_count / max(len(good_matches), 1)
        median_error = (
            float(np.median(inlier_errors)) if len(inlier_errors) else float("inf")
        )

        width = current["width"]
        height = current["height"]
        corners = np.float32(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        ).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners, matrix_small).reshape(-1, 2)
        area_ratio = abs(cv2.contourArea(warped_corners.astype(np.float32))) / max(
            float(width * height), 1.0
        )
        convex = bool(cv2.isContourConvex(warped_corners.astype(np.int32)))

        matrix_full = (
            np.linalg.inv(current["scale_matrix"])
            @ matrix_small
            @ previous["scale_matrix"]
        )
        if abs(matrix_full[2, 2]) > 1e-12:
            matrix_full /= matrix_full[2, 2]

        quality_ok = bool(
            inlier_count >= 25
            and inlier_ratio >= 0.20
            and median_error <= 3.5
            and 0.40 <= area_ratio <= 2.50
            and convex
        )
        return _HomographyResult(
            matrix=matrix_full,
            quality_ok=quality_ok,
            inlier_ratio=float(inlier_ratio),
            median_error=float(median_error),
        )

    @staticmethod
    def _failed_homography() -> _HomographyResult:
        return _HomographyResult(
            matrix=np.eye(3, dtype=np.float64),
            quality_ok=False,
            inlier_ratio=0.0,
            median_error=float("inf"),
        )

    @staticmethod
    def _center_and_diagonal(box: np.ndarray) -> tuple[np.ndarray, float]:
        x1, y1, x2, y2 = map(float, box)
        center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
        diagonal = math.hypot(max(1.0, x2 - x1), max(1.0, y2 - y1))
        return center, diagonal

    @staticmethod
    def _transform_point(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
        point_array = np.array([[[point[0], point[1]]]], dtype=np.float32)
        return cv2.perspectiveTransform(point_array, matrix)[0, 0]

    @staticmethod
    def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        ix1 = max(float(box_a[0]), float(box_b[0]))
        iy1 = max(float(box_a[1]), float(box_b[1]))
        ix2 = min(float(box_a[2]), float(box_b[2]))
        iy2 = min(float(box_a[3]), float(box_b[3]))
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, float(box_a[2] - box_a[0])) * max(
            0.0, float(box_a[3] - box_a[1])
        )
        area_b = max(0.0, float(box_b[2] - box_b[0])) * max(
            0.0, float(box_b[3] - box_b[1])
        )
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0
