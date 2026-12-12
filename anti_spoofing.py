"""
anti_spoofing.py - Multi-Layer Silent Face Anti-Spoofing Engine
Combines Dual MiniFASNet Deep Learning Models (V2 & V1SE) with
2D-FFT Moire Frequency Screen Analysis and Fast-Transition Temporal Smoothing.
"""

import threading
import time
from collections import deque

import cv2
import numpy as np
from scipy.special import softmax
from uniface import MiniFASNet
from uniface.constants import MiniFASNetWeights


def _bbox_iou(box1, box2) -> float:
    """Computes Intersection over Union between two [x1, y1, x2, y2] boxes."""
    if box1 is None or box2 is None:
        return 0.0
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(1.0, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(1.0, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


class AntiSpoofResult:
    def __init__(self, is_real: bool, real_score: float, spoof_type: str, confidence: float, details: dict):
        self.is_real = is_real
        self.real_score = real_score          # 0.0 to 1.0 (Probability of being a real person)
        self.spoof_type = spoof_type          # 'REAL PERSON', 'PHOTO / PRINT ATTACK', 'SCREEN / VIDEO REPLAY'
        self.confidence = confidence          # Confidence of current classification
        self.details = details                # Breakdown of model probabilities and texture analysis

    def __repr__(self):
        status = "REAL" if self.is_real else "SPOOF"
        return f"<AntiSpoofResult status={status} type='{self.spoof_type}' score={self.real_score:.3f} conf={self.confidence:.3f}>"


class FaceTrackerHistory:
    """
    Maintains responsive temporal liveness score history for a tracked face.
    Resets immediately on subject switches (low IoU or time gap) or sustained
    state flips, while absorbing single-frame lighting/pose dips.
    """
    def __init__(self, max_history=5, alpha=0.45, real_threshold=0.42):
        self.history = deque(maxlen=max_history)
        self.smoothed_score = None
        self.alpha = alpha
        self.real_threshold = real_threshold
        self.last_bbox = None
        self.last_seen = 0.0
        self.frames_seen = 0
        self._opposing_streak = 0

    def update(self, real_score: float, bbox) -> float:
        now = time.time()
        bbox_list = [float(v) for v in bbox]

        should_reset = False
        if self.smoothed_score is None:
            should_reset = True
        elif (now - self.last_seen) > 1.2:
            # Subject disappeared for >1.2 seconds -> reset immediately
            should_reset = True
        elif _bbox_iou(bbox_list, self.last_bbox) < 0.35:
            # Face moved/switched (e.g., phone pulled away or put in front) -> reset
            should_reset = True
        else:
            prev_is_real = self.smoothed_score >= self.real_threshold
            curr_is_real = real_score >= self.real_threshold
            if prev_is_real != curr_is_real and abs(real_score - self.smoothed_score) >= 0.22:
                # Snap immediately on strong spoof drop (e.g. phone held up), else require 2 frames
                if not curr_is_real and real_score <= 0.15 and abs(real_score - self.smoothed_score) >= 0.45:
                    should_reset = True
                else:
                    self._opposing_streak += 1
                    if self._opposing_streak >= 2:
                        should_reset = True
            else:
                self._opposing_streak = 0

        if should_reset:
            self.history.clear()
            self.smoothed_score = real_score
            self._opposing_streak = 0
        else:
            self.smoothed_score = self.alpha * real_score + (1.0 - self.alpha) * self.smoothed_score

        self.history.append(real_score)
        self.last_bbox = bbox_list
        self.last_seen = now
        self.frames_seen += 1
        return self.smoothed_score


class AntiSpoofingEngine:
    def __init__(self, real_threshold: float = 0.42, use_cpu: bool = True):
        """
        Initializes the Anti-Spoofing engine.
        Args:
            real_threshold: Threshold probability for Real vs Spoof (default: 0.42)
            use_cpu: Use CPUExecutionProvider for stability
        """
        self.real_threshold = real_threshold
        providers = ['CPUExecutionProvider'] if use_cpu else None

        print("[AntiSpoof] Loading MiniFASNet V2 (Global Context Model)...")
        self.model_v2 = MiniFASNet(model_name=MiniFASNetWeights.V2, providers=providers)

        print("[AntiSpoof] Loading MiniFASNet V1SE (Micro-Texture Model)...")
        self.model_v1se = MiniFASNet(model_name=MiniFASNetWeights.V1SE, providers=providers)

        self._lock = threading.RLock()
        self.trackers = {}  # face_id -> FaceTrackerHistory
        self.next_face_id = 0
        print("[AntiSpoof] Dual Anti-Spoofing Engine successfully loaded!")

    def reset_trackers(self):
        """Clears all active face tracking histories."""
        with self._lock:
            self.trackers.clear()

    def match_face_id(self, bbox: list | np.ndarray) -> int:
        """Assigns a stable face_id based on bbox IoU so multi-face frames don't swap trackers."""
        bbox_list = [float(v) for v in bbox]
        now = time.time()
        with self._lock:
            best_id = None
            best_iou = 0.30
            for fid, tr in list(self.trackers.items()):
                if (now - tr.last_seen) > 1.5:
                    del self.trackers[fid]
                    continue
                iou = _bbox_iou(bbox_list, tr.last_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_id = fid
            if best_id is None:
                best_id = self.next_face_id
                self.next_face_id += 1
            return best_id

    def _analyze_screen_moire(self, face_crop: np.ndarray) -> tuple[float, bool]:
        """
        Analyzes 2D FFT Frequency spectrum with a Hann window to detect sharp periodic
        moire spikes typical of LCD/OLED mobile screens and computer monitors.
        """
        try:
            if face_crop.shape[0] < 32 or face_crop.shape[1] < 32:
                return 0.0, False

            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (128, 128)).astype(np.float32)
            resized -= resized.mean()
            std = float(resized.std())
            if std < 5.0:
                return 0.0, False
            resized /= std

            # Apply 2D Hann window to suppress rectangular crop boundary spectral leakage
            win = np.outer(np.hanning(128), np.hanning(128)).astype(np.float32)
            fshift = np.fft.fftshift(np.fft.fft2(resized * win))
            magnitude = np.abs(fshift)

            center_y, center_x = 64, 64
            y, x = np.ogrid[:128, :128]
            dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)

            # Exclude 0/90-degree axes and examine mid/high-frequency ring for periodic LCD spikes
            not_axis = (np.abs(x - center_x) > 4) & (np.abs(y - center_y) > 4)
            ring_mask = (dist_from_center >= 22) & (dist_from_center < 58) & not_axis

            ring_vals = magnitude[ring_mask]
            mean_val = float(np.mean(ring_vals)) + 1e-6
            top_peaks = float(np.mean(np.sort(ring_vals)[-10:]))
            spike_ratio = top_peaks / mean_val

            has_screen_moire = spike_ratio > 10.5
            return spike_ratio, has_screen_moire
        except Exception:
            return 0.0, False

    def _extract_centered_crop(self, image: np.ndarray, bbox: list | np.ndarray, scale: float, target_size: tuple[int, int]) -> np.ndarray:
        """
        Crops the scaled face region centered on the face bbox using replicate border padding
        so faces near frame edges remain centered in the 80x80 input without aspect distortion.
        """
        src_h, src_w = image.shape[:2]
        x1, y1, x2, y2 = bbox[:4]
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        half_w = (bw * scale) / 2.0
        half_h = (bh * scale) / 2.0

        req_x1 = int(round(cx - half_w))
        req_y1 = int(round(cy - half_h))
        req_x2 = int(round(cx + half_w))
        req_y2 = int(round(cy + half_h))

        # Slice clamped ROI first, then replicate-pad only out-of-bounds margins
        roi_x1 = max(0, req_x1)
        roi_y1 = max(0, req_y1)
        roi_x2 = min(src_w, req_x2 + 1)
        roi_y2 = min(src_h, req_y2 + 1)

        pad_left = max(0, -req_x1)
        pad_top = max(0, -req_y1)
        pad_right = max(0, (req_x2 + 1) - src_w)
        pad_bottom = max(0, (req_y2 + 1) - src_h)

        roi = image[roi_y1:roi_y2, roi_x1:roi_x2]
        if pad_left or pad_top or pad_right or pad_bottom:
            roi = cv2.copyMakeBorder(
                roi, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
            )

        return cv2.resize(roi, target_size)

    def _get_model_probs(self, model: MiniFASNet, image: np.ndarray, bbox: list | np.ndarray, scale: float | None = None) -> np.ndarray:
        """Runs centered-crop + horizontal-flip TTA inference and returns [p_print, p_real, p_screen]."""
        use_scale = model.scale if scale is None else scale
        crop = self._extract_centered_crop(image, bbox, use_scale, model.input_size)
        crop_flip = cv2.flip(crop, 1)

        t_orig = np.transpose(crop.astype(np.float32), (2, 0, 1))
        t_flip = np.transpose(crop_flip.astype(np.float32), (2, 0, 1))
        batch = np.stack([t_orig, t_flip], axis=0)

        outputs = model.session.run([model.output_name], {model.input_name: batch})[0]
        probs = softmax(outputs, axis=1)
        return 0.5 * (probs[0] + probs[1])

    def check_liveness(self, frame: np.ndarray, bbox: list | np.ndarray, face_id: int = None) -> AntiSpoofResult:
        """
        Performs multi-layer anti-spoofing check on the detected face region.
        Args:
            frame: Input video frame (BGR)
            bbox: Bounding box [x1, y1, x2, y2]
            face_id: Optional tracking ID for temporal smoothing
        Returns:
            AntiSpoofResult object
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w - 1, x2)
        y2 = min(h - 1, y2)

        bw, bh = x2 - x1, y2 - y1
        if bw < 20 or bh < 20:
            return AntiSpoofResult(
                is_real=False,
                real_score=0.0,
                spoof_type="SPOOF (Too Small / Low Quality)",
                confidence=1.0,
                details={}
            )

        # 1. Run Model V2 (Global context)
        probs_v2 = self._get_model_probs(self.model_v2, frame, [x1, y1, x2, y2])
        # 2. Run Model V1SE (Micro-texture)
        probs_v1 = self._get_model_probs(self.model_v1se, frame, [x1, y1, x2, y2])

        # 3. Weighted ensemble of probabilities (favor V1SE micro-texture to reduce background bias)
        # Index 0: Print / Photo attack
        # Index 1: Real living person
        # Index 2: Screen replay / Video replay attack
        ensemble_probs = (probs_v2 * 0.35) + (probs_v1 * 0.65)
        raw_real_score = float(ensemble_probs[1])
        p_print = float(ensemble_probs[0])
        p_screen = float(ensemble_probs[2])

        # 3b. Wide device-context check for smaller faces (e.g. full/half-body photo on a phone screen)
        # where default 2.7x/4.0x crop stays inside the phone display and misses the phone bezel/hand.
        wide_real_score = raw_real_score
        min_dim = min(bw, bh)
        if bh < 105 or bw < 90:
            w_scale_v2 = min(7.5, max(self.model_v2.scale, 300.0 / max(1, min_dim)))
            w_scale_v1 = min(9.0, max(self.model_v1se.scale, 360.0 / max(1, min_dim)))
            wide_v2 = self._get_model_probs(self.model_v2, frame, [x1, y1, x2, y2], scale=w_scale_v2)
            wide_v1 = self._get_model_probs(self.model_v1se, frame, [x1, y1, x2, y2], scale=w_scale_v1)
            wide_ens = (wide_v2 * 0.45) + (wide_v1 * 0.55)
            wide_real_score = float(wide_ens[1])
            if wide_real_score < raw_real_score:
                raw_real_score = wide_real_score
                p_print = max(p_print, float(wide_ens[0]))
                p_screen = max(p_screen, float(wide_ens[2]))

        # 4. Check 2D FFT Screen Moire on face crop
        face_crop = frame[y1:y2, x1:x2]
        moire_ratio, has_screen_moire = self._analyze_screen_moire(face_crop)

        adjusted_real_score = raw_real_score
        if has_screen_moire:
            adjusted_real_score *= 0.80
            p_screen = max(p_screen, 0.60)

        # 5. Fast-transition temporal smoothing (zero 4-second lag)
        if face_id is not None:
            with self._lock:
                if face_id not in self.trackers:
                    self.trackers[face_id] = FaceTrackerHistory(real_threshold=self.real_threshold)
                smoothed_score = self.trackers[face_id].update(adjusted_real_score, [x1, y1, x2, y2])
        else:
            smoothed_score = adjusted_real_score

        # 6. Classification Decision
        is_real = smoothed_score >= self.real_threshold

        if is_real:
            spoof_type = "REAL PERSON"
            confidence = smoothed_score
        else:
            if p_screen > p_print or has_screen_moire:
                spoof_type = "SPOOF (Screen / Video Replay)"
                confidence = max(p_screen, 1.0 - smoothed_score)
            else:
                spoof_type = "SPOOF (Photo / Print Attack)"
                confidence = max(p_print, 1.0 - smoothed_score)

        details = {
            "p_print": p_print,
            "p_real": smoothed_score,
            "p_screen": p_screen,
            "raw_real": raw_real_score,
            "v2_probs": probs_v2.tolist(),
            "v1_probs": probs_v1.tolist(),
            "moire_ratio": moire_ratio,
            "has_moire": has_screen_moire
        }

        return AntiSpoofResult(
            is_real=is_real,
            real_score=smoothed_score,
            spoof_type=spoof_type,
            confidence=confidence,
            details=details
        )
