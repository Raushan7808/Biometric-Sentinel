"""
main.py - Real-Time AI Face Recognition with Anti-Spoofing
Live webcam application detecting Real faces vs Photo/Screen Spoofs in real time.
"""

import sys
import time
import datetime
import cv2
import numpy as np
import tkinter as tk
from tkinter import simpledialog

from pathlib import Path
from anti_spoofing import AntiSpoofingEngine
from email_notifier import AdminEmailNotifier
from face_recognizer import FaceRecognizerEngine, FaceMatchResult
from gui_utils import (
    UITheme,
    draw_top_hud,
    draw_bottom_hud,
    draw_face_annotations,
    draw_badge
)


def calculate_iou(box1, box2):
    """Calculates Intersection over Union between two bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(1, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(1, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


class RealTimeAntiSpoofApp:
    def __init__(self, camera_index: int = 0):
        print("=" * 65)
        print("  AI Face Recognition with Anti-Spoofing System")
        print("=" * 65)

        # 1. Initialize Engines
        base_dir = Path(__file__).resolve().parent
        self.spoof_engine = AntiSpoofingEngine(real_threshold=0.42, use_cpu=True)
        self.recognizer_engine = FaceRecognizerEngine(db_dir=str(base_dir / "faces_db"), recognition_threshold=0.45, use_cpu=True)
        self.email_notifier = AdminEmailNotifier(base_dir, recognizer_engine=self.recognizer_engine)

        self.camera_index = camera_index
        self.tracked_faces = {}  # face_id: last_bbox
        self.next_face_id = 0
        self.show_debug = False

        # Status notification banner (message, expiry_time, color)
        self.status_notification = None

    def _match_or_assign_face_id(self, bbox: list) -> int:
        """Matches a detected bounding box to an existing face track or creates a new one."""
        best_id = None
        best_iou = 0.30  # Minimum IoU to consider same track

        for face_id, last_box in self.tracked_faces.items():
            iou = calculate_iou(bbox, last_box)
            if iou > best_iou:
                best_iou = iou
                best_id = face_id

        if best_id is None:
            best_id = self.next_face_id
            self.next_face_id += 1

        self.tracked_faces[best_id] = bbox
        return best_id

    def set_notification(self, text: str, duration_sec: float = 3.0, color: tuple = UITheme.COLOR_REAL):
        self.status_notification = {
            "text": text,
            "expiry": time.time() + duration_sec,
            "color": color
        }

    def prompt_register_face(self, current_frame: np.ndarray, detected_faces: list):
        """Opens dialog to register a live real face into the database."""
        if not detected_faces:
            self.set_notification("ERROR: No face detected to register!", 3.0, UITheme.COLOR_SPOOF)
            return

        # Pick primary face (largest area)
        primary_face = max(detected_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

        # Verify liveness before permitting registration
        liveness_check = self.spoof_engine.check_liveness(current_frame, primary_face.bbox)
        if not liveness_check.is_real:
            self.set_notification(f"BLOCKED: Cannot register SPOOF ({liveness_check.spoof_type})!", 4.0, UITheme.COLOR_SPOOF)
            return

        # Open Tkinter popup dialog for Name + Roll No.
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        name = simpledialog.askstring("Register Face", "Enter Person's Name:", parent=root)
        roll_no = ""
        if name and name.strip():
            roll_no = simpledialog.askstring("Register Face", "Enter Roll No. (optional):", parent=root) or ""
        root.destroy()

        if name and name.strip():
            name = name.strip()
            success = self.recognizer_engine.register_face(
                name, current_frame, primary_face.landmarks, roll_no=roll_no.strip()
            )
            if success:
                self.set_notification(f"SUCCESS: Registered '{name}' (Roll: {roll_no or '-'})!", 4.0, UITheme.COLOR_REAL)
            else:
                self.set_notification(f"FAILED to register '{name}'!", 3.0, UITheme.COLOR_SPOOF)

    def run(self):
        print(f"\n[System] Opening camera index {self.camera_index}...")
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"[Error] Could not open camera {self.camera_index}! Please check camera connection.")
            return

        # Set HD resolution if supported
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        window_name = "Face Recognition with Anti-Spoofing"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        fps = 0.0
        prev_time = time.time()

        print("[System] Application started! Look at the webcam feed.")
        print("[System] Press 'R' to Register, 'D' for Debug, 'S' for Snapshot, 'Q' to Quit.\n")

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[Warning] Failed to grab frame from camera.")
                time.sleep(0.01)
                continue

            # Flip horizontally for natural mirror selfie view BEFORE detection and drawing text
            frame = cv2.flip(frame, 1)

            current_time = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-5, current_time - prev_time))
            prev_time = current_time

            # 1. Face Detection
            faces = self.recognizer_engine.detect_faces(frame)

            # 2. Process each detected face
            active_ids = set()
            for face in faces:
                bbox = face.bbox
                face_id = self._match_or_assign_face_id(bbox)
                active_ids.add(face_id)

                # Anti-Spoofing Verification
                spoof_res = self.spoof_engine.check_liveness(frame, bbox, face_id=face_id)

                # Always match face so spoof alerts know who was impersonated
                emb = self.recognizer_engine.extract_embedding(frame, face.landmarks)
                match_res = self.recognizer_engine.match_face(emb)

                self.email_notifier.handle_detection(
                    frame=frame,
                    bbox=[int(v) for v in bbox],
                    is_real=spoof_res.is_real,
                    spoof_type=spoof_res.spoof_type,
                    real_score=spoof_res.real_score,
                    spoof_confidence=spoof_res.confidence,
                    name=match_res.name,
                    roll_no=match_res.roll_no,
                    is_known=match_res.is_known,
                    similarity_percent=match_res.confidence_percent,
                )

                # Render modern annotations
                draw_face_annotations(frame, bbox, spoof_res, match_res, show_debug=self.show_debug)

            # Clean up stale tracks
            for fid in list(self.tracked_faces.keys()):
                if fid not in active_ids:
                    del self.tracked_faces[fid]
                    if fid in self.spoof_engine.trackers:
                        del self.spoof_engine.trackers[fid]

            # 3. Draw HUD Banners
            registered_count = len(self.recognizer_engine.database)
            draw_top_hud(frame, fps, len(faces), registered_count)
            draw_bottom_hud(frame)

            # Render active notification banner if present
            if self.status_notification:
                if time.time() < self.status_notification["expiry"]:
                    draw_badge(
                        frame,
                        self.status_notification["text"],
                        (30, 80),
                        self.status_notification["color"],
                        UITheme.COLOR_WHITE,
                        scale=0.65
                    )
                else:
                    self.status_notification = None

            # Display window
            cv2.imshow(window_name, frame)

            # Handle Keyboard Input
            key = cv2.waitKey(1) & 0xFF

            if key in [ord('q'), ord('Q'), 27]:  # 27 = ESC
                print("[System] Exiting application...")
                break

            elif key in [ord('d'), ord('D')]:
                self.show_debug = not self.show_debug
                status = "ON" if self.show_debug else "OFF"
                self.set_notification(f"Debug HUD: {status}", 1.5, UITheme.COLOR_BLUE)

            elif key in [ord('r'), ord('R')]:
                self.prompt_register_face(frame, faces)

            elif key in [ord('s'), ord('S')]:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = f"snapshot_{timestamp}.jpg"
                cv2.imwrite(save_path, frame)
                self.set_notification(f"Saved: {save_path}", 3.0, UITheme.COLOR_REAL)
                print(f"[System] Snapshot saved to {save_path}")

            elif key in [ord('c'), ord('C')]:
                self.recognizer_engine.reload_from_folders()
                self.set_notification("Database reloaded!", 2.0, UITheme.COLOR_BLUE)

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = RealTimeAntiSpoofApp(camera_index=0)
    app.run()
