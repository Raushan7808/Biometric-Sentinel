"""
test_media.py - Test Anti-Spoofing and Face Recognition on Images and Videos
Evaluate photo print attacks, digital screen replay attacks, or live test footage.
"""

import argparse
import cv2
import sys
from pathlib import Path
from anti_spoofing import AntiSpoofingEngine
from face_recognizer import FaceRecognizerEngine, FaceMatchResult
from gui_utils import draw_face_annotations, draw_badge, UITheme


def process_image(image_path: str, save_output: bool = True):
    path = Path(image_path)
    if not path.exists():
        print(f"[Error] File not found: {image_path}")
        return

    frame = cv2.imread(str(path))
    if frame is None:
        print(f"[Error] Failed to load image: {image_path}")
        return

    spoof_engine = AntiSpoofingEngine()
    recognizer = FaceRecognizerEngine()

    faces = recognizer.detect_faces(frame)
    print(f"\n[Test] Detected {len(faces)} face(s) in {path.name}")

    for idx, face in enumerate(faces, 1):
        spoof_res = spoof_engine.check_liveness(frame, face.bbox)
        if spoof_res.is_real:
            emb = recognizer.extract_embedding(frame, face.landmarks)
            match_res = recognizer.match_face(emb)
        else:
            match_res = FaceMatchResult("SPOOF_BLOCKED", 0.0, False)

        print(f"  Face #{idx}:")
        print(f"    Status:     {'REAL' if spoof_res.is_real else 'SPOOF'}")
        print(f"    Type:       {spoof_res.spoof_type}")
        print(f"    Confidence: {spoof_res.confidence * 100:.1f}%")
        print(f"    Identity:   {match_res.name} ({match_res.confidence_percent}%)")

        draw_face_annotations(frame, face.bbox, spoof_res, match_res, show_debug=True)

    out_name = f"result_{path.name}"
    cv2.imwrite(out_name, frame)
    print(f"[Result] Output image saved to: {out_name}")

    cv2.imshow(f"Test Result: {path.name}", frame)
    print("Press any key to close the window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(video_path: str):
    path = Path(video_path)
    if not path.exists():
        print(f"[Error] Video file not found: {video_path}")
        return

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"[Error] Could not open video file: {video_path}")
        return

    spoof_engine = AntiSpoofingEngine()
    recognizer = FaceRecognizerEngine()

    print(f"\n[Test] Playing video: {path.name}. Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = recognizer.detect_faces(frame)
        for face in faces:
            spoof_res = spoof_engine.check_liveness(frame, face.bbox)
            if spoof_res.is_real:
                emb = recognizer.extract_embedding(frame, face.landmarks)
                match_res = recognizer.match_face(emb)
            else:
                match_res = FaceMatchResult("SPOOF_BLOCKED", 0.0, False)

            draw_face_annotations(frame, face.bbox, spoof_res, match_res)

        cv2.imshow(f"Video Test: {path.name}", frame)
        if cv2.waitKey(20) & 0xFF in [ord('q'), ord('Q'), 27]:
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Test Anti-Spoofing on Images or Videos")
    parser.add_argument("--image", type=str, help="Path to image file to test")
    parser.add_argument("--video", type=str, help="Path to video file to test")

    args = parser.parse_args()

    if args.image:
        process_image(args.image)
    elif args.video:
        process_video(args.video)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
