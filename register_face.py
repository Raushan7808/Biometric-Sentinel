"""
register_face.py - Face Registration & Management CLI Utility
Allows registering faces from image files, webcam capture, listing users, or deleting records.
"""

import argparse
import sys
import cv2
from pathlib import Path
from face_recognizer import FaceRecognizerEngine
from anti_spoofing import AntiSpoofingEngine


def register_from_image(name: str, image_path: str, roll_no: str = ""):
    recognizer = FaceRecognizerEngine()
    path = Path(image_path)
    if not path.exists():
        print(f"[Error] Image file not found: {image_path}")
        return

    img = cv2.imread(str(path))
    if img is None:
        print(f"[Error] Failed to read image: {image_path}")
        return

    faces = recognizer.detect_faces(img)
    if not faces:
        print("[Error] No face detected in the image!")
        return

    success = recognizer.register_face(name, img, faces[0].landmarks, save_image=True, roll_no=roll_no)
    if success:
        print(f"[Success] Successfully registered '{name}' (Roll: {roll_no or '-'}) from {image_path}")
    else:
        print(f"[Error] Failed to register '{name}'")


def register_from_webcam(name: str, camera_index: int = 0, roll_no: str = ""):
    recognizer = FaceRecognizerEngine()
    spoof_engine = AntiSpoofingEngine()

    print(f"\n[Webcam] Opening camera {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[Error] Could not open camera!")
        return

    print("=" * 60)
    print(f"  Registering: {name}")
    print("  Position your face in front of the camera.")
    print("  Press 'SPACE' to capture and register.")
    print("  Press 'ESC' or 'Q' to cancel.")
    print("=" * 60)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        display = frame.copy()
        faces = recognizer.detect_faces(frame)

        if faces:
            face = faces[0]
            bbox = face.bbox
            spoof_res = spoof_engine.check_liveness(frame, bbox)

            color = (0, 255, 0) if spoof_res.is_real else (0, 0, 255)
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            label = f"{'REAL' if spoof_res.is_real else 'SPOOF'} ({int(spoof_res.real_score * 100)}%)"
            cv2.putText(display, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(display, "Press SPACE to Save", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.putText(display, "No Face Detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Register Face (Press SPACE)", display)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # SPACE bar
            if not faces:
                print("[Warning] No face detected! Please look at the camera.")
                continue

            primary_face = faces[0]
            check = spoof_engine.check_liveness(frame, primary_face.bbox)
            if not check.is_real:
                print(f"[Rejected] Cannot register spoof ({check.spoof_type})! Must be a real person.")
                continue

            success = recognizer.register_face(name, frame, primary_face.landmarks, save_image=True, roll_no=roll_no)
            if success:
                print(f"\n[Success] '{name}' (Roll: {roll_no or '-'}) successfully registered into database!")
            break

        elif key in [27, ord('q'), ord('Q')]:
            print("[Cancelled] Registration cancelled.")
            break

    cap.release()
    cv2.destroyAllWindows()


def list_users():
    recognizer = FaceRecognizerEngine()
    print("\n--- Registered Users ---")
    users = recognizer.list_users_with_profiles()
    if not users:
        print("  (No users registered yet)")
    for idx, u in enumerate(users, 1):
        roll_str = f" | Roll: {u['roll_no']}" if u['roll_no'] else ""
        print(f"  {idx}. {u['name']}{roll_str} ({u['samples']} samples)")
    print("------------------------\n")


def delete_user(name: str):
    recognizer = FaceRecognizerEngine()
    if recognizer.delete_person(name):
        print(f"[Success] Deleted '{name}' from database.")
    else:
        print(f"[Error] User '{name}' not found in database.")


def main():
    parser = argparse.ArgumentParser(description="Face Registration Utility")
    parser.add_argument("--name", type=str, help="Name of the person to register")
    parser.add_argument("--roll", type=str, default="", help="Roll No. of the person")
    parser.add_argument("--image", type=str, help="Path to image file for registration")
    parser.add_argument("--webcam", action="store_true", help="Capture face from webcam")
    parser.add_argument("--list", action="store_true", help="List all registered people")
    parser.add_argument("--delete", type=str, help="Delete a person from database")

    args = parser.parse_args()

    if args.list:
        list_users()
    elif args.delete:
        delete_user(args.delete)
    elif args.name and args.image:
        register_from_image(args.name, args.image, roll_no=args.roll)
    elif args.name and args.webcam:
        register_from_webcam(args.name, roll_no=args.roll)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
