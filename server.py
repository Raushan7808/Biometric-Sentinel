"""
server.py - Production-Ready Biometric Anti-Spoofing, Face Recognition & Admin Alert Server
Hosts the HTML5/CSS/JS portal, evaluates real-time anti-spoofing + face recognition
(with Roll No. profiles), performs eKYC verification, and dispatches Admin email alerts.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS

from anti_spoofing import AntiSpoofingEngine
from email_notifier import AdminEmailNotifier
from face_recognizer import FaceRecognizerEngine
from id_verifier import IDCardVerifier


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", str(BASE_DIR))).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR = DATA_DIR / "faces_db"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
CORS(app)

print("[Server] Initializing AI Anti-Spoofing & Face Recognition Engines...")
spoof_engine = AntiSpoofingEngine(real_threshold=0.42, use_cpu=True)
recognizer_engine = FaceRecognizerEngine(db_dir=str(DB_DIR), recognition_threshold=0.45, use_cpu=True)
id_verifier = IDCardVerifier(spoof_engine=spoof_engine, recognizer_engine=recognizer_engine)
email_notifier = AdminEmailNotifier(DATA_DIR, recognizer_engine=recognizer_engine)
print("[Server] AI Engines & Admin Notifier Initialized Successfully!")


def decode_base64_image(base64_str: str | None) -> np.ndarray | None:
    """Decodes a base64 DataURL string into an OpenCV BGR image."""
    if not base64_str or not isinstance(base64_str, str):
        return None
    try:
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(base64_str)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"[Error] decode_base64_image: {e}")
        return None


def encode_image_base64(img: np.ndarray | None) -> str:
    """Encodes an OpenCV BGR image into a JPEG DataURL string."""
    if img is None or img.size == 0:
        return ""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@app.route("/")
def index():
    """Serves the top-level production HTML5 application."""
    return render_template("index.html")


@app.route("/health")
@app.route("/api/health")
def health_check():
    """Health check endpoint for Google Cloud Run and load balancers."""
    return jsonify(
        {
            "status": "ok",
            "registered_users": len(recognizer_engine.database),
        }
    )


def generate_hardware_mjpeg_stream(cap: cv2.VideoCapture):
    """Continuous hardware webcam streaming via OpenCV with real-time AI annotations."""
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    from gui_utils import draw_face_annotations

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            faces = recognizer_engine.detect_faces(frame)
            if not faces:
                spoof_engine.reset_trackers()

            for face in faces:
                bbox = [int(v) for v in face.bbox]
                face_id = spoof_engine.match_face_id(bbox)
                sp = spoof_engine.check_liveness(frame, bbox, face_id=face_id)
                emb = recognizer_engine.extract_embedding(frame, face.landmarks)
                m_res = recognizer_engine.match_face(emb)

                email_notifier.handle_detection(
                    frame=frame,
                    bbox=bbox,
                    is_real=sp.is_real,
                    spoof_type=sp.spoof_type,
                    real_score=sp.real_score,
                    spoof_confidence=sp.confidence,
                    name=m_res.name,
                    roll_no=m_res.roll_no,
                    is_known=m_res.is_known,
                    similarity_percent=m_res.confidence_percent,
                )

                draw_face_annotations(frame, bbox, sp, m_res, show_debug=True)

            ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint for local desktop hardware camera."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "No local hardware camera available on server. Use browser webcam access.",
                }
            ),
            503,
        )
    return Response(generate_hardware_mjpeg_stream(cap), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/process_frame", methods=["POST"])
def process_frame():
    """Real-time live video frame processor."""
    data = request.get_json(silent=True) or {}
    image_b64 = data.get("image")
    if not image_b64:
        return jsonify({"status": "error", "message": "No image data"}), 400

    frame = decode_base64_image(image_b64)
    if frame is None:
        return jsonify({"status": "error", "message": "Failed to decode frame"}), 400

    faces = recognizer_engine.detect_faces(frame)
    if not faces:
        spoof_engine.reset_trackers()

    results = []
    for face in faces:
        bbox = [int(v) for v in face.bbox]
        face_id = spoof_engine.match_face_id(bbox)

        # Multi-layer Anti-Spoofing (fast-transition smoothing, zero 4s lag)
        spoof_res = spoof_engine.check_liveness(frame, bbox, face_id=face_id)

        # Always match face so we also know WHICH registered user was spoofed
        emb = recognizer_engine.extract_embedding(frame, face.landmarks)
        match_res = recognizer_engine.match_face(emb)

        name = match_res.name
        roll_no = match_res.roll_no
        is_known = match_res.is_known
        sim_pct = match_res.confidence_percent

        # Trigger async email & alert archive according to Admin rules
        email_notifier.handle_detection(
            frame=frame,
            bbox=bbox,
            is_real=spoof_res.is_real,
            spoof_type=spoof_res.spoof_type,
            real_score=spoof_res.real_score,
            spoof_confidence=spoof_res.confidence,
            name=name,
            roll_no=roll_no,
            is_known=is_known,
            similarity_percent=sim_pct,
        )

        results.append(
            {
                "bbox": bbox,
                "is_real": spoof_res.is_real,
                "spoof_type": spoof_res.spoof_type,
                "real_score": spoof_res.real_score,
                "confidence": spoof_res.confidence,
                "name": name,
                "roll_no": roll_no,
                "is_known": is_known,
                "similarity_percent": sim_pct,
                "details": spoof_res.details,
            }
        )

    return jsonify({"status": "success", "faces": results})


@app.route("/api/extract_id_face", methods=["POST"])
def extract_id_face():
    """Extracts facial portrait from uploaded ID card and compares it with faces_db."""
    data = request.get_json(silent=True) or {}
    image_b64 = data.get("image")
    img = decode_base64_image(image_b64)
    if img is None:
        return jsonify({"status": "error", "message": "Invalid image"}), 400

    info = id_verifier.compare_id_with_database(img)
    if not info.get("found_face"):
        return jsonify({"status": "error", "message": "No face found in ID Document"}), 200

    matched_name = info["name"] if info["is_known"] else "Unknown"
    avatar_url = f"/api/user_avatar/{quote(matched_name)}" if info["is_known"] else ""

    return jsonify(
        {
            "status": "success",
            "bbox": info["bbox"],
            "face_crop": encode_image_base64(info["face_crop"]),
            "db_match": {
                "is_known": info["is_known"],
                "name": matched_name,
                "roll_no": info["roll_no"],
                "similarity_percent": info["similarity_percent"],
                "id_type": info["id_type"],
                "id_number": info["id_number"],
                "avatar_url": avatar_url,
            },
        }
    )


@app.route("/api/save_id_to_db", methods=["POST"])
def save_id_to_db():
    """Saves/updates a person's face embedding, ID portrait, and ID info into faces_db."""
    data = request.get_json(silent=True) or {}
    image_b64 = data.get("image")
    name = (data.get("name") or "").strip()
    roll_no = (data.get("roll_no") or "").strip()
    id_type = (data.get("id_type") or "").strip()
    id_number = (data.get("id_number") or "").strip()

    if not name or not image_b64:
        return jsonify({"status": "error", "message": "Name and ID card image are required"}), 400

    img = decode_base64_image(image_b64)
    if img is None:
        return jsonify({"status": "error", "message": "Invalid ID card image"}), 400

    crop, emb, bbox, oriented_img, face_obj = id_verifier.extract_id_face_full(img)
    if crop is None or face_obj is None or oriented_img is None:
        return jsonify({"status": "error", "message": "No clear face detected in ID card image"}), 200

    success = recognizer_engine.register_face(
        name=name,
        frame=oriented_img,
        landmarks=face_obj.landmarks,
        save_image=True,
        roll_no=roll_no,
        id_type=id_type,
        id_number=id_number,
        id_card_image=oriented_img,
    )
    if not success:
        return jsonify({"status": "error", "message": "Failed to save ID information to database"}), 500

    return jsonify(
        {
            "status": "success",
            "name": name,
            "roll_no": recognizer_engine.get_roll_no(name),
            "id_type": id_type,
            "id_number": id_number,
            "samples": len(recognizer_engine.database.get(name, [])),
            "message": f"Saved ID card & biometric profile for '{name}' to database.",
        }
    )


@app.route("/api/verify_ekyc", methods=["POST"])
def verify_ekyc():
    """Cross-verifies ID Document against live camera capture or uploaded comparison selfie."""
    data = request.get_json(silent=True) or {}
    id_b64 = data.get("id_image")
    live_b64 = data.get("live_image")
    use_hw = bool(data.get("use_hardware_camera", False))

    if not id_b64:
        return jsonify({"status": "error", "message": "ID card image required"}), 400

    id_img = decode_base64_image(id_b64)
    if id_img is None:
        return jsonify({"status": "error", "message": "Failed to decode ID image"}), 400

    live_img = decode_base64_image(live_b64) if live_b64 else None
    if live_img is None and use_hw:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, hw_frame = cap.read()
            cap.release()
            if ret and hw_frame is not None:
                live_img = cv2.flip(hw_frame, 1)

    if live_img is None:
        return jsonify({"status": "error", "message": "Live camera frame or comparison photo required"}), 400

    res = id_verifier.verify_live_against_id(id_img, live_img)

    return jsonify(
        {
            "status": "success",
            "verdict": res.verdict,
            "is_live_person": res.is_live_person,
            "is_matched": res.is_matched,
            "similarity": res.similarity,
            "match_percentage": res.match_percentage,
            "spoof_type": res.spoof_result.spoof_type if res.spoof_result else "N/A",
            "spoof_confidence": res.spoof_result.confidence if res.spoof_result else 0.0,
            "real_score": res.spoof_result.real_score if res.spoof_result else 0.0,
            "message": res.message,
        }
    )


@app.route("/api/register_face", methods=["POST"])
def register_face():
    """Registers a live or uploaded face into the database with Name + Roll No."""
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    roll_no = (data.get("roll_no") or "").strip()
    image_b64 = data.get("image")
    skip_liveness = bool(data.get("skip_liveness", False))

    if not name or not image_b64:
        return jsonify({"status": "error", "message": "Name and image required"}), 400

    frame = decode_base64_image(image_b64)
    if frame is None:
        return jsonify({"status": "error", "message": "Invalid image data"}), 400

    faces = recognizer_engine.detect_faces(frame)
    if not faces:
        return jsonify({"status": "error", "message": "No face detected"}), 200

    primary = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    if not skip_liveness:
        sp = spoof_engine.check_liveness(frame, primary.bbox)
        if not sp.is_real:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Rejected: Cannot register presentation attack ({sp.spoof_type})!",
                    }
                ),
                200,
            )

    success = recognizer_engine.register_face(
        name,
        frame,
        primary.landmarks,
        save_image=True,
        roll_no=roll_no,
    )
    if success:
        return jsonify({"status": "success", "name": name, "roll_no": roll_no})
    return jsonify({"status": "error", "message": "Failed to store embedding"}), 500


@app.route("/api/list_users", methods=["GET"])
def list_users():
    """Lists registered users with Roll No., sample count, and avatar URL."""
    users = recognizer_engine.list_users_with_profiles()
    for u in users:
        u["avatar_url"] = f"/api/user_avatar/{quote(u['name'])}?v={u['samples']}"
    return jsonify({"status": "success", "users": users})


@app.route("/api/user_avatar/<path:name>", methods=["GET"])
def user_avatar(name: str):
    """Serves the stored reference photo for a registered user."""
    avatar_path = recognizer_engine.get_avatar_path(name)
    if avatar_path is None or not avatar_path.is_file():
        return jsonify({"status": "error", "message": "Avatar not found"}), 404
    return send_file(str(avatar_path))


@app.route("/api/update_user", methods=["POST"])
def update_user():
    """Updates an existing user's Roll No. and/or Name."""
    data = request.get_json(silent=True) or {}
    old_name = (data.get("name") or "").strip()
    new_name = (data.get("new_name") or old_name).strip()
    roll_no = data.get("roll_no")
    if roll_no is not None:
        roll_no = str(roll_no).strip()

    ok, msg = recognizer_engine.update_user_profile(old_name, new_name=new_name, roll_no=roll_no)
    if ok:
        return jsonify({"status": "success", "message": msg})
    return jsonify({"status": "error", "message": msg}), 404


@app.route("/api/delete_user", methods=["POST"])
def delete_user():
    """Deletes a person from the database."""
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if recognizer_engine.delete_person(name):
        return jsonify({"status": "success"})
    return jsonify({"status": "error", "message": "User not found"}), 404


# ---------------- Admin & Email Alert Routes ----------------
@app.route("/api/admin/config", methods=["GET", "POST"])
def admin_config():
    """Gets or updates Admin email & SMTP notification settings."""
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        updated = email_notifier.update_config(data)
        return jsonify({"status": "success", "config": updated})
    return jsonify({"status": "success", "config": email_notifier.get_public_config()})


@app.route("/api/admin/test_email", methods=["POST"])
def admin_test_email():
    """Sends a test email to the configured admin address."""
    ok, msg = email_notifier.send_test_email()
    return jsonify({"status": "success" if ok else "error", "message": msg})


@app.route("/api/admin/alerts", methods=["GET"])
def admin_alerts():
    """Returns archived security alerts with photo filenames."""
    return jsonify({"status": "success", "alerts": email_notifier.get_alerts()})


@app.route("/api/admin/clear_alerts", methods=["POST"])
def admin_clear_alerts():
    """Clears archived security alerts and saved snapshots."""
    email_notifier.clear_alerts()
    return jsonify({"status": "success"})


@app.route("/api/admin/alert_image/<path:filename>", methods=["GET"])
def admin_alert_image(filename: str):
    """Serves a saved security alert image safely."""
    safe_path = (email_notifier.alerts_dir / Path(filename).name).resolve()
    if safe_path.parent != email_notifier.alerts_dir.resolve() or not safe_path.is_file():
        return jsonify({"status": "error", "message": "Image not found"}), 404
    return send_file(str(safe_path))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print("\n" + "=" * 70)
    print(f"  >> Biometric Sentinel Web Portal running at: http://0.0.0.0:{port}")
    print(f"  >> Admin Email Alerts: {email_notifier.config.get('admin_email')}")
    print("=" * 70 + "\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
