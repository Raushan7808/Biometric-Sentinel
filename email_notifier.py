"""
email_notifier.py - Admin Security Alert & Email Notification System
Handles real-time SMTP email alerts to the configured administrator.
and archives all captured alert images locally for the Admin Dashboard.
"""

from __future__ import annotations

import json
import os
import queue
import smtplib
import ssl
import threading
import time
from collections import deque
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

import cv2
import numpy as np


DEFAULT_ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "")
DEFAULT_SENDER_EMAIL = os.environ.get("SENDER_EMAIL", "")


class AdminEmailNotifier:
    def __init__(self, base_dir: str | Path, recognizer_engine=None):
        self.base_dir = Path(base_dir)
        self.recognizer_engine = recognizer_engine
        self.config_file = self.base_dir / "admin_config.json"
        self.alerts_dir = self.base_dir / "security_alerts"
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.alerts_log_file = self.alerts_dir / "alerts_log.json"

        self._lock = threading.RLock()
        self._last_sent: dict[str, float] = {}
        self._alerts: deque[dict] = deque(maxlen=120)
        self._queue: queue.Queue = queue.Queue(maxsize=50)

        self.config = self._load_config()
        self._load_alerts_log()

        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _default_config(self) -> dict:
        return {
            "admin_email": DEFAULT_ADMIN_EMAIL,
            "sender_email": DEFAULT_SENDER_EMAIL,
            "smtp_server": "smtp.gmail.com",
            "smtp_port": 587,
            "smtp_app_password": os.environ.get("SMTP_APP_PASSWORD", ""),
            "email_enabled": True,
            "notify_registered_spoof": True,
            "notify_unknown_spoof": True,
            "notify_unknown_real": True,
            "notify_registered_real_photo": True,
            "cooldown_seconds": 15,
        }

    def _load_config(self) -> dict:
        cfg = self._default_config()
        if self.config_file.exists():
            try:
                with open(self.config_file, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, dict):
                    cfg.update(saved)
            except Exception as exc:
                print(f"[EmailNotifier] Could not read admin_config.json: {exc}")
        if not cfg.get("admin_email"):
            cfg["admin_email"] = DEFAULT_ADMIN_EMAIL
        if not cfg.get("sender_email"):
            cfg["sender_email"] = DEFAULT_SENDER_EMAIL
        if not cfg.get("smtp_app_password"):
            cfg["smtp_app_password"] = os.environ.get("SMTP_APP_PASSWORD", "")
        self._save_config(cfg)
        return cfg

    def _save_config(self, cfg: dict):
        try:
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
        except Exception as exc:
            print(f"[EmailNotifier] Error saving admin_config.json: {exc}")

    def get_public_config(self) -> dict:
        """Returns config safe for frontend display (masks password)."""
        with self._lock:
            cfg = dict(self.config)
            pwd = cfg.pop("smtp_app_password", "")
            cfg["has_password"] = bool(pwd)
            return cfg

    def update_config(self, updates: dict) -> dict:
        with self._lock:
            for key in (
                "admin_email",
                "sender_email",
                "smtp_server",
                "smtp_port",
                "email_enabled",
                "notify_registered_spoof",
                "notify_unknown_spoof",
                "notify_unknown_real",
                "notify_registered_real_photo",
                "cooldown_seconds",
            ):
                if key in updates:
                    self.config[key] = updates[key]

            if updates.get("smtp_app_password"):
                self.config["smtp_app_password"] = str(updates["smtp_app_password"]).strip().replace(" ", "")

            self.config["smtp_port"] = int(self.config.get("smtp_port", 587) or 587)
            self.config["cooldown_seconds"] = max(3, int(self.config.get("cooldown_seconds", 15) or 15))
            self._save_config(self.config)
            return self.get_public_config()

    def _load_alerts_log(self):
        if self.alerts_log_file.exists():
            try:
                with open(self.alerts_log_file, "r", encoding="utf-8") as f:
                    items = json.load(f)
                if isinstance(items, list):
                    for item in items[:120]:
                        self._alerts.append(item)
            except Exception:
                pass

    def _save_alerts_log(self):
        try:
            with open(self.alerts_log_file, "w", encoding="utf-8") as f:
                json.dump(list(self._alerts), f, indent=2)
        except Exception:
            pass

    def get_alerts(self) -> list[dict]:
        with self._lock:
            return list(self._alerts)

    def clear_alerts(self):
        with self._lock:
            self._alerts.clear()
            self._last_sent.clear()
            for img in self.alerts_dir.glob("*.jpg"):
                try:
                    img.unlink()
                except Exception:
                    pass
            self._save_alerts_log()

    @staticmethod
    def _crop_face(frame: np.ndarray, bbox: list[int]) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x, pad_y = int(bw * 0.35), int(bh * 0.35)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = frame[cy1:cy2, cx1:cx2]
        return crop if crop.size > 0 else frame

    def handle_detection(
        self,
        frame: np.ndarray,
        bbox: list[int],
        is_real: bool,
        spoof_type: str,
        real_score: float,
        spoof_confidence: float,
        name: str,
        roll_no: str,
        is_known: bool,
        similarity_percent: float,
    ):
        """Evaluates alert rules and queues an asynchronous email + local alert entry."""
        with self._lock:
            cfg = dict(self.config)

        if not cfg.get("email_enabled", True):
            return

        if not is_real and is_known:
            event_type = "REGISTERED_SPOOF"
            if not cfg.get("notify_registered_spoof", True):
                return
            cooldown_key = f"REG_SPOOF:{name}"
            cooldown = int(cfg.get("cooldown_seconds", 15))
        elif not is_real and not is_known:
            event_type = "UNKNOWN_SPOOF"
            if not cfg.get("notify_unknown_spoof", True):
                return
            cooldown_key = "UNKNOWN_SPOOF"
            cooldown = int(cfg.get("cooldown_seconds", 15))
        elif is_real and not is_known:
            event_type = "UNKNOWN_REAL"
            if not cfg.get("notify_unknown_real", True):
                return
            cooldown_key = "UNKNOWN_REAL"
            cooldown = int(cfg.get("cooldown_seconds", 15))
        else:
            event_type = "REGISTERED_REAL"
            if not cfg.get("notify_registered_real_photo", True):
                return
            cooldown_key = f"REG_REAL:{name}"
            cooldown = max(25, int(cfg.get("cooldown_seconds", 15)) * 2)

        now = time.time()
        with self._lock:
            if (now - self._last_sent.get(cooldown_key, 0.0)) < cooldown:
                return
            self._last_sent[cooldown_key] = now

        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        ts_human = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        safe_tag = "".join(c if c.isalnum() else "_" for c in (name or "Unknown"))[:24]

        frame_filename = f"{ts_slug}_{event_type}_{safe_tag}_frame.jpg"
        crop_filename = f"{ts_slug}_{event_type}_{safe_tag}_face.jpg"
        frame_path = self.alerts_dir / frame_filename
        crop_path = self.alerts_dir / crop_filename

        face_crop = self._crop_face(frame, bbox)
        cv2.imwrite(str(frame_path), frame)
        cv2.imwrite(str(crop_path), face_crop)

        ref_path = None
        if is_known and self.recognizer_engine is not None:
            ref_path = self.recognizer_engine.get_avatar_path(name)

        alert_record = {
            "id": ts_slug,
            "time": ts_human,
            "event_type": event_type,
            "name": name if is_known else "Unknown",
            "roll_no": roll_no if is_known else "",
            "is_real": is_real,
            "is_known": is_known,
            "spoof_type": spoof_type,
            "real_score": round(float(real_score), 3),
            "similarity_percent": round(float(similarity_percent), 1),
            "frame_image": frame_filename,
            "face_image": crop_filename,
            "email_status": "Queued..." if cfg.get("smtp_app_password") else "Saved Locally (Set Google App Password in Admin Tab)",
        }

        with self._lock:
            self._alerts.appendleft(alert_record)
            self._save_alerts_log()

        try:
            self._queue.put_nowait(
                {
                    "alert": alert_record,
                    "frame_path": frame_path,
                    "crop_path": crop_path,
                    "ref_path": ref_path,
                    "spoof_confidence": spoof_confidence,
                }
            )
        except queue.Full:
            pass

    def _worker_loop(self):
        while True:
            job = self._queue.get()
            try:
                self._send_alert_email(job)
            except Exception as exc:
                print(f"[EmailNotifier] Worker error: {exc}")
            finally:
                self._queue.task_done()

    def _build_message(self, cfg: dict, job: dict) -> EmailMessage:
        alert = job["alert"]
        event_type = alert["event_type"]
        name = alert["name"]
        roll_no = alert["roll_no"] or "N/A"
        ts = alert["time"]
        frame_path: Path = job["frame_path"]
        crop_path: Path = job["crop_path"]
        ref_path: Path | None = job["ref_path"]

        msg = EmailMessage()
        msg["From"] = cfg["sender_email"]
        msg["To"] = cfg["admin_email"]

        if event_type == "REGISTERED_SPOOF":
            msg["Subject"] = f"[SPOOF ALERT] Registered User '{name}' (Roll: {roll_no}) Spoofed!"
            msg.set_content(
                f"SECURITY SPOOF ALERT\n"
                f"------------------------------------\n"
                f"Time: {ts}\n"
                f"Impersonated User: {name}\n"
                f"Roll No.: {roll_no}\n"
                f"Attack Type: {alert['spoof_type']}\n"
                f"Face Match: {alert['similarity_percent']}%\n"
                f"Liveness Score: {int(alert['real_score'] * 100)}%\n\n"
                f"Attached:\n"
                f"1. Live captured spoof camera photo (who/what showed the spoof)\n"
                f"2. Cropped spoof face photo\n"
                f"3. Registered reference photo from database\n"
            )
            self._attach_image(msg, frame_path, f"spoof_capture_{name}.jpg")
            self._attach_image(msg, crop_path, f"spoof_face_{name}.jpg")
            if ref_path and ref_path.is_file():
                self._attach_image(msg, ref_path, f"registered_photo_{name}.jpg")

        elif event_type == "UNKNOWN_SPOOF":
            msg["Subject"] = f"[SPOOF ALERT] Unknown Person Spoof Attempt ({alert['spoof_type']})"
            msg.set_content(
                f"UNKNOWN PERSON SPOOF ALERT\n"
                f"------------------------------------\n"
                f"Time: {ts}\n"
                f"Person Name: Unknown\n"
                f"Status: SPOOF\n"
                f"Attack Type: {alert['spoof_type']}\n"
                f"Liveness Score: {int(alert['real_score'] * 100)}%\n\n"
                f"Attached: Full camera frame and cropped face image.\n"
            )
            self._attach_image(msg, frame_path, "unknown_spoof_frame.jpg")
            self._attach_image(msg, crop_path, "unknown_spoof_face.jpg")

        elif event_type == "UNKNOWN_REAL":
            msg["Subject"] = "[ALERT] Unknown Person Detected (REAL)"
            msg.set_content(
                f"UNKNOWN PERSON DETECTED\n"
                f"------------------------------------\n"
                f"Time: {ts}\n"
                f"Person Name: Unknown\n"
                f"Status: REAL PERSON (Not in Database)\n"
                f"Liveness Score: {int(alert['real_score'] * 100)}%\n\n"
                f"Attached: Full camera frame and cropped face image.\n"
            )
            self._attach_image(msg, frame_path, "unknown_real_frame.jpg")
            self._attach_image(msg, crop_path, "unknown_real_face.jpg")

        else:  # REGISTERED_REAL (only photo + name/roll)
            msg["Subject"] = f"[PHOTO] Registered User: {name} (Roll: {roll_no})"
            msg.set_content(
                f"Registered User Photo\n"
                f"Name: {name}\n"
                f"Roll No.: {roll_no}\n"
                f"Time: {ts}\n"
            )
            self._attach_image(msg, crop_path, f"registered_{name}.jpg")

        return msg

    @staticmethod
    def _attach_image(msg: EmailMessage, path: Path, filename: str):
        if not path or not path.is_file():
            return
        msg.add_attachment(path.read_bytes(), maintype="image", subtype="jpeg", filename=filename)

    @staticmethod
    def _authenticate_smtp(server: smtplib.SMTP, sender: str, pwd: str):
        server.ehlo_or_helo_if_needed()
        auth_exts = server.esmtp_features.get("auth", "").upper().split()
        if "PLAIN" in auth_exts:
            server.user = sender
            server.password = pwd
            code, resp = server.auth("PLAIN", server.auth_plain, initial_response_ok=True)
            if code in (235, 503):
                return
            raise smtplib.SMTPAuthenticationError(code, resp)
        server.login(sender, pwd)

    @classmethod
    def _smtp_send(cls, cfg: dict, msg: EmailMessage):
        host = cfg.get("smtp_server", "smtp.gmail.com")
        port = int(cfg.get("smtp_port", 587) or 587)
        sender = cfg["sender_email"]
        pwd = (cfg.get("smtp_app_password") or "").strip().replace(" ", "")
        ctx = ssl.create_default_context()

        attempts = [port, 465 if port != 465 else 587]
        last_exc = None
        for idx, try_port in enumerate(attempts):
            try:
                if try_port == 465:
                    with smtplib.SMTP_SSL(host, 465, timeout=15, context=ctx) as server:
                        server.ehlo()
                        cls._authenticate_smtp(server, sender, pwd)
                        server.send_message(msg)
                else:
                    with smtplib.SMTP(host, try_port, timeout=15) as server:
                        server.ehlo()
                        server.starttls(context=ctx)
                        server.ehlo()
                        cls._authenticate_smtp(server, sender, pwd)
                        server.send_message(msg)
                return
            except smtplib.SMTPAuthenticationError as auth_err:
                raise RuntimeError(
                    "SMTP rejected login (535 Username/Password not accepted). "
                    "Check Sender Email & Google App Password."
                ) from auth_err
            except (smtplib.SMTPException, OSError) as exc:
                last_exc = exc
                if idx == 0:
                    continue
                raise RuntimeError(f"SMTP Error: {exc}") from exc

        if last_exc:
            raise RuntimeError(f"SMTP Error: {last_exc}")

    def _send_alert_email(self, job: dict):
        with self._lock:
            cfg = dict(self.config)

        alert = job["alert"]
        pwd = (cfg.get("smtp_app_password") or "").strip()
        if not pwd:
            return

        try:
            msg = self._build_message(cfg, job)
            self._smtp_send(cfg, msg)

            with self._lock:
                alert["email_status"] = f"Sent to {cfg['admin_email']}"
                self._save_alerts_log()
            print(f"[EmailNotifier] Sent {alert['event_type']} email to {cfg['admin_email']}")
        except Exception as exc:
            with self._lock:
                alert["email_status"] = f"Failed: {exc}"
                self._save_alerts_log()
            print(f"[EmailNotifier] SMTP send failed: {exc}")

    def send_test_email(self) -> tuple[bool, str]:
        with self._lock:
            cfg = dict(self.config)
        pwd = (cfg.get("smtp_app_password") or "").strip()
        if not pwd:
            return False, "Please enter your Google App Password first."

        try:
            msg = EmailMessage()
            msg["From"] = cfg["sender_email"]
            msg["To"] = cfg["admin_email"]
            msg["Subject"] = "Biometric Sentinel Admin Email Connected"
            msg.set_content(
                f"Hello Admin ({cfg['admin_email']}),\n\n"
                f"Your Face Recognition & Anti-Spoofing email alerts are active.\n"
                f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            self._smtp_send(cfg, msg)
            return True, f"Test email sent successfully to {cfg['admin_email']}!"
        except Exception as exc:
            return False, str(exc)
