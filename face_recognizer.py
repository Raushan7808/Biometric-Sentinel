"""
face_recognizer.py - Face Detection & Recognition Engine
Uses SCRFD (State-of-the-Art Face Detector) and ArcFace (512D Deep Face Embeddings).
Handles Face Database persistence, Roll No. profiles, face registration, and cosine similarity matching.
"""

import json
import os
import pickle
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np
from uniface import ArcFace, SCRFD


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceMatchResult:
    def __init__(self, name: str, similarity: float, is_known: bool, roll_no: str = ""):
        self.name = name
        self.similarity = similarity          # Cosine similarity (-1.0 to 1.0)
        self.is_known = is_known              # True if similarity >= threshold
        self.roll_no = roll_no or ""

    @property
    def display_label(self) -> str:
        if self.is_known and self.roll_no:
            return f"{self.name} (Roll: {self.roll_no})"
        return self.name

    @property
    def confidence_percent(self) -> float:
        """Normalized confidence percentage (0 to 100%)."""
        if self.similarity <= 0.0:
            return 0.0
        val = min(1.0, max(0.0, (self.similarity - 0.20) / 0.65))
        return round(val * 100, 1)

    def __repr__(self):
        return (
            f"<FaceMatchResult name='{self.name}' roll='{self.roll_no}' "
            f"sim={self.similarity:.3f} known={self.is_known}>"
        )


class FaceRecognizerEngine:
    def __init__(self, db_dir: str = "faces_db", recognition_threshold: float = 0.45, use_cpu: bool = True):
        """
        Initializes the Face Recognizer engine.
        Args:
            db_dir: Directory where face database and images are stored.
            recognition_threshold: Cosine similarity threshold for ArcFace (default: 0.45).
            use_cpu: Use CPUExecutionProvider for stability.
        """
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.db_file = self.db_dir / "embeddings_db.pkl"
        self.profiles_file = self.db_dir / "profiles.json"
        self.recognition_threshold = recognition_threshold
        self._lock = threading.RLock()

        providers = ['CPUExecutionProvider'] if use_cpu else None

        print("[FaceRecognizer] Loading SCRFD Face Detector...")
        self.detector = SCRFD(providers=providers)

        print("[FaceRecognizer] Loading ArcFace Deep Recognition Model...")
        self.recognizer = ArcFace(providers=providers)

        # Dictionary of registered users: {name: [list of normalized embeddings]}
        self.database: dict[str, list[np.ndarray]] = {}
        # Profile metadata: {name: {"name": name, "roll_no": roll_no}}
        self.profiles: dict[str, dict] = {}
        self.load_database()
        print(f"[FaceRecognizer] System ready! Registered people: {list(self.database.keys())}")

    def detect_faces(self, frame: np.ndarray):
        """Detects faces in frame and returns list of Face objects."""
        return self.detector.detect(frame)

    def extract_embedding(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
        """Extracts 512D L2-normalized embedding for an aligned face."""
        emb = self.recognizer.get_normalized_embedding(frame, landmarks)
        if emb is None:
            return None
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb

    def get_roll_no(self, name: str) -> str:
        """Returns the stored Roll No. for a registered person, or empty string."""
        with self._lock:
            return self.profiles.get(name, {}).get("roll_no", "")

    def set_user_profile(self, name: str, roll_no: str = ""):
        """Sets or updates profile metadata (roll_no) for a registered person."""
        with self._lock:
            self.profiles[name] = {
                "name": name,
                "roll_no": (roll_no or "").strip(),
            }
            self.save_profiles()

    def update_user_profile(self, old_name: str, new_name: str | None = None, roll_no: str | None = None) -> tuple[bool, str]:
        """Updates a registered user's Roll No. and/or Name."""
        old_name = (old_name or "").strip()
        if not old_name:
            return False, "User name required"

        with self._lock:
            if old_name not in self.database:
                return False, f"User '{old_name}' not found"

            target_name = (new_name or old_name).strip() or old_name
            if target_name != old_name:
                # Rename in embeddings dict, profiles, and folder on disk
                embs = self.database.pop(old_name)
                self.database.setdefault(target_name, []).extend(embs)

                existing_prof = dict(self.profiles.get(old_name, {"name": old_name, "roll_no": ""}))
                old_prof = self.profiles.pop(old_name, existing_prof)
                old_dir = self.db_dir / old_name
                new_dir = self.db_dir / target_name
                if old_dir.exists() and old_dir.is_dir():
                    if not new_dir.exists():
                        old_dir.rename(new_dir)
                    else:
                        for f in old_dir.iterdir():
                            shutil.move(str(f), str(new_dir / f.name))
                        old_dir.rmdir()
                old_prof["name"] = target_name
                if roll_no is not None:
                    old_prof["roll_no"] = roll_no.strip()
                self.profiles[target_name] = old_prof
                self.save_database()
            else:
                prof = dict(self.profiles.get(old_name, {"name": old_name, "roll_no": ""}))
                prof["name"] = old_name
                if roll_no is not None:
                    prof["roll_no"] = roll_no.strip()
                self.profiles[old_name] = prof

            self.save_profiles()
            return True, f"Updated profile for {target_name}"

    def match_face(self, embedding: np.ndarray | None) -> FaceMatchResult:
        """
        Compares embedding with all registered users in the database.
        Returns FaceMatchResult with the best match and Roll No.
        """
        with self._lock:
            if not self.database or embedding is None:
                return FaceMatchResult(name="Unknown", similarity=0.0, is_known=False, roll_no="")

            best_name = "Unknown"
            best_sim = -1.0

            for name, emb_list in self.database.items():
                for stored_emb in emb_list:
                    stored_vec = np.asarray(stored_emb, dtype=np.float32).reshape(-1)
                    sim = float(np.dot(embedding, stored_vec))
                    if sim > best_sim:
                        best_sim = sim
                        best_name = name

            is_known = best_sim >= self.recognition_threshold
            result_name = best_name if is_known else "Unknown"
            roll_no = self.get_roll_no(result_name) if is_known else ""

            return FaceMatchResult(
                name=result_name,
                similarity=best_sim,
                is_known=is_known,
                roll_no=roll_no,
            )

    def register_face(
        self,
        name: str,
        frame: np.ndarray,
        landmarks: np.ndarray,
        save_image: bool = True,
        roll_no: str = "",
        id_type: str = "",
        id_number: str = "",
        id_card_image: np.ndarray | None = None,
    ) -> bool:
        """
        Registers a new face into the database using a live frame and landmarks.
        Optionally stores ID document metadata (id_type, id_number) and full ID card image.
        """
        try:
            name = name.strip()
            if not name:
                return False

            embedding = self.extract_embedding(frame, landmarks)
            if embedding is None:
                return False

            with self._lock:
                if name not in self.database:
                    self.database[name] = []
                self.database[name].append(embedding)

                existing_prof = dict(self.profiles.get(name, {}))
                existing_roll = str(existing_prof.get("roll_no", "") or "").strip()
                final_roll = (roll_no or "").strip() or existing_roll
                final_id_type = (id_type or "").strip() or str(existing_prof.get("id_type", "") or "").strip()
                final_id_number = (id_number or "").strip() or str(existing_prof.get("id_number", "") or "").strip()

                existing_prof.update({
                    "name": name,
                    "roll_no": final_roll,
                })
                if final_id_type:
                    existing_prof["id_type"] = final_id_type
                if final_id_number:
                    existing_prof["id_number"] = final_id_number

                # Save sample image if requested
                if save_image:
                    person_dir = self.db_dir / name
                    person_dir.mkdir(parents=True, exist_ok=True)
                    sample_count = len(list(person_dir.glob("sample_*.jpg"))) + 1
                    img_path = person_dir / f"sample_{sample_count}.jpg"
                    cv2.imwrite(str(img_path), frame)

                if id_card_image is not None:
                    person_dir = self.db_dir / name
                    person_dir.mkdir(parents=True, exist_ok=True)
                    doc_path = person_dir / "id_card_doc.jpg"
                    cv2.imwrite(str(doc_path), id_card_image)
                    existing_prof["id_card_saved"] = True

                self.profiles[name] = existing_prof
                self.save_database()
                self.save_profiles()

            print(f"[FaceRecognizer] Successfully registered: {name} (Roll: {final_roll or '-'}, Samples: {len(self.database[name])})")
            return True
        except Exception as e:
            print(f"[FaceRecognizer] Error registering face: {e}")
            return False

    def save_database(self):
        """Saves embeddings database to disk."""
        try:
            with self._lock:
                with open(self.db_file, "wb") as f:
                    pickle.dump(self.database, f)
        except Exception as e:
            print(f"[FaceRecognizer] Error saving database: {e}")

    def save_profiles(self):
        """Saves user profile metadata (Name + Roll No.) to profiles.json."""
        try:
            with self._lock:
                with open(self.profiles_file, "w", encoding="utf-8") as f:
                    json.dump(self.profiles, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[FaceRecognizer] Error saving profiles: {e}")

    def load_profiles(self):
        """Loads profiles.json and ensures every user in database has an entry."""
        loaded = {}
        if self.profiles_file.exists():
            try:
                with open(self.profiles_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    loaded = data
            except Exception as e:
                print(f"[FaceRecognizer] Could not load profiles.json ({e})")

        for name in self.database.keys():
            if name not in loaded or not isinstance(loaded[name], dict):
                loaded[name] = {"name": name, "roll_no": ""}
            else:
                loaded[name]["name"] = name
                loaded[name]["roll_no"] = str(loaded[name].get("roll_no", "") or "").strip()

        self.profiles = loaded
        self.save_profiles()

    def load_database(self):
        """Loads database from disk or builds from face images if present."""
        if self.db_file.exists():
            try:
                with open(self.db_file, "rb") as f:
                    self.database = pickle.load(f)
                self.load_profiles()
                return
            except Exception as e:
                print(f"[FaceRecognizer] Could not load pkl database ({e}), scanning directories...")

        self.reload_from_folders()

    def reload_from_folders(self):
        """
        Scans faces_db directory for image files:
        Supports:
        - faces_db/John_Doe.jpg
        - faces_db/Rahul/1.jpg, faces_db/Rahul/2.jpg
        """
        with self._lock:
            self.database = {}
            for item in self.db_dir.iterdir():
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                    person_name = item.stem
                    self._process_and_add_image(str(item), person_name)
                elif item.is_dir():
                    person_name = item.name
                    for img_file in item.iterdir():
                        if img_file.is_file() and img_file.suffix.lower() in IMAGE_EXTENSIONS:
                            self._process_and_add_image(str(img_file), person_name)

            self.save_database()
            self.load_profiles()
            print(f"[FaceRecognizer] Database reloaded! {len(self.database)} people registered.")

    def _process_and_add_image(self, image_path: str, person_name: str):
        img = cv2.imread(image_path)
        if img is None:
            return
        faces = self.detector.detect(img)
        if not faces:
            print(f"[FaceRecognizer] Warning: No face detected in {image_path}")
            return
        face = faces[0]
        emb = self.extract_embedding(img, face.landmarks)
        if emb is None:
            return
        if person_name not in self.database:
            self.database[person_name] = []
        self.database[person_name].append(emb)

    def get_avatar_path(self, name: str) -> Path | None:
        """Returns the first stored image path for a registered person."""
        person_dir = self.db_dir / name
        if person_dir.is_dir():
            for img_file in sorted(person_dir.iterdir()):
                if img_file.is_file() and img_file.suffix.lower() in IMAGE_EXTENSIONS:
                    return img_file
        for ext in IMAGE_EXTENSIONS:
            candidate = self.db_dir / f"{name}{ext}"
            if candidate.is_file():
                return candidate
        return None

    def list_users_with_profiles(self) -> list[dict]:
        """Returns list of registered users with roll_no, ID metadata, and sample counts."""
        with self._lock:
            users = []
            for name, embs in sorted(self.database.items(), key=lambda kv: kv[0].lower()):
                prof = self.profiles.get(name, {})
                users.append({
                    "name": name,
                    "roll_no": self.get_roll_no(name),
                    "id_type": str(prof.get("id_type", "") or ""),
                    "id_number": str(prof.get("id_number", "") or ""),
                    "id_card_saved": bool(prof.get("id_card_saved", False)),
                    "samples": len(embs),
                })
            return users

    def delete_person(self, name: str) -> bool:
        """Deletes a person from the database and profiles."""
        with self._lock:
            if name in self.database:
                del self.database[name]
                self.profiles.pop(name, None)
                self.save_database()
                self.save_profiles()
                person_dir = self.db_dir / name
                if person_dir.exists():
                    shutil.rmtree(person_dir)
                return True
            return False
