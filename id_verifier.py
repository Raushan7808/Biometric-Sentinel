"""
id_verifier.py - ID Card vs Live Video eKYC Cross-Verification Engine
Compares the photo on an ID card (Passport, Aadhaar, DL, Badge) with a live webcam
stream or selfie, while enforcing multi-layer anti-spoofing to prevent presentation attacks.
"""

import cv2
import numpy as np
from anti_spoofing import AntiSpoofingEngine, AntiSpoofResult
from face_recognizer import FaceRecognizerEngine


class IDVerificationResult:
    def __init__(
        self,
        verdict: str,               # 'VERIFIED_MATCH', 'SPOOF_ATTACK', 'BIOMETRIC_MISMATCH', 'NO_FACE'
        is_live_person: bool,
        is_matched: bool,
        similarity: float,
        match_percentage: float,
        spoof_result: AntiSpoofResult | None,
        id_face_crop: np.ndarray | None,
        live_face_crop: np.ndarray | None,
        message: str
    ):
        self.verdict = verdict
        self.is_live_person = is_live_person
        self.is_matched = is_matched
        self.similarity = similarity
        self.match_percentage = match_percentage
        self.spoof_result = spoof_result
        self.id_face_crop = id_face_crop
        self.live_face_crop = live_face_crop
        self.message = message

    def __repr__(self):
        return f"<IDVerificationResult verdict='{self.verdict}' live={self.is_live_person} match={self.is_matched} sim={self.similarity:.3f}>"


class IDCardVerifier:
    def __init__(self, spoof_engine: AntiSpoofingEngine = None, recognizer_engine: FaceRecognizerEngine = None):
        self.spoof_engine = spoof_engine or AntiSpoofingEngine(real_threshold=0.42, use_cpu=True)
        self.recognizer_engine = recognizer_engine or FaceRecognizerEngine(recognition_threshold=0.45, use_cpu=True)

    def _detect_face_with_orientation(self, id_image: np.ndarray):
        """
        Attempts face detection on the ID card, upscaling small scans and falling back
        to 90/270/180-degree rotations if the card image was uploaded sideways.
        Returns (oriented_image, primary_face) or (id_image, None).
        """
        if id_image is None or id_image.size == 0:
            return id_image, None

        candidates = [id_image]
        h, w = id_image.shape[:2]
        if min(h, w) < 420:
            scale = 480.0 / max(1, min(h, w))
            candidates.append(cv2.resize(id_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC))

        for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
            candidates.append(cv2.rotate(id_image, rot))

        for cand in candidates:
            faces = self.recognizer_engine.detect_faces(cand)
            if faces:
                primary = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                return cand, primary

        return id_image, None

    def extract_id_face_full(self, id_image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, list | None, np.ndarray | None, object | None]:
        """
        Detects and extracts the primary face from an ID card image (handling small/rotated cards).
        Returns:
            face_crop, embedding, bbox, oriented_image, face_obj
        """
        oriented_img, primary_face = self._detect_face_with_orientation(id_image)
        if primary_face is None:
            return None, None, None, None, None

        x1, y1, x2, y2 = [int(v) for v in primary_face.bbox]
        h, w = oriented_img.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w - 1, x2)
        y2 = min(h - 1, y2)

        face_crop = oriented_img[y1:y2, x1:x2].copy()
        embedding = self.recognizer_engine.extract_embedding(oriented_img, primary_face.landmarks)
        return face_crop, embedding, [x1, y1, x2, y2], oriented_img, primary_face

    def extract_id_face(self, id_image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, list | None]:
        """
        Detects and extracts the primary face from an ID card image.
        Returns:
            face_crop: Cropped face BGR image
            embedding: 512D ArcFace embedding
            bbox: Bounding box [x1, y1, x2, y2]
        """
        crop, emb, bbox, _, _ = self.extract_id_face_full(id_image)
        return crop, emb, bbox

    def compare_id_with_database(self, id_image: np.ndarray) -> dict:
        """
        Extracts the ID card face and compares it against the enrolled faces database.
        Returns dict with crop, bbox, embedding, and matched profile details.
        """
        crop, emb, bbox, oriented_img, face_obj = self.extract_id_face_full(id_image)
        if crop is None or emb is None:
            return {"found_face": False}

        match_res = self.recognizer_engine.match_face(emb)
        prof = {}
        if match_res.is_known:
            prof = self.recognizer_engine.profiles.get(match_res.name, {}) or {}

        return {
            "found_face": True,
            "face_crop": crop,
            "bbox": bbox,
            "embedding": emb,
            "oriented_image": oriented_img,
            "face_obj": face_obj,
            "is_known": match_res.is_known,
            "name": match_res.name,
            "roll_no": match_res.roll_no,
            "similarity": match_res.similarity,
            "similarity_percent": match_res.confidence_percent,
            "id_type": str(prof.get("id_type", "") or ""),
            "id_number": str(prof.get("id_number", "") or ""),
        }

    def verify_live_against_id(
        self,
        id_image: np.ndarray,
        live_frame: np.ndarray,
        match_threshold: float = 0.42
    ) -> IDVerificationResult:
        """
        Cross-verifies an ID card image against a live camera frame.
        Performs:
        1. ID face detection & feature extraction
        2. Live face detection
        3. Strict Multi-layer Anti-Spoofing on the live face (checks if user is holding
           an ID card photo, paper print, or phone screen to the camera)
        4. Cross-biometric facial recognition comparison
        """
        # Step 1: Extract ID card face
        id_crop, id_emb, _ = self.extract_id_face(id_image)
        if id_emb is None:
            return IDVerificationResult(
                verdict="NO_FACE_IN_ID",
                is_live_person=False,
                is_matched=False,
                similarity=0.0,
                match_percentage=0.0,
                spoof_result=None,
                id_face_crop=None,
                live_face_crop=None,
                message="No face detected in the provided ID Card image. Please upload a clear document."
            )

        # Step 2: Detect live face
        live_faces = self.recognizer_engine.detect_faces(live_frame)
        if not live_faces:
            return IDVerificationResult(
                verdict="NO_FACE_IN_LIVE",
                is_live_person=False,
                is_matched=False,
                similarity=0.0,
                match_percentage=0.0,
                spoof_result=None,
                id_face_crop=id_crop,
                live_face_crop=None,
                message="No face detected in the live video stream. Please face the camera directly."
            )

        primary_live = max(live_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        lx1, ly1, lx2, ly2 = [int(v) for v in primary_live.bbox]
        lh, lw = live_frame.shape[:2]
        live_crop = live_frame[max(0, ly1):min(lh, ly2), max(0, lx1):min(lw, lx2)].copy()

        # Step 3: Run Anti-Spoofing on Live Camera
        spoof_res = self.spoof_engine.check_liveness(live_frame, primary_live.bbox)

        # Step 4: Extract live embedding
        live_emb = self.recognizer_engine.extract_embedding(live_frame, primary_live.landmarks)
        if live_emb is None:
            similarity = 0.0
            match_pct = 0.0
        else:
            similarity = float(np.dot(id_emb, live_emb))
            # Normalize ArcFace similarity to 0-100%
            match_pct = round(min(100.0, max(0.0, (similarity - 0.15) / 0.70 * 100)), 1)

        is_matched = similarity >= match_threshold

        # Step 5: Evaluate security verdict
        if not spoof_res.is_real:
            # Spoof attempt!
            return IDVerificationResult(
                verdict="SPOOF_ATTACK",
                is_live_person=False,
                is_matched=is_matched,
                similarity=similarity,
                match_percentage=match_pct,
                spoof_result=spoof_res,
                id_face_crop=id_crop,
                live_face_crop=live_crop,
                message=f"SECURITY ALERT: Presentation Attack Detected! Type: {spoof_res.spoof_type} (Confidence: {int(spoof_res.confidence * 100)}%). Verification Rejected."
            )

        if is_matched:
            # Live person AND matches the ID card!
            return IDVerificationResult(
                verdict="VERIFIED_MATCH",
                is_live_person=True,
                is_matched=True,
                similarity=similarity,
                match_percentage=match_pct,
                spoof_result=spoof_res,
                id_face_crop=id_crop,
                live_face_crop=live_crop,
                message=f"SUCCESS: Genuine live person verified! Face matches the ID Card (Match: {match_pct}%, Liveness: {int(spoof_res.real_score * 100)}%)."
            )
        else:
            # Live person, but does NOT match the ID card!
            return IDVerificationResult(
                verdict="BIOMETRIC_MISMATCH",
                is_live_person=True,
                is_matched=False,
                similarity=similarity,
                match_percentage=match_pct,
                spoof_result=spoof_res,
                id_face_crop=id_crop,
                live_face_crop=live_crop,
                message=f"WARNING: Live person detected, but face DOES NOT MATCH the ID Card photo (Match: {match_pct}% < Required: {int(match_threshold * 100)}%)."
            )
