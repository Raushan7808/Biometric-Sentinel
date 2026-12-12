"""
app.py - Production-Ready AI Face Recognition & Anti-Spoofing Web Portal
Features:
- ID Card vs Live Video Cross-Verification (eKYC)
- Live Browser Camera Permissions & Real-Time Liveness Detection
- Multi-Layer Spoof Detection (Photo/Print Attack vs Screen Replay vs Real Person)
- Audio & Visual Security Alerts (HTML5 Web Audio API Siren / Chimes)
- 2D-FFT Moire Frequency Forensics Heatmaps
- Biometric Vault / Enrolled Database Manager
"""

import os
import time
import tempfile
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from anti_spoofing import AntiSpoofingEngine
from email_notifier import AdminEmailNotifier
from face_recognizer import FaceRecognizerEngine, FaceMatchResult
from id_verifier import IDCardVerifier, IDVerificationResult
from forensics import ForensicsEngine
from gui_utils import draw_face_annotations, UITheme

# Page Configuration
st.set_page_config(
    page_title="Biometric Sentinel | Anti-Spoofing & Face Verification",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom Cyber CSS
css_file = Path(__file__).parent / "static" / "custom.css"
if css_file.exists():
    with open(css_file, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Cache Heavy Neural Network Engines
@st.cache_resource(show_spinner="Initializing Biometric & Anti-Spoofing AI Engines...")
def load_ai_engines():
    base_dir = Path(__file__).resolve().parent
    spoof_engine = AntiSpoofingEngine(real_threshold=0.42, use_cpu=True)
    recognizer_engine = FaceRecognizerEngine(db_dir=str(base_dir / "faces_db"), recognition_threshold=0.45, use_cpu=True)
    id_verifier = IDCardVerifier(spoof_engine=spoof_engine, recognizer_engine=recognizer_engine)
    email_notifier = AdminEmailNotifier(base_dir, recognizer_engine=recognizer_engine)
    return spoof_engine, recognizer_engine, id_verifier, email_notifier


spoof_engine, recognizer_engine, id_verifier, email_notifier = load_ai_engines()


# JavaScript Audio Alert Synthesizer
def trigger_audio_alert(sound_type: str = "spoof"):
    """Synthesizes browser native Web Audio API sirens/chimes without external audio files."""
    if sound_type == "spoof":
        # Security Siren / Alarm
        js_code = """
        <script>
        (function() {
            try {
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                if (!AudioCtx) return;
                const ctx = new AudioCtx();
                
                function playTone(freq, start, duration) {
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = 'sawtooth';
                    osc.frequency.setValueAtTime(freq, ctx.currentTime + start);
                    osc.frequency.exponentialRampToValueAtTime(freq * 0.5, ctx.currentTime + start + duration);
                    gain.gain.setValueAtTime(0.2, ctx.currentTime + start);
                    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + start + duration);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(ctx.currentTime + start);
                    osc.stop(ctx.currentTime + start + duration);
                }
                playTone(850, 0, 0.25);
                playTone(600, 0.28, 0.25);
                playTone(900, 0.56, 0.3);
            } catch(e) { console.warn("Audio Alert error:", e); }
        })();
        </script>
        """
    else:
        # Affirmative Biometric Verification Chime
        js_code = """
        <script>
        (function() {
            try {
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                if (!AudioCtx) return;
                const ctx = new AudioCtx();
                
                function playNote(freq, delay) {
                    setTimeout(() => {
                        const osc = ctx.createOscillator();
                        const gain = ctx.createGain();
                        osc.type = 'sine';
                        osc.frequency.setValueAtTime(freq, ctx.currentTime);
                        gain.gain.setValueAtTime(0.15, ctx.currentTime);
                        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.3);
                        osc.connect(gain);
                        gain.connect(ctx.destination);
                        osc.start();
                        osc.stop(ctx.currentTime + 0.3);
                    }, delay);
                }
                playNote(523.25, 0);   // C5
                playNote(659.25, 120); // E5
                playNote(783.99, 240); // G5
            } catch(e) { console.warn("Chime error:", e); }
        })();
        </script>
        """
    components.html(js_code, height=0, width=0)


# Header Banner
st.markdown("""
<div class="cyber-header">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
        <div>
            <h1 class="cyber-title">🛡️ BIOMETRIC SENTINEL</h1>
            <div class="cyber-subtitle">Advanced Multi-Layer Silent Anti-Spoofing & eKYC Verification Portal</div>
        </div>
        <div style="text-align: right; margin-top: 8px;">
            <span class="badge-tag badge-green">CORE: ACTIVE</span>
            <span class="badge-tag badge-blue">DUAL MINIFASNET</span>
            <span class="badge-tag badge-blue">ARCFACE 512D</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# Sidebar Navigation
with st.sidebar:
    st.markdown("### 🎛️ Navigation & Control")
    nav_option = st.radio(
        "Select Operation Mode:",
        [
            "🔴 Continuous Live Video Sentinel (Webcam Stream)",
            "🪪 eKYC: ID Card vs Live Video",
            "📸 Snapshot Liveness Scanner",
            "🔬 Forensics Media Lab",
            "🗄️ Biometric Vault (Database)",
            "⚙️ Security Threshold Settings"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown("### System Telemetry")
    enrolled_count = len(recognizer_engine.database)
    st.metric("Enrolled Biometric Profiles", f"{enrolled_count} Users")

    sound_enabled = st.checkbox("🔊 Enable Web Audio Alerts", value=True)
    st.markdown("---")
    st.info("💡 **Anti-Spoofing Defense Layers:**\n1. Global Context (MiniFASNet V2)\n2. Micro-Texture (MiniFASNet V1SE)\n3. 2D-FFT Screen Moire\n4. YCrCb Skin Chrominance")


# Helper to decode uploaded image
def decode_image_upload(uploaded_file) -> np.ndarray | None:
    if uploaded_file is None:
        return None
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


# =========================================================================
# TAB 0: CONTINUOUS REAL-TIME VIDEO SENTINEL (WEBCAM STREAM)
# =========================================================================
if nav_option == "🔴 Continuous Live Video Sentinel (Webcam Stream)":
    st.markdown("## 🔴 Continuous Real-Time Video Sentinel")
    st.write("Detects **Photos**, **Screen Replays**, and **Real Persons** in real-time video, draws futuristic HUD corner brackets, and triggers audible security sirens.")

    mode_choice = st.radio(
        "Choose Your Live Streaming Mode:",
        [
            "🖥️ Direct Hardware Stream (Instant 30 FPS - ZERO BROWSER PERMISSION NEEDED)",
            "🌐 Browser WebRTC Camera Stream (Chrome Permission Pop-Up at localhost:5000)"
        ],
        horizontal=True
    )

    if mode_choice.startswith("🖥️ Direct Hardware Stream"):
        st.markdown("### 🖥️ Direct Hardware Real-Time Video Stream")
        st.caption("✅ Reads directly from your webcam hardware using OpenCV. 100% immune to Chrome iframe and browser permission issues!")

        run_direct_stream = st.toggle("▶ START LIVE CAMERA STREAM", value=False)
        st_frame_container = st.empty()

        if run_direct_stream:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            while run_direct_stream:
                ret, frame = cap.read()
                if not ret or frame is None:
                    st.error("⚠️ Failed to capture from camera. Make sure no other app is using it.")
                    break

                # Flip horizontally for natural mirror selfie view BEFORE detection and drawing text
                frame = cv2.flip(frame, 1)

                faces = recognizer_engine.detect_faces(frame)
                if not faces:
                    spoof_engine.reset_trackers()
                has_spoof = False
                for face in faces:
                    bbox = [int(v) for v in face.bbox]
                    face_id = spoof_engine.match_face_id(bbox)
                    sp = spoof_engine.check_liveness(frame, bbox, face_id=face_id)
                    emb = recognizer_engine.extract_embedding(frame, face.landmarks)
                    m_res = recognizer_engine.match_face(emb)
                    if not sp.is_real:
                        has_spoof = True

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

                if has_spoof and sound_enabled:
                    now_t = time.time()
                    if now_t - st.session_state.get("last_spoof_sound", 0.0) > 3.0:
                        st.session_state["last_spoof_sound"] = now_t
                        trigger_audio_alert("spoof")

                st_frame_container.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                time.sleep(0.03)

            cap.release()

    else:
        st.markdown("### 🌐 Browser WebRTC Camera Stream (Chrome Permission Pop-Up)")
        st.markdown("""
        Chrome restricts camera pop-up dialogs inside `iframe` containers. To get the **Native Chrome Camera Permission Pop-Up**:
        1. Open the dedicated portal at: <a href="http://localhost:5000" target="_blank" style="color: #00f0ff; font-weight: bold; font-size: 16px;">http://localhost:5000 ↗</a>
        2. When prompted by Chrome, click <strong>'Allow'</strong>.
        """, unsafe_allow_html=True)

        st.markdown("""
        <a href="http://localhost:5000" target="_blank" style="text-decoration: none;">
            <button style="width: 100%; background: linear-gradient(135deg, #00f0ff, #0088cc); color: #050a12; border: none; padding: 14px 20px; font-family: 'Orbitron', sans-serif; font-size: 14px; font-weight: 800; border-radius: 8px; cursor: pointer; box-shadow: 0 0 20px rgba(0,240,255,0.5); margin: 12px 0;">
                🌐 OPEN FULLSCREEN PORTAL WITH CHROME PERMISSION POP-UP (http://localhost:5000) ↗
            </button>
        </a>
        """, unsafe_allow_html=True)

        # Chrome Unblock Steps
        with st.expander("🛠️ How to Unblock Camera in Chrome if the pop-up does not show:"):
            st.markdown("""
            1. Look at the Chrome address bar at the top: `http://localhost:5000` (or `http://localhost:8501`).
            2. Click the **🎚️ Settings / Tune icon** (or 📷 icon) on the far-left of the address bar.
            3. Change **Camera** from *Block* to **Allow**.
            4. Reload the page!
            """)

        # Embed portal
        st.markdown("""
        <div style="border: 2px solid rgba(0, 240, 255, 0.4); border-radius: 14px; overflow: hidden; box-shadow: 0 8px 32px rgba(0,0,0,0.6);">
            <iframe src="http://localhost:5000" width="100%" height="860px" style="border: none;" allow="camera; microphone; autoplay; display-capture"></iframe>
        </div>
        """, unsafe_allow_html=True)


# =========================================================================
# TAB 1: eKYC - ID CARD VS LIVE VIDEO VERIFICATION
# =========================================================================
elif nav_option == "🪪 eKYC: ID Card vs Live Video":
    st.markdown("## 🪪 ID Card vs Live Video Cross-Verification (eKYC)")
    st.write("Verifies whether the person standing in front of the camera is a **genuine live human** matching the photo on an ID document (Aadhaar, Passport, Driving License, Employee Badge). Prevents fraudsters from holding up ID photos or phone video replays.")

    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        st.markdown("### 1. Upload ID Document")
        id_file = st.file_uploader(
            "Upload ID Card Photo (JPEG, PNG, WEBP):",
            type=["jpg", "jpeg", "png", "webp"],
            key="id_card_uploader"
        )
        id_image = None
        if id_file:
            id_image = decode_image_upload(id_file)
            st.image(cv2.cvtColor(id_image, cv2.COLOR_BGR2RGB), caption="Uploaded ID Document", use_container_width=True)

            # Auto detect face in ID & compare against Biometric Vault database
            db_info = id_verifier.compare_id_with_database(id_image)
            if db_info.get("found_face"):
                id_crop = db_info["face_crop"]
                st.success("✅ Facial portrait extracted from ID Document.")

                c_id1, c_id2 = st.columns([1, 1.4])
                with c_id1:
                    st.image(cv2.cvtColor(id_crop, cv2.COLOR_BGR2RGB), caption="Extracted ID Portrait", width=130)
                with c_id2:
                    if db_info["is_known"]:
                        st.markdown(f"**✅ Matched in Database:** `{db_info['name']}`")
                        st.write(f"**Similarity:** `{db_info['similarity_percent']}%`")
                        st.write(f"**Roll No.:** `{db_info['roll_no'] or 'Not Set'}`")
                        if db_info.get("id_type") or db_info.get("id_number"):
                            st.write(f"**Saved ID:** `{db_info.get('id_type', '')} {db_info.get('id_number', '')}`")
                        av_path = recognizer_engine.get_avatar_path(db_info["name"])
                        if av_path and av_path.is_file():
                            st.image(str(av_path), caption="Database Profile Photo", width=90)
                    else:
                        st.warning(f"⚠️ Not Found in Database (Closest Match: {db_info['similarity_percent']}%)")

                with st.expander("💾 Save / Update ID Card Information in Database", expanded=not db_info["is_known"]):
                    id_name_in = st.text_input(
                        "Full Name *",
                        value=db_info["name"] if db_info["is_known"] else "",
                        key="ekyc_save_name",
                        placeholder="e.g. Raushan Ray"
                    )
                    id_roll_in = st.text_input(
                        "Roll No. / Reg ID",
                        value=db_info["roll_no"] if db_info["is_known"] else "",
                        key="ekyc_save_roll",
                        placeholder="e.g. 1/23/SET/BCS/491"
                    )
                    id_types = ["Student ID", "Aadhaar Card", "Employee Badge", "PAN Card", "Driving License", "Passport", "Other ID"]
                    curr_type = db_info.get("id_type", "")
                    type_idx = id_types.index(curr_type) if curr_type in id_types else 0
                    id_type_in = st.selectbox("ID Card Type", id_types, index=type_idx, key="ekyc_save_type")
                    id_num_in = st.text_input(
                        "ID Number",
                        value=db_info.get("id_number", ""),
                        key="ekyc_save_num",
                        placeholder="e.g. ID-987654"
                    )
                    if st.button("💾 SAVE ID & INFO TO DATABASE", key="ekyc_save_btn", use_container_width=True):
                        if not id_name_in.strip():
                            st.error("Please enter Full Name!")
                        else:
                            ok_save = recognizer_engine.register_face(
                                name=id_name_in.strip(),
                                frame=db_info["oriented_image"],
                                landmarks=db_info["face_obj"].landmarks,
                                save_image=True,
                                roll_no=id_roll_in.strip(),
                                id_type=id_type_in,
                                id_number=id_num_in.strip(),
                                id_card_image=db_info["oriented_image"],
                            )
                            if ok_save:
                                if sound_enabled:
                                    trigger_audio_alert("real")
                                st.success(f"✅ Saved '{id_name_in.strip()}' & ID card info to database!")
                                time.sleep(0.8)
                                st.rerun()
                            else:
                                st.error("Failed to save ID information.")
            else:
                st.error("⚠️ No clear face detected in the ID Card image! Please upload a clearer photo.")

    with col2:
        st.markdown("### 2. Live Camera Verification")
        st.write("Take a live capture using your webcam (Browser will prompt for camera permission):")

        live_cam_input = st.camera_input("📸 Take Live Snapshot for Verification", key="ekyc_camera")
        live_file_upload = st.file_uploader("Or Upload Live Selfie / Video Frame for testing:", type=["jpg", "jpeg", "png"], key="ekyc_selfie_upload")

        live_image = None
        if live_cam_input:
            live_image = decode_image_upload(live_cam_input)
        elif live_file_upload:
            live_image = decode_image_upload(live_file_upload)

        if live_image is not None:
            st.image(cv2.cvtColor(live_image, cv2.COLOR_BGR2RGB), caption="Live Verification Capture", use_container_width=True)

    st.markdown("---")
    verify_btn = st.button("🚀 EXECUTE BIOMETRIC CROSS-VERIFICATION", use_container_width=True)

    if verify_btn:
        if id_image is None or live_image is None:
            st.warning("⚠️ Please provide BOTH an ID Document and a Live Camera snapshot before verifying!")
        else:
            with st.spinner("Analyzing presentation liveness, Fourier frequencies, and facial biometrics..."):
                res = id_verifier.verify_live_against_id(id_image, live_image)

            # Display Alert Verdict
            if res.verdict == "VERIFIED_MATCH":
                if sound_enabled:
                    trigger_audio_alert("real")
                st.markdown(f"""
                <div class="alert-real">
                    <div class="alert-title">
                        <span>✅</span> ACCESS GRANTED: IDENTITY VERIFIED
                    </div>
                    <div class="alert-desc">
                        {res.message}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            elif res.verdict == "SPOOF_ATTACK":
                if sound_enabled:
                    trigger_audio_alert("spoof")
                st.markdown(f"""
                <div class="alert-spoof">
                    <div class="alert-title">
                        <span>🚨</span> SECURITY ALERT: PRESENTATION ATTACK DETECTED
                    </div>
                    <div class="alert-desc">
                        {res.message}<br>
                        <strong>Attack Vector:</strong> {res.spoof_result.spoof_type} (Confidence: {int(res.spoof_result.confidence * 100)}%)<br>
                        <strong>Action Taken:</strong> Biometric authentication locked. Access BLOCKED.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            elif res.verdict == "BIOMETRIC_MISMATCH":
                if sound_enabled:
                    trigger_audio_alert("spoof")
                st.markdown(f"""
                <div class="alert-warning">
                    <div class="alert-title">
                        <span>⚠️</span> FRAUD WARNING: BIOMETRIC IDENTITY MISMATCH
                    </div>
                    <div class="alert-desc">
                        {res.message}<br>
                        <strong>Liveness Status:</strong> Genuine Live Human (Liveness: {int(res.spoof_result.real_score * 100)}%)<br>
                        <strong>Match Confidence:</strong> {res.match_percentage}% (Required: 42%). Face does not match the ID holder!
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.error(res.message)

            # Side by side visual breakdown
            st.markdown("### 🔍 Biometric Comparison & Forensic Breakdown")
            c_left, c_mid, c_right = st.columns([1, 1, 1])

            with c_left:
                st.markdown("<div class='comparison-box'>", unsafe_allow_html=True)
                st.markdown("**ID Card Face Portrait**")
                if res.id_face_crop is not None:
                    st.image(cv2.cvtColor(res.id_face_crop, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.markdown("<span class='badge-tag badge-blue'>Document Profile</span></div>", unsafe_allow_html=True)

            with c_mid:
                st.markdown("<div class='comparison-box'>", unsafe_allow_html=True)
                st.markdown("**Live Camera Capture**")
                if res.live_face_crop is not None:
                    st.image(cv2.cvtColor(res.live_face_crop, cv2.COLOR_BGR2RGB), use_container_width=True)
                badge_class = "badge-green" if res.is_live_person else "badge-red"
                st.markdown(f"<span class='badge-tag {badge_class}'>{'Live 3D Face' if res.is_live_person else 'Spoof Attack'}</span></div>", unsafe_allow_html=True)

            with c_right:
                st.markdown("<div class='comparison-box'>", unsafe_allow_html=True)
                st.markdown("**2D-FFT Frequency Spectrum**")
                if res.live_face_crop is not None:
                    fft_img, m_ratio = ForensicsEngine.generate_fft_spectrum_image(res.live_face_crop)
                    st.image(cv2.cvtColor(fft_img, cv2.COLOR_BGR2RGB), use_container_width=True)
                    st.caption(f"Moire Ratio: {m_ratio:.3f}")
                st.markdown("<span class='badge-tag badge-blue'>Forensic Map</span></div>", unsafe_allow_html=True)

            # Metric Cards
            st.markdown("### 📊 Verification Metrics")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">Cross-Match Score</div>
                    <div class="metric-card-value" style="color: {'#00ff88' if res.is_matched else '#ffaa00'};">{res.match_percentage}%</div>
                </div>
                """, unsafe_allow_html=True)

            with m2:
                liveness_val = int(res.spoof_result.real_score * 100) if res.spoof_result else 0
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">Live Human Probability</div>
                    <div class="metric-card-value" style="color: {'#00ff88' if res.is_live_person else '#ff2255'};">{liveness_val}%</div>
                </div>
                """, unsafe_allow_html=True)

            with m3:
                photo_spoof = int(res.spoof_result.details.get('p_print', 0) * 100) if res.spoof_result else 0
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">Photo / Print Spoof Risk</div>
                    <div class="metric-card-value">{photo_spoof}%</div>
                </div>
                """, unsafe_allow_html=True)

            with m4:
                screen_spoof = int(res.spoof_result.details.get('p_screen', 0) * 100) if res.spoof_result else 0
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-card-title">Screen Replay Spoof Risk</div>
                    <div class="metric-card-value">{screen_spoof}%</div>
                </div>
                """, unsafe_allow_html=True)


# =========================================================================
# TAB 2: SNAPSHOT LIVENESS SCANNER
# =========================================================================
elif nav_option == "📸 Snapshot Liveness Scanner":
    st.markdown("## 📸 Snapshot Liveness & Recognition Scanner")
    st.write("Scan faces directly using your browser camera. Evaluates presentation attacks in real-time, displays glowing biometric corner brackets, and triggers security alarms.")

    col_cam, col_info = st.columns([1.2, 0.8], gap="medium")

    with col_cam:
        cam_snap = st.camera_input("Live Webcam Feed (Click to scan)", key="live_scanner_feed")

    with col_info:
        st.markdown("### 📋 Scanner Instructions")
        st.write("""
        1. **Live Person Test:** Look directly at the webcam. System will classify as **`REAL PERSON`** (Green) and recognize registered name.
        2. **Photo Spoof Test:** Hold up a printed photo or ID card facing the camera. System will flag **`SPOOF: Photo Attack`** (Red Alert).
        3. **Screen Video Replay Test:** Play a video on your smartphone and show the screen to the camera. System will detect Moire patterns and flag **`SPOOF: Screen Replay`**.
        """)

    if cam_snap:
        frame = decode_image_upload(cam_snap)
        if frame is not None:
            faces = recognizer_engine.detect_faces(frame)

            annotated_frame = frame.copy()
            detected_count = len(faces)

            has_spoof = False
            has_real = False

            for face in faces:
                spoof_res = spoof_engine.check_liveness(frame, face.bbox)
                emb = recognizer_engine.extract_embedding(frame, face.landmarks)
                match_res = recognizer_engine.match_face(emb)
                if spoof_res.is_real:
                    has_real = True
                else:
                    has_spoof = True

                email_notifier.handle_detection(
                    frame=frame,
                    bbox=[int(v) for v in face.bbox],
                    is_real=spoof_res.is_real,
                    spoof_type=spoof_res.spoof_type,
                    real_score=spoof_res.real_score,
                    spoof_confidence=spoof_res.confidence,
                    name=match_res.name,
                    roll_no=match_res.roll_no,
                    is_known=match_res.is_known,
                    similarity_percent=match_res.confidence_percent,
                )

                draw_face_annotations(annotated_frame, face.bbox, spoof_res, match_res, show_debug=True)

            st.markdown("---")
            if has_spoof:
                if sound_enabled:
                    trigger_audio_alert("spoof")
                st.markdown("""
                <div class="alert-spoof">
                    <div class="alert-title">🚨 PRESENTATION ATTACK DETECTED IN CAMERA FEED</div>
                    <div class="alert-desc">An illegitimate spoofing attempt (Photo or Screen Video) has been intercepted. Access has been denied!</div>
                </div>
                """, unsafe_allow_html=True)
            elif has_real:
                if sound_enabled:
                    trigger_audio_alert("real")
                st.markdown("""
                <div class="alert-real">
                    <div class="alert-title">✅ GENUINE LIVE HUMAN CONFIRMED</div>
                    <div class="alert-desc">Biometric liveness passed all multi-layer neural network checks.</div>
                </div>
                """, unsafe_allow_html=True)

            col_res1, col_res2 = st.columns([1.2, 0.8])
            with col_res1:
                st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), caption="Biometric Scan Result", use_container_width=True)

            with col_res2:
                st.markdown("### 🔬 Scan Diagnostics")
                if faces:
                    primary = faces[0]
                    sp_res = spoof_engine.check_liveness(frame, primary.bbox)
                    crop = frame[int(primary.bbox[1]):int(primary.bbox[3]), int(primary.bbox[0]):int(primary.bbox[2])]
                    fft_img, m_ratio = ForensicsEngine.generate_fft_spectrum_image(crop)

                    st.image(cv2.cvtColor(fft_img, cv2.COLOR_BGR2RGB), caption="2D-FFT Moire Spectrum", use_container_width=True)
                    st.write(f"**Classification:** `{sp_res.spoof_type}`")
                    st.write(f"**Live Score:** `{sp_res.real_score * 100:.1f}%`")
                    st.write(f"**Screen Attack Risk:** `{sp_res.details.get('p_screen', 0) * 100:.1f}%`")
                    st.write(f"**Print Attack Risk:** `{sp_res.details.get('p_print', 0) * 100:.1f}%`")
                    st.write(f"**Moire Energy Ratio:** `{m_ratio:.3f}`")
                else:
                    st.info("No face detected in the frame.")


# =========================================================================
# TAB 3: FORENSICS MEDIA LAB (IMAGE & VIDEO AUDIT)
# =========================================================================
elif nav_option == "🔬 Forensics Media Lab":
    st.markdown("## 🔬 Forensics Media Lab (Image & Video Audit)")
    st.write("Upload static image files or recorded video clips to run deep anti-spoofing diagnostics, 2D Fast Fourier Transform (FFT) frequency analysis, and chrominance skin dispersion.")

    audit_type = st.radio("Select Media Type:", ["Static Image (.jpg, .png, .webp)", "Video Clip (.mp4, .avi, .mov)"], horizontal=True)

    if audit_type.startswith("Static Image"):
        up_img = st.file_uploader("Upload Image to Audit:", type=["jpg", "jpeg", "png", "webp"])
        if up_img:
            img = decode_image_upload(up_img)
            faces = recognizer_engine.detect_faces(img)
            st.write(f"**Faces Detected:** {len(faces)}")

            res_img = img.copy()
            for face in faces:
                sp = spoof_engine.check_liveness(img, face.bbox)
                emb = recognizer_engine.extract_embedding(img, face.landmarks)
                m_res = recognizer_engine.match_face(emb)
                draw_face_annotations(res_img, face.bbox, sp, m_res, show_debug=True)

            c1, c2 = st.columns([1.2, 0.8])
            with c1:
                st.image(cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB), caption="Audited Output", use_container_width=True)
            with c2:
                if faces:
                    f0 = faces[0]
                    sp0 = spoof_engine.check_liveness(img, f0.bbox)
                    crop0 = img[int(f0.bbox[1]):int(f0.bbox[3]), int(f0.bbox[0]):int(f0.bbox[2])]
                    fft_img, m_ratio = ForensicsEngine.generate_fft_spectrum_image(crop0)
                    skin_ratio, is_atypical = ForensicsEngine.analyze_chrominance_skin(crop0)

                    st.markdown("### Forensic Findings")
                    st.image(cv2.cvtColor(fft_img, cv2.COLOR_BGR2RGB), caption="2D-FFT Heatmap", width=180)
                    st.write(f"- **Verdict:** `{sp0.spoof_type}`")
                    st.write(f"- **Liveness Confidence:** `{sp0.real_score * 100:.1f}%`")
                    st.write(f"- **Moire Frequency Index:** `{m_ratio:.3f}`")
                    st.write(f"- **YCrCb Skin Ratio:** `{skin_ratio * 100:.1f}%` ({'Atypical Screen Spectrum' if is_atypical else 'Natural Skin'})")

    else:
        up_vid = st.file_uploader("Upload Video File:", type=["mp4", "avi", "mov"])
        if up_vid:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(up_vid.read())
            tfile.close()

            cap = cv2.VideoCapture(tfile.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            st.info(f"Video Loaded: {total_frames} frames @ {fps:.1f} FPS")

            frame_slider = st.slider("Scrub to Frame Index:", 0, max(0, total_frames - 1), 0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_slider)
            ret, v_frame = cap.read()
            cap.release()

            if ret and v_frame is not None:
                v_faces = recognizer_engine.detect_faces(v_frame)
                v_res = v_frame.copy()
                for vf in v_faces:
                    sp = spoof_engine.check_liveness(v_frame, vf.bbox)
                    emb = recognizer_engine.extract_embedding(v_frame, vf.landmarks)
                    m_res = recognizer_engine.match_face(emb)
                    draw_face_annotations(v_res, vf.bbox, sp, m_res, show_debug=True)

                st.image(cv2.cvtColor(v_res, cv2.COLOR_BGR2RGB), caption=f"Frame #{frame_slider} Audit", use_container_width=True)


# =========================================================================
# TAB 4: BIOMETRIC VAULT (DATABASE MANAGER)
# =========================================================================
elif nav_option == "🗄️ Biometric Vault (Database)":
    st.markdown("## 🗄️ Biometric Vault & Enrolled Person Database")
    st.write("Manage enrolled individuals, register new faces with ID documents or live camera, and inspect 512D ArcFace embeddings.")

    tab_list, tab_enroll = st.tabs(["👥 Enrolled Person Directory", "➕ Enroll New Person"])

    with tab_list:
        if not recognizer_engine.database:
            st.info("No biometric profiles enrolled yet. Use the 'Enroll New Person' tab to register users.")
        else:
            st.write(f"Total Enrolled Users: **{len(recognizer_engine.database)}**")
            for name, embs in list(recognizer_engine.database.items()):
                roll_val = recognizer_engine.get_roll_no(name)
                c_a, c_b, c_c = st.columns([2, 1, 1])
                with c_a:
                    prof_meta = recognizer_engine.profiles.get(name, {})
                    id_t = prof_meta.get("id_type", "")
                    id_n = prof_meta.get("id_number", "")
                    roll_disp = f" | Roll No: `{roll_val}`" if roll_val else ""
                    id_disp = f" | {id_t}: `{id_n}`" if (id_t or id_n) else ""
                    st.markdown(f"**👤 {name}**{roll_disp}{id_disp} ({len(embs)} biometric vector{'s' if len(embs) > 1 else ''})")
                with c_b:
                    new_roll = st.text_input("Roll No.", value=roll_val, key=f"roll_{name}", label_visibility="collapsed", placeholder="Roll No.")
                    if st.button("Save Roll", key=f"save_roll_{name}"):
                        recognizer_engine.update_user_profile(name, roll_no=new_roll)
                        st.success(f"Updated Roll No. for {name}")
                        st.rerun()
                with c_c:
                    if st.button(f"🗑️ Delete", key=f"del_{name}"):
                        recognizer_engine.delete_person(name)
                        st.success(f"Deleted {name}!")
                        st.rerun()
                st.markdown("---")

    with tab_enroll:
        st.markdown("### Enroll New User")
        enroll_name = st.text_input("Person Full Name:", placeholder="e.g. Rahul Sharma")
        enroll_roll = st.text_input("Roll No.:", placeholder="e.g. 101")
        enroll_method = st.radio("Enrollment Source:", ["Upload Portrait / ID Photo", "Live Webcam Capture"], horizontal=True)

        enroll_img = None
        if enroll_method == "Upload Portrait / ID Photo":
            en_file = st.file_uploader("Upload Face Image:", type=["jpg", "jpeg", "png", "webp"], key="enroll_upload")
            if en_file:
                enroll_img = decode_image_upload(en_file)
        else:
            en_cam = st.camera_input("Take Enrollment Snapshot:", key="enroll_cam")
            if en_cam:
                enroll_img = decode_image_upload(en_cam)

        if enroll_img is not None:
            st.image(cv2.cvtColor(enroll_img, cv2.COLOR_BGR2RGB), caption="Enrollment Preview", width=250)
            if st.button("💾 SAVE TO BIOMETRIC DATABASE", use_container_width=True):
                if not enroll_name.strip():
                    st.error("Please enter a person name!")
                else:
                    e_faces = recognizer_engine.detect_faces(enroll_img)
                    if not e_faces:
                        st.error("No face detected in the image!")
                    else:
                        # Check liveness to prevent registering spoofs
                        sp_check = spoof_engine.check_liveness(enroll_img, e_faces[0].bbox)
                        if not sp_check.is_real and enroll_method == "Live Webcam Capture":
                            st.error(f"Cannot register spoof attack ({sp_check.spoof_type})! Must be a real living person.")
                        else:
                            success = recognizer_engine.register_face(enroll_name.strip(), enroll_img, e_faces[0].landmarks, save_image=True, roll_no=enroll_roll.strip())
                            if success:
                                if sound_enabled:
                                    trigger_audio_alert("real")
                                st.success(f"✅ Successfully enrolled '{enroll_name.strip()}' into the Biometric Vault!")
                                time.sleep(1)
                                st.rerun()


# =========================================================================
# TAB 5: SECURITY SETTINGS & THRESHOLD TUNING
# =========================================================================
elif nav_option == "⚙️ Security Threshold Settings":
    st.markdown("## ⚙️ Security Threshold Settings")
    st.write("Tune sensitive neural network decision boundaries and presentation attack tolerances.")

    col_s1, col_s2 = st.columns(2, gap="large")

    with col_s1:
        st.markdown("### 🛡️ Anti-Spoofing Sensitivity")
        live_thresh = st.slider(
            "Liveness Acceptance Threshold (Probability):",
            min_value=0.25,
            max_value=0.90,
            value=0.42,
            step=0.05,
            help="Higher value requires stricter proof of genuine human skin texture before granting REAL status."
        )
        spoof_engine.real_threshold = live_thresh
        st.caption(f"Current Real Threshold: **{int(live_thresh * 100)}%**")

    with col_s2:
        st.markdown("### 🎯 ArcFace Facial Match Threshold")
        match_thresh = st.slider(
            "Cosine Similarity Threshold:",
            min_value=0.30,
            max_value=0.75,
            value=0.45,
            step=0.01,
            help="Optimal ArcFace threshold is 0.42 - 0.48. Higher value requires tighter facial alignment match."
        )
        recognizer_engine.recognition_threshold = match_thresh
        st.caption(f"Current Match Threshold: **{match_thresh:.2f}**")

    st.markdown("---")
    st.success("✅ Settings updated in real-time for the active runtime session.")
