# 🛡️ Biometric Sentinel

### AI-Powered Face Recognition, Silent Anti-Spoofing & eKYC Verification

![Python](https://img.shields.io/badge/Python-Computer%20Vision-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white)
![AI](https://img.shields.io/badge/AI-Deep%20Learning-7C3AED)
![Status](https://img.shields.io/badge/Status-Academic%20Prototype-orange)

**Developer:** [Raushan Kumar Ray](https://github.com/Raushan146)  
**Education:** B.Tech Computer Science & Engineering (Artificial Intelligence & Machine Learning)  
**Institution:** Manav Rachna International Institute of Research and Studies

## Contents

- [Overview](#1-project-overview) · [Objectives](#2-objectives) · [Features](#3-key-features)
- [Architecture and workflow diagrams](#4-system-architecture) · [AI models](#5-ai-models-and-techniques) · [Mathematics](#6-mathematical-foundation)
- [Technology stack](#7-technology-stack) · [Project structure](#8-project-structure) · [Setup and usage](#9-installation-and-local-setup)
- [Demo](#10-screenshots-and-demonstration) · [Testing](#11-testing-and-evaluation) · [Security](#12-security-privacy-and-limitations)
- [Future enhancements](#13-future-enhancements) · [Developer](#14-developer) · [Credits](#15-references-and-credits)

## 1. Project Overview

Biometric Sentinel is an AI-powered biometric authentication prototype that combines face detection, face recognition, passive liveness detection, document-to-face matching and security monitoring. It is designed to distinguish genuine facial presentations from printed photographs and screen replay attacks before making an identity decision.

The project integrates SCRFD, ArcFace, two MiniFASNet models, frequency-domain image analysis and temporal score smoothing. It includes a browser-based interface, a real-time OpenCV desktop application, a biometric enrollment utility, a media forensics module and configurable email notifications.

This is an academic and portfolio project, not a certified identity verification or production security service.

## 2. Objectives

- Detect faces in live camera frames and uploaded media.
- Estimate liveness and identify potential print or screen replay attacks without requiring deliberate gestures.
- Match live facial features against enrolled identities or an ID document portrait.
- Block identity acceptance when the liveness check fails.
- Provide visual and audio feedback, forensic insights and configurable security alerts.
- Demonstrate practical integration of deep learning, computer vision, mathematics and web development.

## 3. Key Features

| Module | Functionality |
|---|---|
| Face Detection | SCRFD detects facial regions for downstream processing. |
| Face Recognition | ArcFace produces 512-dimensional facial embeddings for identity comparison. |
| Passive Anti-Spoofing | Dual MiniFASNet estimates genuine, print and replay presentation scores. |
| Screen Analysis | 2D FFT analyzes frequency patterns associated with screen replay artifacts. |
| Temporal Filtering | EMA reduces rapid fluctuations in frame-level liveness scores. |
| eKYC Demonstration | Compares a document portrait with a live facial image; does not independently verify document authenticity. |
| Biometric Vault | Local enrollment and management of face samples and embeddings. |
| Forensic Media Lab | Frequency heatmaps, skin chrominance and image sharpness analysis. |
| Security Notifications | Visual and browser audio alerts, local alert records and configurable SMTP notifications. |
| Desktop Application | Real-time webcam processing through OpenCV. |
| Web Portal | Browser-based user interface and administration features. |

### 3.1 Web portal and eKYC cross-verification

- Upload an authorized identity-document sample (e.g., an Aadhaar, passport, driving licence or employee badge sample). The document module extracts the facial portrait and prepares it for comparison.
- Capture the user's face using the live camera workflow and run passive liveness estimation before accepting an identity match.
- Compare the document portrait and live face using ArcFace embeddings and cosine similarity. Reject the transaction if the liveness or identity check fails.
- This is a document-to-face comparison demonstration, not verification of document validity, government records or legal identity.

### 3.2 Presentation attack detection and recognition lockout

| Presentation | Intended system response |
|---|---|
| Printed photograph, paper cutout or laminated ID | `SPOOF: Photo / Print Attack` — block authentication |
| Phone, tablet, laptop or monitor displaying a face or video | `SPOOF: Screen / Video Replay` — block authentication |
| Genuine presentation | `REAL PERSON` — proceed to identity comparison |
| Genuine but unregistered face | Unknown / No Match |

The desktop interface uses green visual indicators for a recognized genuine presentation and red indicators for a suspected spoof. The labels describe model decisions, not guaranteed ground truth. Passive RGB liveness estimation does not directly measure facial depth.

### 3.3 Audio, visual and email security alerts

The HTML5 Web Audio API can play a security alarm for suspected spoofing and a confirmation chime for a genuine match. CSS-based red alert banners provide immediate visual feedback. Configured SMTP notifications and local alert records support administrative review. Enable email notifications only in an authorized environment.

### 3.4 Forensics Media Lab and Biometric Vault

The media lab generates a 2D FFT magnitude heatmap to visualize spatial frequencies and possible display artifacts, alongside chrominance and sharpness analysis. The vault supports local enrollment, profile management and 512-dimensional facial embeddings. Keep all real biometric samples and embeddings outside version control.

## 4. System Architecture

```mermaid
flowchart TD
    A[Live camera / Image / Video] --> B[SCRFD Face Detection]
    B --> C[Face Preprocessing]
    C --> D[MiniFASNet V2]
    C --> E[MiniFASNet V1SE]
    D --> F[Weighted Score Fusion]
    E --> F
    C --> G[2D FFT Screen Analysis]
    F --> H[Score Adjustment]
    G --> H
    H --> I[EMA Temporal Smoothing]
    I --> J{Liveness decision}
    J -->|Potential spoof| K[Block authentication]
    K --> L[Visual / Audio / Configured Email Alerts]
    J -->|Genuine estimate| M[ArcFace 512D Embedding]
    N[Enrolled Embedding or ID Portrait Embedding] --> O[Cosine Similarity]
    M --> O
    O --> P{Match threshold met?}
    P -->|Yes| Q[Identity Match]
    P -->|No| R[Unknown / No Match]
```

*Conceptual architecture of the combined biometric pipeline. Individual media and eKYC workflows may differ.*

### 4.1 eKYC document-to-face workflow

```mermaid
flowchart TD
    A[Authorized ID sample] --> B[Extract document portrait]
    B --> C[ArcFace reference embedding]
    D[Live camera] --> E[SCRFD face detection]
    E --> F[Passive liveness analysis]
    F --> G{Liveness accepted?}
    G -->|No| H[Block and notify]
    G -->|Yes| I[ArcFace live embedding]
    C --> J[Cosine similarity]
    I --> J
    J --> K{Match accepted?}
    K -->|Yes| L[Document-to-face match]
    K -->|No| M[Reject match]
```

### 4.2 Local enrollment and recognition workflow

```mermaid
flowchart LR
    A[Consented face sample] --> B[Detect and prepare face]
    B --> C[ArcFace embedding]
    C --> D[(Private local vault)]
    E[Live face] --> F[Liveness gate]
    F -->|Accepted| G[Live embedding]
    G --> H[Similarity comparison]
    D --> H
    H --> I[Known or unknown]
    F -->|Rejected| J[Block]
```

### 4.3 Security alert workflow

```mermaid
flowchart TD
    A[Potential spoof detected] --> B[Block identity acceptance]
    B --> C[Red visual alert]
    B --> D[Browser audio alarm]
    B --> E[Private local alert record]
    E --> F{Email enabled and configured?}
    F -->|Yes| G[Queue SMTP notification]
    F -->|No| H[Local record only]
    G --> I[Authorized administrator]
```

These diagrams show the intended logical workflows; they do not assert that every route is already secured or cloud-ready.

## 5. AI Models and Techniques

| Model / Technique | Role | Why It Is Used |
|---|---|---|
| SCRFD | Face detection | Efficient facial localization before recognition and liveness analysis. |
| ArcFace | Face recognition | Discriminative 512-dimensional embeddings for similarity-based identity matching. |
| MiniFASNet V2 | Passive liveness estimation | Provides one learned estimate of facial presentation authenticity. |
| MiniFASNet V1SE | Passive liveness estimation | Provides a complementary estimate using a squeeze-and-excitation architecture. |
| 2D FFT | Frequency-domain analysis | Adds a heuristic signal for periodic screen artifacts and Moiré patterns. |
| EMA | Temporal filtering | Smooths score variations across successive video frames. |
| ONNX Runtime | Model inference | Executes compatible neural network models on supported hardware, including CPU. |

### 5.1 Face Detection and Recognition

SCRFD (Sample and Computation Redistribution for Efficient Face Detection) locates faces in an input frame. ArcFace represents an extracted face as a 512-dimensional feature vector. The application compares that vector with a reference embedding to estimate identity similarity.

### 5.2 Dual MiniFASNet Anti-Spoofing

The project combines predictions from MiniFASNet V2 and V1SE. In the described implementation, the ensemble weights are 0.55 and 0.45 respectively. The intended output categories are print attack, genuine presentation and screen replay attack. These predictions are estimates and may be incorrect under unfamiliar lighting, devices or attack conditions.

The original design uses V2 for complementary facial/context information and V1SE for texture-related cues, including channel attention via squeeze-and-excitation. Such learned cues can include lighting, reflections, facial texture and surrounding context; the models do not explicitly guarantee detection of skin pores, paper edges or individual display pixels.

The application describes the following score ordering; verify it against the exact model weights and inference wrapper before relying on it:

| Class index | Intended category |
|---:|---|
| 0 | Print attack |
| 1 | Genuine presentation |
| 2 | Screen replay attack |

### 5.3 Frequency and Temporal Analysis

The 2D FFT transforms an image into its spatial frequency representation. Periodic high-frequency patterns may indicate a photographed electronic display. Frequency evidence is combined with learned liveness scores rather than treated as conclusive proof. EMA provides temporal smoothing to reduce score flicker.

In the live video workflow, successive liveness scores are smoothed per tracked face when tracking information is available. The frequency analysis can help reveal periodic LCD/OLED display artifacts, but screen Moiré may be absent and natural textures can also produce frequency peaks.

## 6. Mathematical Foundation

### Weighted ensemble

$$P = 0.55P_{V2} + 0.45P_{V1SE}$$

### Two-dimensional discrete Fourier transform

$$F(u,v)=\sum_{x=0}^{M-1}\sum_{y=0}^{N-1}f(x,y)e^{-j2\pi(ux/M+vy/N)}$$

### Exponential moving average

$$S_t=\alpha P_t+(1-\alpha)S_{t-1},\qquad \alpha=0.35$$

### Cosine similarity

$$\operatorname{sim}(a,b)=\frac{a\cdot b}{\lVert a\rVert_2\lVert b\rVert_2}$$

### Additional forensic signals

- **YCrCb chrominance analysis:** estimates skin-color distribution; sensitive to lighting and camera conditions.
- **Laplacian variance:** estimates image sharpness; not a standalone liveness test.

### Implementation parameters

| Parameter | Described value |
|---|---:|
| ArcFace embedding size | 512 |
| MiniFASNet V2 ensemble weight | 0.55 |
| MiniFASNet V1SE ensemble weight | 0.45 |
| EMA smoothing coefficient | 0.35 |
| Liveness threshold | 0.60 |
| Recognition similarity threshold | 0.45 |

These are project configuration values, not measured accuracy percentages. Verify them against the current source code before reporting experimental results.

## 7. Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | SCRFD, ArcFace, MiniFASNet |
| Inference | ONNX Runtime |
| Computer Vision | OpenCV |
| Numerical Computing | NumPy, SciPy |
| Web Interface | HTML5, CSS3, JavaScript, Web Audio API; Python web backend; Streamlit entry documented in original README |
| Notifications | SMTP with encrypted transport, when configured |
| Version Control | Git, GitHub |

## 8. Project Structure

```text
Biometric-Sentinel/
├── app.py                  # Web application entry/module
├── server.py               # Web server/backend module
├── main.py                 # Desktop webcam application
├── anti_spoofing.py        # Liveness detection and score fusion
├── face_recognizer.py      # Face detection, embeddings and matching
├── forensics.py            # Frequency, chrominance and sharpness analysis
├── id_verifier.py          # ID portrait and face verification
├── email_notifier.py       # Configurable email alerts
├── gui_utils.py            # Desktop UI and visual overlays
├── register_face.py        # Face enrollment CLI
├── test_media.py           # Image and video testing utility
├── static/                 # Web assets
├── templates/
│   └── index.html          # Web interface
├── requirements.txt        # Python dependencies
├── run_website.bat         # Windows web launcher
├── start_full_system.bat   # Windows system launcher
├── .gitignore              # Excludes sensitive local files
└── README.md               # Project documentation
```

Local-only data such as `faces_db/`, `security_alerts/`, `admin_config.json` and saved embeddings must not be included in the published repository.

## 9. Installation and Local Setup

### Prerequisites

- Python and Git
- Webcam for live testing
- Compatible model weights and dependencies
- Windows for the supplied `.bat` launchers

From PowerShell:

```powershell
git clone https://github.com/Raushan146/Biometric-Sentinel.git
cd Biometric-Sentinel
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The clone command assumes that the repository has been created and the user has access. Model downloads, supported Python versions and platform-specific requirements depend on the current implementation.

### Web portal

Use the project's existing Windows launcher after installing the dependencies:

```powershell
.\run_website.bat
```

Open the local URL printed by the launcher. The current demonstration has been observed at `http://localhost:5000`; the exact entry point and port should be verified against the launcher and backend. If the launcher uses a different Python interpreter, activate the virtual environment or update the launcher accordingly.

The original README also documents a Streamlit portal in `app.py`. If this entry point is still supported by the installed requirements, run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit typically uses `http://localhost:8501`. This is an alternate documented entry point, not a replacement for the currently observed website on port 5000. Check `run_website.bat` and `server.py` for the current startup instructions. The supplied `start_full_system.bat` is another project launcher; inspect its contents before use.

### Desktop application

```powershell
.\.venv\Scripts\python.exe main.py
```

| Key | Action |
|---|---|
| R | Register a face |
| D | Toggle debug HUD |
| S | Save snapshot locally |
| C | Reload local database |
| Q / Esc | Exit |

### Face enrollment and local media tests

Use only authorized sample images and videos. The following commands are documented in the original project README; verify the CLI options with `--help` if the implementation changes.

```powershell
.\.venv\Scripts\python.exe register_face.py --name "Demo User" --image "path/to/demo.jpg"
.\.venv\Scripts\python.exe register_face.py --name "Demo User" --webcam
.\.venv\Scripts\python.exe register_face.py --list
.\.venv\Scripts\python.exe register_face.py --delete "Demo User"
.\.venv\Scripts\python.exe test_media.py --image "test_photo.jpg"
.\.venv\Scripts\python.exe test_media.py --video "test_video.mp4"
```

#### Enrollment methods

1. **Desktop GUI:** Start `main.py`, position the consenting user's face in front of the camera, press **R**, enter a demo name in the registration popup and confirm.
2. **CLI image registration:** Use `register_face.py --name "Demo User" --image "path/to/demo.jpg"` with an authorized sample.
3. **CLI webcam registration:** Use `register_face.py --name "Demo User" --webcam`. The original instructions describe pressing the spacebar to capture the face.
4. **Direct local folder registration:** The original README documents `faces_db/DemoUser.jpg` or `faces_db/DemoUser/photo1.jpg` as supported layouts for automatic indexing. Confirm in the current implementation and reload the database if needed.

Use `--list` to inspect registered demo profiles and `--delete "Demo User"` to remove the selected demo profile. Deletion should be authorized and verified locally.

#### Media test procedure

Use `test_media.py --image "test_photo.jpg"` to inspect a static image and `test_media.py --video "test_video.mp4"` to inspect a prerecorded video. Use consented samples and record expected and observed outcomes separately. These tools are for evaluating the system, not enrolling arbitrary people's faces.

### Optional email configuration

Configure the following environment variables locally or in the hosting provider's secret settings. Use your own values and never commit them.

| Variable | Purpose |
|---|---|
| `ADMIN_EMAIL` | Authorized alert recipient |
| `SENDER_EMAIL` | Configured sender account |
| `SMTP_APP_PASSWORD` | SMTP application password |

Local configuration may override environment defaults. Keep the local configuration private. Do not enable email alerts in an unauthenticated public demo.

## 10. Screenshots and Demonstration

<!-- Add sanitized screenshots to docs/screenshots/ and uncomment the relevant lines. -->
<!-- ![Dashboard](docs/screenshots/dashboard.png) -->
<!-- ![Liveness detection](docs/screenshots/liveness.png) -->
<!-- ![eKYC demo](docs/screenshots/ekyc.png) -->
<!-- ![Forensic analysis](docs/screenshots/forensics.png) -->

Suggested screenshots: dashboard, genuine/spoof detection, eKYC demonstration, forensic heatmap and security alerts interface. Use consented or synthetic demo data and remove identifying information, email addresses, ID numbers and private logs.

**Live demo:** Not deployed yet.

## 11. Testing and Evaluation

Evaluate genuine presentations, print attacks, screen replay attacks, unknown identities and document-to-face comparisons under different lighting and camera conditions.

| Metric | Purpose |
|---|---|
| FAR / FRR | False acceptance and false rejection rates for identity matching |
| APCER | Proportion of attack presentations incorrectly classified as genuine |
| BPCER | Proportion of bona fide presentations incorrectly classified as attacks |
| ACER | Mean of APCER and BPCER under a defined evaluation protocol |
| Precision / Recall / F1 | Classification performance under a stated class definition |
| FPS / latency | Processing throughput and response time on stated hardware |

Measured results and test dataset details have not yet been provided for this README. No benchmark accuracy, certified security or guaranteed FPS is claimed.

### Suggested functional test cases

| Test | Expected behavior | Measured result |
|---|---|---|
| Consented enrolled live face | Liveness accepted; identity match | Not recorded |
| Unregistered live face | Unknown or no match | Not recorded |
| Printed sample | Suspected print attack; recognition blocked | Not recorded |
| Screen replay sample | Suspected replay attack; recognition blocked | Not recorded |
| ID portrait and matching live sample | Match if both checks pass | Not recorded |
| Nonmatching ID portrait | Reject identity match | Not recorded |
| Configured email test | Authorized recipient receives notification | Not recorded |

The original README described 30+ FPS on a standard CPU as a performance claim. This merged version treats it as an unverified target until reproducible measurements, hardware details and test conditions are available. ONNX Runtime is used for optimized inference, but actual throughput depends on hardware and model configuration.

## 12. Security, Privacy and Limitations

- Do not publish actual face photographs, facial embeddings, identity documents, configuration secrets or alert images.
- Obtain informed consent before collecting biometric data; provide deletion controls.
- Protect administrative, enrollment, configuration and alert APIs with authentication and authorization before cloud exposure.
- Use HTTPS, secret management, input validation, rate limits and protected storage for any hosted demo.
- A monocular RGB camera and passive liveness model cannot guarantee detection of all presentation attacks.
- Face similarity is not proof of identity or document authenticity; this prototype is not an official Aadhaar or government eKYC integration.
- Verify model weight redistribution terms and third-party dependencies before publishing.
- Cloud deployment requires browser-based camera capture, suitable inference resources, and protected persistence where needed.

## 13. Future Enhancements

- Evaluate against documented public presentation-attack datasets and diverse conditions.
- Improve multi-user session isolation and role-based access controls.
- Add calibrated decision thresholds, automated tests and reproducible benchmarks.
- Investigate depth-assisted liveness detection and robust replay detection.
- Develop a secure, consent-based public demonstration with browser camera processing.
- Containerize the backend and establish a continuous integration workflow.

## 14. Developer

**Raushan Kumar Ray**  
B.Tech CSE (Artificial Intelligence & Machine Learning)  
Manav Rachna International Institute of Research and Studies

- [GitHub]- [GitHub](https://github.com/Raushan7808)
- [LinkedIn](https://www.linkedin.com/in/raushan-kumar-ray-476740281/)

## 15. References and Credits

- SCRFD — Sample and Computation Redistribution for Efficient Face Detection.
- ArcFace — Additive Angular Margin Loss for Deep Face Recognition.
- MiniFASNet / Silent Face Anti-Spoofing — passive face presentation attack detection models.
- ONNX Runtime and OpenCV — model inference and computer vision tooling.

This project integrates existing model architectures and software libraries. Third-party models and libraries remain subject to their respective licenses. No project license is asserted here.
