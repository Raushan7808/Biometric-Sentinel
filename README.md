# 🛡️ AI Face Recognition & Silent Anti-Spoofing eKYC System

An advanced, production-grade Face Recognition and Anti-Spoofing (Liveness Detection) platform built using **ONNX Runtime**, **SCRFD**, **ArcFace**, and **Dual MiniFASNet** deep neural networks. Includes both a **Sleek Streamlit Web Portal (HTML5, CSS, JS Web Audio Alerts)** and a **Real-Time OpenCV Desktop Application**.

---

## 🌐 Production Web Portal (`app.py`) Features

1. **eKYC Cross-Verification (ID Card vs Live Video)**:
   - Upload any ID Card (Aadhaar, Passport, Driving License, Employee Badge).
   - System extracts and enhances the facial portrait on the document.
   - Live camera captures the person's face via browser camera permission.
   - Detects whether the user is holding up an ID card, paper print, or phone video replay to bypass authentication (**Presentation Attack Detection**).
   - Computes cross-biometric ArcFace cosine similarity and grants or blocks access.
2. **Audio & Visual Security Alerts (HTML5 Web Audio API + CSS)**:
   - Plays an audible security alarm / siren directly in the browser when a Spoof is detected.
   - Triggers glowing pulsating red alert banners and locks authentication.
   - Plays an affirmative biometric chime upon genuine human match.
3. **Forensics Media Lab & 2D-FFT Moire Spectrum Heatmap**:
   - Generates 2D Fast Fourier Transform magnitude spectrograms to reveal periodic subpixel grids from LCD/OLED mobile screens.
4. **Biometric Vault**:
   - View, enroll, and manage registered profiles and 512D ArcFace embeddings.


1. **Photo Attack Detection (Photo / Print Spoof)**:
   - Agar koi printed photo, paper cutout, ya laminated ID camera ke samne dikhata hai, to system use detect karke **`[SPOOF: Photo / Print Attack]`** dikhata hai aur access block kar deta hai.
2. **Video Replay Attack Detection (Screen / Mobile Video Spoof)**:
   - Agar koi phone, tablet, laptop ya monitor par kisi person ka video/recording play karke camera ke samne dikhata hai, to system LCD/OLED screen moire patterns aur high-frequency pixel artifacts detect karke **`[SPOOF: Screen / Video Replay]`** dikhata hai.
3. **Real Person Detection (Live 3D Face)**:
   - Jab koi real living human camera ke samne hota hai, to system use **`[REAL PERSON]`** classify karta hai aur ArcFace model se face recognize karta hai.
4. **Face Recognition with Security Lockout**:
   - Agar face **REAL** hai aur database me registered hai, to person ka name aur match confidence display hota hai (Green Box).
   - Agar face **SPOOF** hai, to Face Recognition turant block ho jata hai taaki koi unauthorized photo/video se login na kar sake (Red Box).
5. **Real-time Performance**:
   - Runs smoothly at **30+ FPS** on standard CPU using optimized ONNX Runtime inference.

---

## 📁 Project Structure

```text
face_recognition_antispoofing/
├── anti_spoofing.py      # Dual MiniFASNet (V2 & V1SE) + 2D FFT Moire screen texture analysis
├── face_recognizer.py    # SCRFD face detector + ArcFace 512D embeddings + database matcher
├── gui_utils.py          # Futuristic HUD, badges, progress bars, corner brackets
├── main.py               # Real-time webcam live application
├── register_face.py      # CLI utility to register faces (webcam, image file, list, delete)
├── test_media.py         # Utility to test static photos and video replay files
├── requirements.txt      # Python dependencies
└── faces_db/             # Folder containing registered faces and embeddings
```

---

## 🚀 How to Run (Kaise Run Karein)

### 1. Launch Production Web Portal (Browser GUI)
Command prompt me run karein ya `run_website.bat` par double-click karein:

```bash
cd C:\Users\raush\face_recognition_antispoofing
streamlit run app.py
```
*(Automatically browser me `http://localhost:8501` par open ho jayega. eKYC ID card verification, webcam permission, audio alerts sabhi browser me accessible hain!)*

---

### 2. Real-Time Webcam Application (Desktop OpenCV Mode)

Command prompt ya terminal me project folder me jakar run karein:

```bash
cd C:\Users\raush\face_recognition_antispoofing
python main.py
```

#### Hotkeys during Webcam:
- **`[R]`**: **Register Face** — Camera ke samne real face rakhein aur 'R' dabayein. Ek popup aayega jisme apna name enter karein.
- **`[D]`**: **Toggle Debug HUD** — Screen/Print probabilities aur Moire metrics dekhne ke liye.
- **`[S]`**: **Save Snapshot** — Current frame ka screenshot save karne ke liye.
- **`[C]`**: **Reload Database** — Database reload karne ke liye.
- **`[Q]`** ya **`[ESC]`**: Exit/Quit.

---

### 2. Face Register Karne Ke Tarike

#### Tarika A: Webcam GUI ke andar (Live)
1. `python main.py` chalayein.
2. Camera ke samne baithein aur keyboard par **`R`** press karein.
3. Popup box me person ka name type karein aur **OK** dabayein.

#### Tarika B: Command Line (CLI) se Photo register karna
```bash
python register_face.py --name "Rahul" --image "path/to/rahul.jpg"
```

#### Tarika C: Command Line (CLI) se Webcam ke through register karna
```bash
python register_face.py --name "Rahul" --webcam
```
*(Camera open hoga, spacebar press karne par face save ho jayega)*

#### Tarika D: Database me Direct Photo dalna
Aap direct `faces_db/` folder me photo rakh sakte hain:
- `faces_db/Rahul.jpg`
- Ya folder bana kar: `faces_db/Rahul/photo1.jpg`
Jab aap app chalayenge, ye automatically index ho jayega!

#### Registered Users List Check Karna:
```bash
python register_face.py --list
```

#### Kisi User ko Delete Karna:
```bash
python register_face.py --delete "Rahul"
```

---

### 3. Static Photo ya Video File Test Karna

Aap kisi photo ya downloaded video clip ko directly test kar sakte hain:

#### Photo Test:
```bash
python test_media.py --image "test_photo.jpg"
```

#### Video File Test:
```bash
python test_media.py --video "test_video.mp4"
```

---

## 🔬 How Anti-Spoofing Works Internally

1. **Dual MiniFASNet Ensemble (Global + Local Context)**:
   - **MiniFASNet V2**: Chehre ke aaspas ka context, lighting consistency, aur phone/paper edges analyze karta hai.
   - **MiniFASNet V1SE**: Squeeze-and-Excitation attention mechanism se skin pores, micro-textures, aur specular reflections analyze karta hai.
   - Both models 3 classes predict karte hain:
     - `0`: Print Attack (Paper Photo)
     - `1`: Real Live Person
     - `2`: Replay Attack (Screen / Mobile Video)
2. **2D FFT Screen Moire Analysis**:
   - Jab mobile/tablet screen camera ke samne aati hai, screen pixels aur camera sensor ke beech optical Moire frequency patterns bante hain. Fast Fourier Transform in patterns ko pakad kar screen replay attacks ko flag kar deta hai.
3. **Temporal Consistency Filter**:
   - Har face ko frame-to-frame track kiya jata hai aur Exponential Moving Average (EMA) se liveness score smooth kiya jata hai taaki lighting ke badalne par video flicker na kare.
