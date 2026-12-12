# 🚀 Deploying Biometric Sentinel to Google Cloud Run

This project keeps its existing **Python Flask backend (`server.py`)** and runs the **SCRFD + ArcFace + Dual MiniFASNet ONNX** models in a Docker container on **Google Cloud Run** (with automatic HTTPS so browser webcam access works).

---

## Option 1 (Recommended): Upload to GitHub & Deploy from Google Cloud Console (Zero Local Setup)

You do **not** need Docker or `gcloud` CLI installed on your Windows PC for this method.

### Step 1: Push Project to GitHub
1. Create a new repository on GitHub: https://github.com/new (e.g. `face-recognition-antispoofing`, **do not** initialize with README).
2. Run these commands in PowerShell inside the project folder (`.gitignore` already excludes `admin_config.json`, `faces_db/`, and `security_alerts/` so your passwords and private photos stay safe):
   ```powershell
   cd C:\Users\raush\Downloads\face_recognition_antispoofing
   git add .
   git commit -m "Prepare Biometric Sentinel for Google Cloud Run"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git push -u origin main
   ```

### Step 2: Connect GitHub to Google Cloud Run
1. Open **Google Cloud Run** in your browser: https://console.cloud.google.com/run
2. Select/create a Google Cloud project (billing must be enabled; Cloud Run has a free tier).
3. Click **Create Service** (or **Deploy container → Service**).
4. Select **Continuously deploy from a repository (Source or container)** → click **SET UP WITH CLOUD BUILD**.
5. Select **GitHub**, connect your GitHub account, and pick your repository (`YOUR_USERNAME/YOUR_REPO_NAME`).
6. Set Build Configuration:
   - **Branch**: `^main$`
   - **Build Type**: **Dockerfile** (Source location: `/Dockerfile`)
   - Click **Save**.
7. Configure Service Settings:
   - **Region**: `asia-south1 (Mumbai)` (or any region near you)
   - **Authentication**: **Allow unauthenticated invocations**
   - Expand **Container(s), Volumes, Networking, Security**:
     - **Container port**: `8080`
     - **Memory**: `2 GiB`
     - **CPU**: `2`
     - **Request timeout**: `120` seconds
   - *(Optional, for Email Alerts)* Under **Variables & Secrets**, add:
     - `ADMIN_EMAIL`
     - `SENDER_EMAIL`
     - `SMTP_APP_PASSWORD` (your 16-letter Google App Password)
8. Click **Create**. Google Cloud Build will build the Docker image in the cloud and give you a live `https://...run.app` URL. Every future `git push` to `main` will automatically redeploy!

---

## Option 2: Deploy Directly from Windows (Using Google Cloud CLI)

1. **Install Google Cloud CLI (`gcloud`)**:
   - Download & install from: https://cloud.google.com/sdk/docs/install
   - Restart PowerShell after installing.

2. **Login & Select/Create a Google Cloud Project**:
   ```powershell
   gcloud auth login
   gcloud projects list
   gcloud config set project YOUR_PROJECT_ID
   ```
   *(Enable Cloud Run & Cloud Build APIs if prompted, or run:)*
   ```powershell
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   ```

3. **Deploy to Google Cloud Run**:
   ```powershell
   cd C:\Users\raush\Downloads\face_recognition_antispoofing
   gcloud run deploy biometric-sentinel `
     --source . `
     --region asia-south1 `
     --allow-unauthenticated `
     --memory 2Gi `
     --cpu 2 `
     --timeout 120
   ```
   Cloud Run will build the `Dockerfile` in the cloud (no local Docker required!) and print your public HTTPS URL (e.g. `https://biometric-sentinel-xxxxxx-el.a.run.app`).

---

## Option 2: Deploy via Browser (Google Cloud Shell — No Local Install Needed)

If you don't want to install `gcloud` on your PC:
1. Zip the folder `C:\Users\raush\Downloads\face_recognition_antispoofing` (excluding `venv/`, `__pycache__/`, `admin_config.json`, `security_alerts/`).
2. Open https://shell.cloud.google.com/
3. Click **⋮ (More) → Upload** and upload the zip, then unzip it:
   ```bash
   unzip face_recognition_antispoofing.zip -d face_recognition_antispoofing
   cd face_recognition_antispoofing
   gcloud run deploy biometric-sentinel \
     --source . \
     --region asia-south1 \
     --allow-unauthenticated \
     --memory 2Gi \
     --cpu 2 \
     --timeout 120
   ```

---

## 🔐 Optional: Configure Admin Email Alerts via Environment Variables

`admin_config.json` is excluded from the container image (`.dockerignore`) for security. Pass your email settings safely as Cloud Run environment variables:

```powershell
gcloud run services update biometric-sentinel `
  --region asia-south1 `
  --set-env-vars "ADMIN_EMAIL=your_admin@gmail.com,SENDER_EMAIL=your_sender@gmail.com,SMTP_APP_PASSWORD=your16letterapppass"
```

---

## 💾 Notes on Storage & Camera Behavior on Cloud Run

- **Browser Webcam Works Automatically**: Cloud Run provides **HTTPS**, so Chrome/Edge/Mobile browsers can grant webcam permission (`getUserMedia`) directly.
- **No Server Hardware Camera**: Cloud containers do not have a physical webcam, so `/video_feed` (Desktop Hardware Stream) is only for local `localhost` runs.
- **Database Persistence (`DATA_DIR`)**: By default, new enrollments saved at runtime live in the container's temporary filesystem and reset on redeploy/scale-to-zero. To persist `faces_db/`, `security_alerts/`, and `admin_config.json` across restarts, mount a Google Cloud Storage FUSE volume to `/data` in Cloud Run and set `--set-env-vars "DATA_DIR=/data"`.
