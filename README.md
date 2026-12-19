Driver drowsiness detection

Detects driver drowsiness using `MediaPipe FaceLandmarker` and an in-house ONNX convolutional neural network (CNN) – with all processing performed ‘in-browser’ and never transmitting video from the device.
Demo

Features
Local machine learning
Both `MediaPipe FaceLandmarker` (with GPU delegate) and `ONNX Runtime Web` (WASM) perform in-browser processing.
Multi-method
Combines BOTH `EAR` and `MAR` metrics with a CNN-based eye open probability (BOTH (EAR + CNN)) to determine drowsiness.
Dashboard and settings
Shows EAR, MAR and CNN eye open probability, time-to-closure and number of yawns – together with real-time FPS. Users can also set their own warning and danger times.
Eye highlight indicators
Eyes are highlighted in green (ALERT), orange (WARNING) and red (DANGER) to indicate driver drowsiness status.
Alerts
WARNING
Low-pitched sound and voice says: “Warning”.
DANGER
A high-energy audio alert (including compressor, bass drop, noise pulse, warped wail and reverb) plus a deep male voice saying “Danger!”
Yawn
Every 3nd yawn triggers a voice prompt – “Wake up. Take a break.” (not whilst in DANGER).
Technology

HTML, CSS and Vanilla JavaScript (ES Modules)
@mediapipe/tasks-vision@0.10.14 (face_landmarker.task)
onnxruntime-web@1.20.1 (model.onnx – WASM)
Web Audio and Web Speech APIs.
Docker, Nginx and Railway (CI/CD from main branch).

Model
An eye classification CNN was trained on the MRL Eye Dataset (with per-subject division to avoid cross-contamination) and converted to produce model.onnx.

Files
index.html
Main application.
main.js
Handles camera, model and displays; also generates and speaks audio/warning messages.
core.js
Contains detection functionality, EAR/MAR calculations and time-related functions. Also holds default settings.
model.onnx / eye_cnn.onnx
Eye classification models.
face_landmarker.task
MediaPipe FaceLandmarker resource.
detect.py and dashboard.py
Supporting Python programmes.
Dockerfile and docker-compose.yml

Docker definitions.
Local execution
```bash

git clone [https://github.com/omargadallah3-art/drowsy-detect.git](https://github.com/omargadallah3-art/drowsy-detect.git)
cd drowsy-detect
docker compose up --build
```
Or host and serve (note: camera will only work with https:// or http://localhost):
```bash
python -m http.server 8000
```
Disclaimer
This is for academic and demonstration purposes only – and is not an approved car safety solution. Both performance and voice output may differ depending on browser and operating system – particularly in poor lighting and when wearing sun-glasses.
Omar Masood Hasan Gadallah
[@omargadallah3-art](https://github.com/omargadallah3-art)
