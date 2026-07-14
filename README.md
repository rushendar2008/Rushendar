# Professional AI Vision System

A real-time AI vision system using Python, OpenCV, YOLO11, and ByteTrack with a dark-themed CustomTkinter GUI.

## Features
- Real-time webcam processing with multi-threading
- Object tracking (ByteTrack)
- Face Detection (MediaPipe)
- Zone Intrusion Detection (Polygons)
- Counting Objects / Line Crossing
- Email & Desktop Alerts
- Video Recording & Screenshot capture

## Setup Instructions

1. **Install Python 3.9+** (Ensure it is added to PATH).
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configuration**:
   Open `config/settings.yaml` and configure:
   - `camera_source`: Default `0`. Change to RTSP URL for IP cameras.
   - `intrusion_polygon`: Define your points `[x, y]`.
   - `counting_line`: Define your line `[x1, y1, x2, y2]`.
   - `email_settings`: Set up if you want email alerts (use an App Password for Gmail).

4. **Run**:
   ```bash
   python main.py
   ```

## Note on Fire/Smoke Models
Standard YOLO11 detects general COCO classes (person, car, phone, etc.). To detect fire and smoke, place a custom-trained `.pt` model inside the `models/` folder and update `fire_model` in `settings.yaml`.

## Training Your Own YOLO11 Model
You can fine-tune the YOLO11 model on your own dataset directly in this project.
1. Place your training images inside `dataset/images/train` and validation images in `dataset/images/val`.
2. Place the corresponding YOLO-format label text files inside `dataset/labels/train` and `dataset/labels/val`.
3. Open `custom_data.yaml` and define your class names.
4. Run the training script:
   ```bash
   python train_model.py
   ```
5. Once complete, copy the path of your new weights (e.g. `models/custom_train/weights/best.pt`) and update `model_path` in `config/settings.yaml`.
