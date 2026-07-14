import cv2
import time
import numpy as np
import threading
from ultralytics import YOLO
import os
from datetime import datetime
from .tracker import ZoneTracker
import torch
import torch.nn as nn
from PIL import Image as pil_image
from .alerts import AlertManager

class VideoProcessor(threading.Thread):
    def __init__(self, config, logger, image_dir, video_dir, ui_callback=None):
        super().__init__()
        self.config = config
        self.logger = logger
        self.img_dir = image_dir
        self.vid_dir = video_dir
        self.ui_callback = ui_callback
        
        self.running = False
        self.paused = False
        self.recording = False
        self.video_writer = None
        
        self.source = self.config['system'].get('camera_source', 0)
        if str(self.source).isdigit():
            self.source = int(self.source)
            
        self.cap = None
        
        # Load models
        model_path = self.config['detection'].get('model_path', 'yolo11n.pt')
        self.logger.info(f"Loading YOLO model from {model_path}...")
        self.yolo_model = YOLO(model_path)
        
        # Setup Face Detection
        self.face_model_type = self.config['detection'].get('face_model', 'mediapipe')
        if self.face_model_type == 'mediapipe':
            # Using OpenCV Haar Cascade as a fallback to avoid mediapipe version issues
            cascade_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'haarcascade_frontalface_default.xml')
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                self.logger.error(f"Failed to load Haar Cascade from {cascade_path}")
            
        # Optional Fire/Smoke Model
        fire_model_path = self.config['detection'].get('fire_model', '')
        self.fire_model = None
        if fire_model_path:
            try:
                self.fire_model = YOLO(fire_model_path)
            except Exception as e:
                self.logger.error(f"Failed to load fire model: {e}")
                
        # Deepfake Detection Setup
        self.deepfake_enabled = self.config['detection'].get('deepfake_enabled', False)
        if self.deepfake_enabled:
            df_model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), self.config['detection'].get('deepfake_model_path', ''))
            try:
                # Add network to sys.path so unpickling works
                import sys
                network_path = os.path.dirname(os.path.dirname(__file__))
                if network_path not in sys.path:
                    sys.path.append(network_path)
                
                # Load Deepfake model
                self.deepfake_model = torch.load(df_model_path, map_location=torch.device('cpu'))
                self.deepfake_model.eval()
                from src.deepfake.transform import xception_default_data_transforms
                self.df_transform = xception_default_data_transforms['test']
                self.logger.info("Deepfake model loaded successfully.")
            except Exception as e:
                self.logger.error(f"Failed to load Deepfake model: {e}")
                self.deepfake_enabled = False
        
        self.tracker_type = self.config['tracker'].get('type', 'bytetrack.yaml')
        self.target_classes = self.config['detection'].get('classes', [0, 2, 67])
        self.conf_thresh = self.config['detection'].get('confidence_threshold', 0.5)
        
        self.zone_tracker = ZoneTracker(self.config)
        self.alert_manager = AlertManager(self.config, self.logger)
        
        self.current_frame = None

    def run(self):
        self.running = True
        
        # Use CAP_DSHOW for integers on Windows to prevent camera hanging
        if isinstance(self.source, int):
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            self.logger.error(f"Failed to open camera source: {self.source}")
            self.running = False
            return
            
        prev_time = time.time()
        
        while self.running:
            if self.paused:
                time.sleep(0.1)
                continue
                
            ret, frame = self.cap.read()
            if not ret:
                self.logger.warning("Failed to grab frame.")
                break
                
            # FPS calculation
            current_time = time.time()
            fps = 1 / (current_time - prev_time)
            prev_time = current_time
            
            # 1. Process YOLO11 Tracking
            results = self.yolo_model.track(
                frame, 
                persist=True, 
                tracker=self.tracker_type,
                classes=self.target_classes,
                conf=self.conf_thresh,
                verbose=False
            )
            
            active_ids = []
            
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                clss = results[0].boxes.cls.cpu().tolist()
                confs = results[0].boxes.conf.cpu().tolist()
                
                for box, track_id, cls, conf in zip(boxes, track_ids, clss, confs):
                    x1, y1, x2, y2 = map(int, box)
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    active_ids.append(track_id)
                    
                    class_name = self.yolo_model.names[int(cls)]
                    
                    # Draw bounding box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"ID:{track_id} {class_name} {conf:.2f}"
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                    
                    # Intrusion Detection
                    if self.zone_tracker.check_intrusion((cx, cy)):
                        cv2.putText(frame, "INTRUSION DETECTED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                        self.alert_manager.send_alert(f"Intrusion detected by {class_name} (ID: {track_id})")
                        
                    # Counting
                    direction = self.zone_tracker.update_counts(track_id, (cx, cy))
                    if direction:
                        self.logger.info(f"{class_name} (ID: {track_id}) went {direction}.")
            
            self.zone_tracker.cleanup_old_tracks(active_ids)
            
            # 2. Process Face Detection & Deepfake
            if self.face_model_type == 'mediapipe' and hasattr(self, 'face_cascade'):
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray_frame, 1.1, 4)
                for (x, y, w, h) in faces:
                    label = "Face"
                    color = (255, 0, 0)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    
                    if getattr(self, 'deepfake_enabled', False):
                        try:
                            # Ensure bounds
                            x1, y1 = max(0, x), max(0, y)
                            x2, y2 = min(frame.shape[1], x+w), min(frame.shape[0], y+h)
                            cropped_face = frame[y1:y2, x1:x2]
                            
                            if cropped_face.shape[0] > 0 and cropped_face.shape[1] > 0:
                                cropped_rgb = cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB)
                                preprocessed_image = self.df_transform(pil_image.fromarray(cropped_rgb)).unsqueeze(0)
                                
                                with torch.no_grad():
                                    output = self.deepfake_model(preprocessed_image)
                                    output = nn.Softmax(dim=1)(output)
                                    _, prediction = torch.max(output, 1)
                                    prediction_val = int(prediction.cpu().numpy()[0])
                                    
                                    # prediction 1 = fake, 0 = real
                                    if prediction_val == 1:
                                        label = 'FAKE Face'
                                        color = (0, 0, 255)
                                    else:
                                        label = 'REAL Face'
                                        color = (0, 255, 0)
                        except Exception as e:
                            self.logger.error(f"Deepfake inference error: {e}")
                    
                    # Redraw bounding box if color changed
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # 3. Fire/Smoke Detection
            if self.fire_model:
                fire_results = self.fire_model(frame, conf=0.5, verbose=False)
                if fire_results[0].boxes:
                    cv2.putText(frame, "FIRE/SMOKE DETECTED!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)
                    self.alert_manager.send_alert("Fire or Smoke detected!")
                    
            # Draw Zones
            poly = np.array(self.config['zones'].get('intrusion_polygon', []), np.int32)
            if len(poly) > 0:
                poly = poly.reshape((-1, 1, 2))
                cv2.polylines(frame, [poly], True, (0, 255, 255), 2)
                
            line = self.config['zones'].get('counting_line', [])
            if len(line) == 4:
                cv2.line(frame, (line[0], line[1]), (line[2], line[3]), (255, 0, 255), 2)
            
            # Overlay Stats
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"IN: {self.zone_tracker.count_in} OUT: {self.zone_tracker.count_out}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            self.current_frame = frame
            
            if self.recording and self.video_writer:
                self.video_writer.write(frame)
                
            # Pass frame to UI
            if self.ui_callback:
                self.ui_callback(frame)
                
        if self.cap:
            self.cap.release()
        if self.video_writer:
            self.video_writer.release()
            
    def stop(self):
        self.running = False
        
    def start_recording(self):
        if not self.current_frame is None and not self.recording:
            h, w, _ = self.current_frame.shape
            filename = os.path.join(self.vid_dir, f"record_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi")
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self.video_writer = cv2.VideoWriter(filename, fourcc, 20.0, (w, h))
            self.recording = True
            self.logger.info(f"Started recording: {filename}")
            
    def stop_recording(self):
        if self.recording:
            self.recording = False
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            self.logger.info("Stopped recording.")
            
    def take_screenshot(self):
        if not self.current_frame is None:
            filename = os.path.join(self.img_dir, f"shot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
            cv2.imwrite(filename, self.current_frame)
            self.logger.info(f"Saved screenshot: {filename}")
