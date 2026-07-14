import customtkinter as ctk
import cv2
from PIL import Image, ImageTk
from .video_processor import VideoProcessor
import threading
import time
import numpy as np

class AIVisionGUI(ctk.CTk):
    def __init__(self, config, logger, img_dir, vid_dir):
        super().__init__()

        self.config = config
        self.logger = logger
        self.img_dir = img_dir
        self.vid_dir = vid_dir
        
        # Configure window
        self.title("Professional AI Vision System")
        self.geometry("1100x700")
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)
        self.grid_rowconfigure(0, weight=1)

        # Video Frame
        self.video_frame = ctk.CTkFrame(self, corner_radius=10)
        self.video_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        self.video_frame.grid_rowconfigure(0, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)
        
        self.video_label = ctk.CTkLabel(self.video_frame, text="")
        self.video_label.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")

        # Sidebar Frame
        self.sidebar_frame = ctk.CTkFrame(self, width=250, corner_radius=10)
        self.sidebar_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        
        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="AI Vision", font=ctk.CTkFont(size=24, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        # Buttons
        self.btn_test_cam = ctk.CTkButton(self.sidebar_frame, text="Test Camera (No AI)", command=self.toggle_test_camera)
        self.btn_test_cam.grid(row=1, column=0, padx=20, pady=10)
        
        self.btn_start = ctk.CTkButton(self.sidebar_frame, text="Start AI System", command=self.start_system)
        self.btn_start.grid(row=2, column=0, padx=20, pady=10)
        
        self.btn_stop = ctk.CTkButton(self.sidebar_frame, text="Stop System", command=self.stop_system, state="disabled")
        self.btn_stop.grid(row=3, column=0, padx=20, pady=10)

        self.btn_record = ctk.CTkButton(self.sidebar_frame, text="Start Recording", command=self.toggle_recording, state="disabled")
        self.btn_record.grid(row=4, column=0, padx=20, pady=10)

        self.btn_screenshot = ctk.CTkButton(self.sidebar_frame, text="Take Screenshot", command=self.take_screenshot, state="disabled")
        self.btn_screenshot.grid(row=5, column=0, padx=20, pady=10)
        
        # Stats Frame
        self.stats_frame = ctk.CTkFrame(self.sidebar_frame, corner_radius=5)
        self.stats_frame.grid(row=6, column=0, padx=20, pady=20, sticky="nsew")
        
        self.status_label = ctk.CTkLabel(self.stats_frame, text="Status: Stopped", text_color="red")
        self.status_label.grid(row=0, column=0, padx=10, pady=5, sticky="w")
        
        self.count_label = ctk.CTkLabel(self.stats_frame, text="Count In: 0 | Out: 0")
        self.count_label.grid(row=1, column=0, padx=10, pady=5, sticky="w")

        self.video_processor = None

    def update_frame(self, frame):
        """Callback to update the UI with a new video frame. Thread-safe."""
        # Schedule the UI update on the main thread
        self.after(0, self._render_frame, frame)

    def _render_frame(self, frame):
        """Actually render the frame on the main thread."""
        # Convert frame for Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Calculate aspect ratio
        h, w = frame_rgb.shape[:2]
        
        # We need to resize keeping aspect ratio according to label size
        target_w = 800
        target_h = int(h * (target_w / w))
        frame_resized = cv2.resize(frame_rgb, (target_w, target_h))
        
        image = Image.fromarray(frame_resized)
        photo = ctk.CTkImage(light_image=image, dark_image=image, size=(target_w, target_h))
        
        # Update UI thread-safely
        self.video_label.configure(image=photo, text="")
        
        if self.video_processor:
            self.count_label.configure(text=f"Count In: {self.video_processor.zone_tracker.count_in} | Out: {self.video_processor.zone_tracker.count_out}")

    def toggle_test_camera(self):
        if self.video_processor and self.video_processor.is_alive():
            self.logger.warning("Stop the AI System first to test the camera.")
            return
            
        if not getattr(self, 'is_testing_cam', False):
            self.is_testing_cam = True
            self.btn_test_cam.configure(text="Stop Camera Test")
            self.btn_start.configure(state="disabled")
            self.test_cam_thread = threading.Thread(target=self._cam_test_loop, daemon=True)
            self.test_cam_thread.start()
            self.logger.info("Camera test started.")
        else:
            self.is_testing_cam = False
            self.btn_test_cam.configure(text="Test Camera (No AI)")
            self.btn_start.configure(state="normal")
            self.logger.info("Camera test stopped.")
            
    def _cam_test_loop(self):
        source = self.config['system'].get('camera_source', 0)
        if str(source).isdigit():
            source = int(source)
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
        
        while getattr(self, 'is_testing_cam', False):
            ret, frame = cap.read()
            if ret:
                # Add a simple text overlay
                cv2.putText(frame, "TEST MODE (No AI)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                self.update_frame(frame)
            time.sleep(0.03)
            
        if cap:
            cap.release()
            
        # Clear frame
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.update_frame(black_frame)

    def start_system(self):
        if getattr(self, 'is_testing_cam', False):
            self.logger.warning("Stop the Camera Test first before starting the AI System.")
            return
            
        if self.video_processor is None or not self.video_processor.is_alive():
            self.video_processor = VideoProcessor(self.config, self.logger, self.img_dir, self.vid_dir, ui_callback=self.update_frame)
            self.video_processor.start()
            
            self.btn_start.configure(state="disabled")
            self.btn_test_cam.configure(state="disabled")
            self.btn_stop.configure(state="normal")
            self.btn_record.configure(state="normal")
            self.btn_screenshot.configure(state="normal")
            self.status_label.configure(text="Status: Running", text_color="green")
            self.logger.info("System started.")

    def stop_system(self):
        if self.video_processor and self.video_processor.is_alive():
            self.video_processor.stop()
            self.video_processor.join()
            
            self.btn_start.configure(state="normal")
            self.btn_test_cam.configure(state="normal")
            self.btn_stop.configure(state="disabled")
            self.btn_record.configure(state="disabled", text="Start Recording")
            self.btn_screenshot.configure(state="disabled")
            self.status_label.configure(text="Status: Stopped", text_color="red")
            self.logger.info("System stopped.")

    def toggle_recording(self):
        if self.video_processor:
            if not self.video_processor.recording:
                self.video_processor.start_recording()
                self.btn_record.configure(text="Stop Recording")
            else:
                self.video_processor.stop_recording()
                self.btn_record.configure(text="Start Recording")

    def take_screenshot(self):
        if self.video_processor:
            self.video_processor.take_screenshot()

    def on_closing(self):
        self.is_testing_cam = False
        self.stop_system()
        self.destroy()
