import yaml
import logging
import os
import torch
from datetime import datetime

def load_config(config_path="config/settings.yaml"):
    """Loads the YAML configuration file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at {config_path}")
    
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config

def setup_logger(log_dir="logs"):
    """Sets up the logging system."""
    os.makedirs(log_dir, exist_ok=True)
    log_filename = os.path.join(log_dir, f"app_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logger = logging.getLogger("AIVisionSystem")
    logger.setLevel(logging.INFO)
    
    # Create handlers
    c_handler = logging.StreamHandler()
    f_handler = logging.FileHandler(log_filename)
    
    # Create formatters and add it to handlers
    c_format = logging.Formatter('%(name)s - %(levelname)s - %(message)s')
    f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)
    
    # Add handlers to the logger
    logger.addHandler(c_handler)
    logger.addHandler(f_handler)
    
    return logger

def check_gpu():
    """Checks for GPU availability and returns device string."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        return "0", f"CUDA available: {device_name}"
    else:
        return "cpu", "CUDA not available. Using CPU."

def create_output_dirs(config):
    """Creates output directories for images and videos."""
    output_dir = config['system'].get('output_dir', 'outputs')
    img_dir = os.path.join(output_dir, 'images')
    vid_dir = os.path.join(output_dir, 'videos')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(vid_dir, exist_ok=True)
    return img_dir, vid_dir
