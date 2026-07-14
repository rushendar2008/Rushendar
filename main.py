import os
import sys
from src.utils import load_config, setup_logger, check_gpu, create_output_dirs
from src.gui import AIVisionGUI

def main():
    # 1. Initialize Logger
    logger = setup_logger()
    logger.info("Initializing Professional AI Vision System...")

    # 2. Check GPU
    device, msg = check_gpu()
    logger.info(msg)

    # 3. Load Configuration
    try:
        config = load_config("config/settings.yaml")
        logger.info("Configuration loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)

    # 4. Create Output Directories
    img_dir, vid_dir = create_output_dirs(config)

    # 5. Launch GUI
    try:
        app = AIVisionGUI(config, logger, img_dir, vid_dir)
        app.protocol("WM_DELETE_WINDOW", app.on_closing)
        app.mainloop()
    except Exception as e:
        logger.error(f"Application crashed: {e}", exc_info=True)

if __name__ == "__main__":
    main()
