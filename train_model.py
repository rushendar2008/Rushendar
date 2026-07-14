import os
from ultralytics import YOLO

def train_custom_model():
    print("Initializing YOLO11 Training Pipeline...")
    
    # Check if dataset has any images before starting
    dataset_path = "dataset/images/train"
    if not os.path.exists(dataset_path) or len(os.listdir(dataset_path)) == 0:
        print(f"\n[ERROR] No images found in {dataset_path}!")
        print("Please place your training images in dataset/images/train and your labels in dataset/labels/train")
        return

    # Load the base model (you can change this to yolo11s.pt or yolo11m.pt for larger models)
    model = YOLO("yolo11n.pt") 
    
    # Start training
    print("\nStarting training... This may take a while depending on your hardware.")
    results = model.train(
        data="custom_data.yaml",
        epochs=50,       # Number of training epochs (adjust as needed)
        imgsz=640,       # Image size for training
        batch=16,        # Batch size
        device="cpu",    # Set to '0' if you have an NVIDIA GPU set up with CUDA
        project="models",# Directory to save the results
        name="custom_train" # Sub-directory name
    )
    
    print("\n[SUCCESS] Training completed!")
    print("Your best model weights are saved at: models/custom_train/weights/best.pt")
    print("To use this model in the AI Vision System, update 'config/settings.yaml':")
    print("  model_path: 'models/custom_train/weights/best.pt'")
    
if __name__ == "__main__":
    train_custom_model()
