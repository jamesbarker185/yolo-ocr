from ultralytics import YOLO
import glob
import os

def run_inference():
    # Path to the trained model
    model_path = r"runs\detect\yolov8_trailer_id\weights\best.pt"
    
    if not os.path.exists(model_path):
        print(f"Warning: Trained model not found at {model_path}")
        print("Using pretrained 'yolov8n.pt' for demonstration.")
        model_path = "yolov8n.pt"

    # Load model
    model = YOLO(model_path)

    # Test images directory
    test_images_dir = r"c:\Users\User\Documents\Projects\yolo-ocr\dataset_yolo\images\test"
    
    # Get first 5 images
    images = glob.glob(os.path.join(test_images_dir, "*.jpeg"))[:5]
    
    if not images:
        print(f"No .jpeg images found in {test_images_dir}")
        return

    print(f"Running inference on {len(images)} images...")
    
    # Run inference
    # save=True will save annotated images to runs/detect/predict/
    results = model(images, save=True)

    print(f"Inference complete. Results saved to 'runs/detect/predict/'")

if __name__ == "__main__":
    run_inference()
