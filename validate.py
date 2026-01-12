from ultralytics import YOLO
import os

def validate():
    # Path to the trained model weights
    # After training, your best model will be saved here
    model_path = r"runs\detect\yolov8_trailer_id\weights\best.pt"
    
    if not os.path.exists(model_path):
        print(f"Warning: Trained model not found at {model_path}")
        print("Using pretrained 'yolov8n.pt' for demonstration purposes.")
        model_path = "yolov8n.pt"
        
    # Load the model
    model = YOLO(model_path)

    # Validate the model
    print(f"Validating model: {model_path}...")
    metrics = model.val(data=r"c:\Users\User\Documents\Projects\yolo-ocr\data.yaml")
    
    # Print results
    print(f"mAP@50-95: {metrics.box.map}")
    print(f"mAP@50:    {metrics.box.map50}")
    print(f"Precision: {metrics.box.mp}")
    print(f"Recall:    {metrics.box.mr}")

if __name__ == "__main__":
    validate()
