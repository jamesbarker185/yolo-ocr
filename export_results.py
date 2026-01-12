from ultralytics import YOLO
import json
import os
import glob
from pathlib import Path

def export_results():
    # Path to the trained model
    model_path = r"runs\detect\yolov8_trailer_id\weights\best.pt"
    
    if not os.path.exists(model_path):
        print(f"Warning: Trained model not found at {model_path}")
        return

    # Load model
    model = YOLO(model_path)

    # Test images directory
    test_images_dir = r"dataset_yolo\images\test"
    
    # Get all images
    image_paths = glob.glob(os.path.join(test_images_dir, "*.*"))
    # Filter for image extensions
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_exts]

    print(f"Processing {len(image_paths)} images...")
    
    results_data = []

    # Run inference on all images
    # stream=True for generator (memory efficient)
    for result in model(image_paths, stream=True):
        image_path = result.path
        filename = os.path.basename(image_path)
        
        predictions = []
        
        # result.boxes contains the detection boxes
        for box in result.boxes:
            # Get normalized coordinates (x_center, y_center, width, height)
            # xywhn is a tensor, convert to list
            x, y, w, h = box.xywhn[0].tolist()
            
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            
            predictions.append({
                "class": cls_name,
                "confidence": conf,
                "box": [x, y, w, h] # Normalized [0-1] center_x, center_y, width, height
            })
            
        results_data.append({
            "filename": filename,
            "filepath": f"dataset_yolo/images/test/{filename}",
            "predictions": predictions
        })

    # Save to JSON
    output_file = "results.json"
    with open(output_file, 'w') as f:
        json.dump(results_data, f, indent=2)
        
    print(f"Export complete. Results saved to {output_file}")
    print(f"Total images processed: {len(results_data)}")

if __name__ == "__main__":
    export_results()
