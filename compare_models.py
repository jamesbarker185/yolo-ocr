from ultralytics import YOLO
import argparse
import json
import os
import glob
import time
from tqdm import tqdm
import pandas as pd

def compare_models(test_images_dir, output_dir):
    models = {
        "YOLOv8n": r"runs\detect\yolov8_trailer_id\weights\best.pt",
        "YOLO11n": r"runs\detect\yolo11_trailer_id\weights\best.pt"
    }
    
    # Check if models exist
    for name, path in models.items():
        if not os.path.exists(path):
            print(f"Error: Model {name} not found at {path}")
            return

    os.makedirs(output_dir, exist_ok=True)
    
    # load images
    image_paths = glob.glob(os.path.join(test_images_dir, "*.jpeg")) # Adjust extension if needed
    if not image_paths:
        print(f"No .jpeg images found in {test_images_dir}")
        return

    print(f"Comparing models on {len(image_paths)} test images...")
    
    comparison_results = []
    
    for name, path in models.items():
        print(f"\nEvaluating {name}...")
        model = YOLO(path)
        
        # 1. Validation Metrics (from val set usually, but we can run val() explicitly)
        # However, for fair comparison let's run val() on the configured 'val' set first
        print(f"  > Running validation on 'data.yaml'...")
        metrics = model.val(data="data.yaml", verbose=False)
        
        val_map50 = metrics.box.map50
        val_map5095 = metrics.box.map
        val_precision = metrics.box.mp
        val_recall = metrics.box.mr
        
        print(f"  > Validation Metrics: mAP@50={val_map50:.4f}, mAP@50-95={val_map5095:.4f}")
        
        # 2. Test Set Inference Speed & Predictions
        print(f"  > Running inference on test set...")
        model_predictions = []
        total_inference_time = 0
        
        for img_path in tqdm(image_paths, desc=f"{name} Inference"):
            filename = os.path.basename(img_path)
            
            start_time = time.time()
            results = model(img_path, verbose=False)
            end_time = time.time()
            
            inference_ms = (end_time - start_time) * 1000
            total_inference_time += inference_ms
            
            preds = []
            for r in results:
                for box in r.boxes:
                     preds.append({
                        "class": model.names[int(box.cls[0])],
                        "confidence": float(box.conf[0]),
                        "box": box.xywhn[0].tolist()
                    })
            
            model_predictions.append({
                "filename": filename,
                "filepath": img_path, # keep absolute or relative? relative for web
                "predictions": preds,
                "inference_time_ms": inference_ms
            })
            
        avg_inference = total_inference_time / len(image_paths)
        
        # Save detailed json for this model
        with open(os.path.join(output_dir, f"results_{name}.json"), 'w') as f:
            json.dump(model_predictions, f, indent=2)
            
        comparison_results.append({
            "Model": name,
            "mAP@50": val_map50,
            "mAP@50-95": val_map5095,
            "Precision": val_precision,
            "Recall": val_recall,
            "Avg Inference Time (ms)": avg_inference
        })
        
    # Create Summary DataFrame
    df = pd.DataFrame(comparison_results)
    print("\n\n================ MODEL COMPARISON RESULTS ================")
    print(df.to_string(index=False))
    print("==========================================================\n")
    
    # Save CSV
    df.to_csv(os.path.join(output_dir, "comparison_summary.csv"), index=False)
    print(f"Detailed results saved to {output_dir}")

if __name__ == "__main__":
    compare_models(
        test_images_dir=r"dataset_yolo\images\test",
        output_dir="model_comparison"
    )
