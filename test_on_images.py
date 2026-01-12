import argparse
import os
import glob
import json
import time
from ultralytics import YOLO
from tqdm import tqdm

def batch_test(input_dir, output_dir, model_path):
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    # Load model
    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)

    # Prepare output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get images
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    image_paths = []
    for ext in valid_exts:
        # Recursive search
        image_paths.extend(glob.glob(os.path.join(input_dir, "**", f"*{ext}"), recursive=True))
    
    if not image_paths:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_paths)} images. Starting inference...")
    
    results_data = []
    
    start_total_batch = time.time()
    
    count = 0
    for img_path in tqdm(image_paths):
        try:
            filename = os.path.basename(img_path)
            
            # Run inference
            # save=True will save the annotated image to runs/detect/predict... which might be messy/duplicated
            # We can save manually if needed, or just collect JSON results. 
            # Let's collect JSON and optionally save annotated image if requested (omitted for speed/simplicity unless asked)
            
            start_img = time.time()
            results = model(img_path, verbose=False) # verbose=False to reduce clutter
            inference_time = time.time() - start_img
            
            predictions = []
            for result in results:
                for box in result.boxes:
                    x, y, w, h = box.xywhn[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]
                    
                    predictions.append({
                        "class": cls_name,
                        "confidence": conf,
                        "box": [x, y, w, h]
                    })
            
            results_data.append({
                "filename": filename,
                "filepath": img_path,
                "predictions": predictions,
                "inference_time_ms": round(inference_time * 1000, 2)
            })
            count += 1
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    total_batch_time = time.time() - start_total_batch
    avg_time = total_batch_time / count if count > 0 else 0
    
    # Save JSON results
    json_path = os.path.join(output_dir, "batch_results.json")
    with open(json_path, 'w') as f:
        json.dump(results_data, f, indent=2)
        
    print(f"\nBatch processing complete!")
    print(f"Processed {count} images in {total_batch_time:.2f} seconds.")
    print(f"Average time per image: {avg_time*1000:.2f} ms")
    print(f"Results saved to {json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLOv8 batch inference on a folder of images")
    parser.add_argument("--input", required=True, help="Path to input directory containing images")
    parser.add_argument("--output", default="batch_output", help="Path to output directory")
    parser.add_argument("--model", default=r"runs\detect\yolov8_trailer_id\weights\best.pt", help="Path to trained model .pt file")
    
    args = parser.parse_args()
    
    batch_test(args.input, args.output, args.model)
