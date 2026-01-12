import json
import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm

def convert_to_yolo(json_path, image_source_dir, output_dir, split_ratios=(0.8, 0.1, 0.1)):
    """
    Convert Label Studio JSON annotations to YOLOv8 format and organize dataset.
    
    Args:
        json_path (str): Path to the Label Studio JSON annotation file.
        image_source_dir (str): Directory containing source images.
        output_dir (str): Directory to output the YOLOv8 dataset.
        split_ratios (tuple): (train, val, test) split ratios.
    """
    
    # Create directories
    base_dir = Path(output_dir)
    images_dir = base_dir / 'images'
    labels_dir = base_dir / 'labels'
    
    for split in ['train', 'val', 'test']:
        (images_dir / split).mkdir(parents=True, exist_ok=True)
        (labels_dir / split).mkdir(parents=True, exist_ok=True)
        
    # Load JSON annotations
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    print(f"Loaded {len(data)} image entries from {json_path}")
    
    # Process each image entry
    processed_count = 0
    missing_images = 0
    
    # Shuffle data for random split
    random.seed(42)
    random.shuffle(data)
    
    # Calculate split indices
    total = len(data)
    train_end = int(total * split_ratios[0])
    val_end = train_end + int(total * split_ratios[1])
    
    for i, item in tqdm(enumerate(data), total=total, desc="Processing images"):
        # Determine split
        if i < train_end:
            split = 'train'
        elif i < val_end:
            split = 'val'
        else:
            split = 'test'
            
        # Extract image filename
        image_path_raw = item['data']['image']
        # Handle "local-files" prefix or standard URL
        if 'd=' in image_path_raw:
             image_filename = image_path_raw.split('d=')[-1].split('&')[0] # extract filename from query param
        else:
            image_filename = os.path.basename(image_path_raw)
            
        source_image_path = Path(image_source_dir) / image_filename
        
        if not source_image_path.exists():
            # Try decoding URL encoding just in case
            import urllib.parse
            decoded_filename = urllib.parse.unquote(image_filename)
            source_image_path = Path(image_source_dir) / decoded_filename
            
            if not source_image_path.exists():
                # print(f"Warning: Image not found {source_image_path}")
                missing_images += 1
                continue
        
        # Copy image to destination
        dest_image_path = images_dir / split / image_filename
        shutil.copy2(source_image_path, dest_image_path)
        
        # Determine label path
        label_filename = os.path.splitext(image_filename)[0] + '.txt'
        dest_label_path = labels_dir / split / label_filename
        
        # Process Annotations
        # In Label Studio, "annotations" is a list. Usually we take the most recent one or the one marked as ground truth.
        # Here we'll iterate through all results in the first annotation if it exists.
        
        if not item.get('annotations'):
            continue
            
        annotation = item['annotations'][0] # Assuming first annotation is the main one
        if not annotation.get('result'):
            continue
            
        yolo_lines = []
        
        for result in annotation['result']:
            if result['type'] != 'rectanglelabels':
                continue
            
            # Label Studio stores coordinates in percentages (0-100)
            # x, y are top-left coordinates
            # width, height are percentages of image dimensions
            
            val = result['value']
            x = val['x']
            y = val['y']
            w = val['width']
            h = val['height']
            
            # Convert to YOLO format (normalized 0-1 centers)
            # x_center = (x + w/2) / 100
            # y_center = (y + h/2) / 100
            # w_norm = w / 100
            # h_norm = h / 100
            
            x_center = (x + w / 2) / 100.0
            y_center = (y + h / 2) / 100.0
            w_norm = w / 100.0
            h_norm = h / 100.0
            
            # Ensure values are within [0, 1]
            x_center = min(max(x_center, 0.0), 1.0)
            y_center = min(max(y_center, 0.0), 1.0)
            w_norm = min(max(w_norm, 0.0), 1.0)
            h_norm = min(max(h_norm, 0.0), 1.0)
            
            # Class ID is 0 for 'trailer_id' as it's the only class we care about for now
            # If multiple classes exist, valid['rectanglelabels'][0] would need mapping
            class_id = 0 
            
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
            
        # Write label file if we have annotations
        if yolo_lines:
            with open(dest_label_path, 'w') as f:
                f.write('\n'.join(yolo_lines))
                
        processed_count += 1

    print(f"Conversion complete.")
    print(f"Processed images: {processed_count}")
    print(f"Missing images: {missing_images}")
    print(f"Dataset saved to: {output_dir}")

if __name__ == "__main__":
    # Define paths
    JSON_PATH = r"c:\Users\User\Documents\Projects\yolo-ocr\20260111 2214.json"
    IMAGE_SOURCE_DIR = r"c:\Users\User\Documents\Projects\yolo-ocr\dataset\all"
    OUTPUT_DIR = r"c:\Users\User\Documents\Projects\yolo-ocr\dataset_yolo"
    
    # Run conversion
    if os.path.exists(OUTPUT_DIR):
        print(f"Output directory {OUTPUT_DIR} already exists. Deleting...")
        shutil.rmtree(OUTPUT_DIR)
        
    convert_to_yolo(JSON_PATH, IMAGE_SOURCE_DIR, OUTPUT_DIR)
