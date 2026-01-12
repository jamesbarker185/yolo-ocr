from ultralytics import YOLO

def train_yolo11():
    # Load YOLO11n pretrained model
    # Note: 'yolo11n.pt' should be in the current directory or will be downloaded
    model = YOLO("yolo11n.pt") 

    print("Starting YOLO11n Training...")
    
    # Train using the exact same parameters as YOLOv8n
    results = model.train(
        data=r"c:\Users\User\Documents\Projects\yolo-ocr\data.yaml", 
        epochs=100, 
        imgsz=640, 
        batch=16, 
        name='yolo11_trailer_id', # Specific name for keeping results separate
        exist_ok=True # Overwrite existing project/name if it exists
    )
    
    print("YOLO11n Training finished.")
    print(f"Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_yolo11()
