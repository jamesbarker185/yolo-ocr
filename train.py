from ultralytics import YOLO

def train():
    # Load a model
    model = YOLO("yolov8n.pt")  # load a pretrained model (nano version for speed)

    # Train the model
    # data argument should point to your data.yaml file
    results = model.train(
        data=r"c:\Users\User\Documents\Projects\yolo-ocr\data.yaml", 
        epochs=100, 
        imgsz=640, 
        batch=16, 
        name='yolov8_trailer_id'
        # device=0  # removed to allow auto-selection (cpu/gpu)
    )
    
    print("Training finished.")

if __name__ == "__main__":
    train()
