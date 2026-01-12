from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import io
import os
from PIL import Image
import numpy as np

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global model variable
model = None

def load_model():
    global model
    model_path = r"runs\detect\yolov8_trailer_id\weights\best.pt"
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        model = YOLO(model_path)
    else:
        print("Warning: Model not found! Inference will fail.")

@app.route('/predict', methods=['POST'])
def predict():
    import time
    start_total = time.time()
    
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
        
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No image selected"}), 400
        
    try:
        # Read image to memory
        start_preprocess = time.time()
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes))
        width, height = image.size
        preprocess_time = time.time() - start_preprocess
        
        # Run inference
        start_inference = time.time()
        results = model(image)
        inference_time = time.time() - start_inference
        
        # Process results
        start_postprocess = time.time()
        predictions = []
        for result in results:
            for box in result.boxes:
                # Get normalized coordinates
                x, y, w, h = box.xywhn[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                
                predictions.append({
                    "class": cls_name,
                    "confidence": conf,
                    "box": [x, y, w, h]
                })
        postprocess_time = time.time() - start_postprocess
        total_time = time.time() - start_total
        
        return jsonify({
            "filename": file.filename,
            "dimensions": [width, height],
            "predictions": predictions,
            "timing": {
                "preprocess_ms": round(preprocess_time * 1000, 2),
                "inference_ms": round(inference_time * 1000, 2),
                "postprocess_ms": round(postprocess_time * 1000, 2),
                "total_ms": round(total_time * 1000, 2)
            }
        })
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000)
