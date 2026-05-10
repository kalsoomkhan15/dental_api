# ── app.py — Complete Flask Backend ────────────────────────
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import io
import os
from ultralytics import YOLO
from tensorflow.keras.applications.resnet50 import preprocess_input as res_pre
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_pre

app = Flask(__name__)
CORS(app)

# ── Load all models once at startup ───────────────────────
print("Loading models...")
MODEL_DIR = 'models'

model_res = tf.saved_model.load(
    os.path.join(MODEL_DIR, 'resnet50')
)
model_eff = tf.saved_model.load(
    os.path.join(MODEL_DIR, 'efficientnetb0')
)
model_vgg = tf.saved_model.load(
    os.path.join(MODEL_DIR, 'vgg_cnn')
)
yolo_model = YOLO(
    os.path.join(MODEL_DIR, 'best.pt')
)
print("All models loaded ✅")

# ── Class names and health tips ────────────────────────────
CLASS_NAMES = ['mild', 'normal', 'severe']

HEALTH_TIPS = {
    'normal': {
        'message': 'Your teeth appear healthy! No signs of fluorosis detected.',
        'severity': 'Normal',
        'tips': [
            'Brush twice daily with fluoride toothpaste',
            'Floss regularly to maintain gum health',
            'Visit your dentist every 6 months',
            'Maintain a balanced diet low in sugar',
            'Stay hydrated with clean water'
        ]
    },
    'mild': {
        'message': 'Mild dental fluorosis detected. Early intervention is recommended.',
        'severity': 'Mild Fluorosis',
        'tips': [
            'Consult a dentist for professional assessment',
            'Consider using fluoride-free toothpaste',
            'Reduce fluoride intake if water fluoride is high',
            'Monitor teeth condition regularly',
            'Microabrasion treatment may be recommended by dentist'
        ]
    },
    'severe': {
        'message': 'Significant dental fluorosis detected. Please seek dental care.',
        'severity': 'Severe Fluorosis',
        'tips': [
            'Visit a dentist as soon as possible',
            'Treatment options include composite bonding',
            'Dental veneers may be recommended',
            'Avoid high-fluoride water sources',
            'Regular monitoring and professional care essential'
        ]
    }
}

# ── Preprocessing helper ───────────────────────────────────
def preprocess_image(img_array, model_type):
    img_resized = cv2.resize(img_array, (224, 224))
    img_batch   = np.expand_dims(
        img_resized.astype(np.float32), axis=0
    )
    if model_type == 'resnet':
        return res_pre(img_batch)
    elif model_type == 'efficientnet':
        return eff_pre(img_batch)
    else:
        return img_batch / 255.0

# ── Main prediction pipeline ───────────────────────────────
def run_pipeline(img_bgr):
    h, w = img_bgr.shape[:2]

    # Step 1 — YOLOv8 teeth detection + segmentation
    results = yolo_model(
        img_bgr, conf=0.25, verbose=False
    )[0]

    if results.masks is not None and \
       len(results.masks) > 0:
        best_idx = results.boxes.conf.argmax().item()
        mask     = results.masks.data[
            best_idx
        ].cpu().numpy()
        mask     = cv2.resize(mask, (w, h))
        mask     = (mask > 0.5).astype(np.uint8) * 255

        # Apply white background mask
        clean = np.ones_like(img_bgr) * 255
        for c in range(3):
            clean[:,:,c] = np.where(
                mask == 255, img_bgr[:,:,c], 255
            )

        # Crop to teeth region
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            x, y, bw, bh = cv2.boundingRect(
                max(contours, key=cv2.contourArea)
            )
            pad = 8
            x1  = max(0, x - pad)
            y1  = max(0, y - pad)
            x2  = min(w, x + bw + pad)
            y2  = min(h, y + bh + pad)
            roi = clean[y1:y2, x1:x2]
            if roi.size > 0:
                img_bgr = roi

    # Step 2 — Ensemble classification
    pred_res = model_res.predict(
        preprocess_image(img_bgr, 'resnet'),
        verbose=0
    )
    pred_eff = model_eff.predict(
        preprocess_image(img_bgr, 'efficientnet'),
        verbose=0
    )
    pred_vgg = model_vgg.predict(
        preprocess_image(img_bgr, 'vgg'),
        verbose=0
    )

    # Weighted ensemble
    ensemble   = (0.5 * pred_res +
                  0.3 * pred_eff +
                  0.2 * pred_vgg)
    class_idx  = int(np.argmax(ensemble[0]))
    confidence = float(ensemble[0][class_idx]) * 100
    class_name = CLASS_NAMES[class_idx]

    # Individual model confidences for transparency
    individual = {
        'resnet50': {
            CLASS_NAMES[i]: round(float(pred_res[0][i]) * 100, 2)
            for i in range(3)
        },
        'efficientnetb0': {
            CLASS_NAMES[i]: round(float(pred_eff[0][i]) * 100, 2)
            for i in range(3)
        },
        'vgg_cnn': {
            CLASS_NAMES[i]: round(float(pred_vgg[0][i]) * 100, 2)
            for i in range(3)
        }
    }

    return class_name, confidence, individual

# ── API Routes ─────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({
                'error': 'No image provided. Please upload an image file.'
            }), 400

        file    = request.files['image']

        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Read and convert image
        img_bytes = file.read()
        img_pil   = Image.open(
            io.BytesIO(img_bytes)
        ).convert('RGB')
        img_np    = np.array(img_pil)
        img_bgr   = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        # Run pipeline
        class_name, confidence, individual = run_pipeline(img_bgr)
        tips = HEALTH_TIPS[class_name]

        return jsonify({
            'prediction':   class_name,
            'severity':     tips['severity'],
            'confidence':   round(confidence, 2),
            'message':      tips['message'],
            'tips':         tips['tips'],
            'model_scores': individual,
            'status':       'success'
        })

    except Exception as e:
        return jsonify({
            'error':  str(e),
            'status': 'error'
        }), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':  'API is running ✅',
        'models':  ['resnet50', 'efficientnetb0',
                    'vgg_cnn', 'yolov8'],
        'classes': CLASS_NAMES
    })


@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': 'Dental Fluorosis Detection API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST — Upload teeth image for prediction',
            '/health':  'GET  — Check API status'
        }
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)