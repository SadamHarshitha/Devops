# app.py - Flask Application for Alzheimer Detection

from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import cv2
from PIL import Image
import io
import base64

app = Flask(__name__)

# Configuration
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['UPLOAD_FOLDER'] = '/tmp/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max 16MB
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Create upload folder if not exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load CNN model
MODEL_PATH = 'models/alzheimer_model.h5'
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Alzheimer classes (match with your model)
CLASS_NAMES = [
    'Moderate Demented',
    'Mild Demented',
    'Non Demented',
    'Very Mild Demented'
]

# Descriptions for each class
CLASS_DESCRIPTIONS = {
    'Moderate Demented': 'Moderate dementia. Requires assistance with daily activities.',
    'Mild Demented': 'Mild dementia. Difficulty with complex tasks and short-term memory.',
    'Non Demented': 'No signs of dementia detected. Normal cognitive function.',
    'Very Mild Demented': 'Very mild dementia. May experience slight memory loss.'
}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def preprocess_image(img_path):
    """
    Preprocess MRI image for prediction
    Adjust according to preprocessing used during training
    """
    try:
        # Load image
        img = image.load_img(img_path, target_size=(224, 224))
        
        # Convert to array
        img_array = image.img_to_array(img)
        
        # Normalize
        img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array

    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None


def get_prediction(img_path):

    if model is None:
        return None
    
    try:
        processed_img = preprocess_image(img_path)
        if processed_img is None:
            return None
        
        # Predict
        predictions = model.predict(processed_img)
        
        # Get index of highest probability
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        confidence = float(predictions[0][predicted_class_idx]) * 100
        
        # Get all probabilities
        all_probabilities = {
            CLASS_NAMES[i]: float(predictions[0][i]) * 100 
            for i in range(len(CLASS_NAMES))
        }
        
        # Sort descending
        sorted_probabilities = dict(sorted(
            all_probabilities.items(),
            key=lambda x: x[1],
            reverse=True
        ))
        
        result = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'all_probabilities': sorted_probabilities,
            'description': CLASS_DESCRIPTIONS.get(predicted_class, 'No description available')
        }
        
        return result

    except Exception as e:
        print(f"Error during prediction: {e}")
        return None


@app.route('/')
def index():
    """Homepage"""
    return render_template('index.html')


@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction page"""
    if request.method == 'GET':
        return render_template('predict.html')
    
    if request.method == 'POST':

        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']

        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Only PNG, JPG, JPEG allowed'}), 400
        
        try:
            # Save file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Predict
            result = get_prediction(filepath)

            if result is None:
                return jsonify({'error': 'Error processing image'}), 500
            
            # Convert to base64 for UI
            with open(filepath, 'rb') as f:
                img_data = base64.b64encode(f.read()).decode('utf-8')
            
            # Delete file
            os.remove(filepath)
            
            return jsonify({
                'success': True,
                'result': result,
                'image': img_data
            })
            
        except Exception as e:
            print(f"Error: {e}")
            return jsonify({'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for image prediction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    try:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        result = get_prediction(filepath)

        os.remove(filepath)

        if result is None:
            return jsonify({'error': 'Prediction failed'}), 500

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500





if __name__ == '__main__':
    # Development server
    app.run(debug=True, host='0.0.0.0', port=5000)
