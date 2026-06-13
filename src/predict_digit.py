"""
Handwritten Digit Recognition - Prediction Script
Loads a trained model and predicts a digit from a custom image.
Usage: python predict_digit.py path/to/image.png
"""

import sys
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model('models/digit_model.h5')
print("Model loaded successfully.")

def preprocess_image(image_path):
    """Read image, convert to grayscale, invert, resize to 28x28, normalize."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    # Invert colors (assumes black digit on white background)
    img = cv2.bitwise_not(img)
    # Resize to 28x28
    img = cv2.resize(img, (28, 28))
    # Normalize
    img = img.astype('float32') / 255.0
    # Reshape to (1,28,28,1)
    img = img.reshape(1, 28, 28, 1)
    return img

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict_digit.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    try:
        processed_img = preprocess_image(image_path)
        prediction = model.predict(processed_img)
        digit = np.argmax(prediction)
        confidence = np.max(prediction)
        print(f"Predicted digit: {digit} (confidence: {confidence:.2f})")
    except Exception as e:
        print(f"Error: {e}")