# Handwritten Digit Recognition using CNN

## Intern Information
- **Intern ID:** [CITS779]
- **Full Name:** [VANA HARITHA]
- **No. of Weeks:** 2 Weeks
- **Project Name:** Handwritten Digit Recognition

## Project Scope
This project implements a Convolutional Neural Network (CNN) to recognize handwritten digits (0-9) using the MNIST dataset. The model achieves 99.06% test accuracy. It includes training visualization and a script to predict digits from custom images.

## Technologies Used
- Python 3.8+
- TensorFlow / Keras
- OpenCV
- Matplotlib
- NumPy

## Project Structure
handwritten_digit_recognition/
├── src/
│ ├── train_model.py
│ └── predict_digit.py
├── models/
│ └── digit_model.h5
├── outputs/
│ ├── training_plot.png
│ └── sample_predictions.png
├── screenshots/
│ ├── test_accuracy.png
│ ├── training_plot.png
│ ├── sample_predictions.png
│ └── prediction_result.png
├── README.md
└── requirements.txt


## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Train the model: `python src/train_model.py`
3. Predict a custom digit: `python src/predict_digit.py path/to/digit.png`

## Results
- **Test Accuracy:** 99.06%
- **Model saved:** `models/digit_model.h5`

## Sample Outputs
### Training Plot
![Training Plot](screenshots/training_plot.png)

### Sample Predictions on Test Set
![Sample Predictions](screenshots/sample_predictions.png)

### Custom Digit Prediction
![Prediction Result](screenshots/prediction_result.png)

## GitHub Repository
[https://github.com/Haritha-Vana/handwritten-digit-recognition]