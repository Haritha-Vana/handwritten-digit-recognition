"""
Handwritten Digit Recognition - Training Script
Trains a CNN on MNIST dataset and saves the model.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np
import os

# Create outputs folder if not exists
os.makedirs('../outputs', exist_ok=True)
os.makedirs('../models', exist_ok=True)

# 1. Load and preprocess MNIST data
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixel values to range [0,1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Reshape to add channel dimension (28,28,1) for CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Convert labels to categorical (one-hot encoding)
y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")

# 2. Build CNN model
model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# 3. Train the model
history = model.fit(x_train, y_train,
                    epochs=10,
                    batch_size=128,
                    validation_split=0.1,
                    verbose=1)

# 4. Evaluate on test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")

# 5. Save the model
model.save('../models/digit_model.h5')
print("Model saved to ../models/digit_model.h5")

# 6. Plot training history
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.savefig('../outputs/training_plot.png')
print("Training plot saved to ../outputs/training_plot.png")

# 7. Show some predictions on test images
num_samples = 5
sample_indices = np.random.choice(len(x_test), num_samples, replace=False)
predictions = model.predict(x_test[sample_indices])
predicted_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(y_test[sample_indices], axis=1)

plt.figure(figsize=(10,4))
for i, idx in enumerate(sample_indices):
    plt.subplot(1, num_samples, i+1)
    plt.imshow(x_test[idx].reshape(28,28), cmap='gray')
    plt.title(f'True:{true_classes[i]}\nPred:{predicted_classes[i]}')
    plt.axis('off')
plt.savefig('../outputs/sample_predictions.png')
print("Sample predictions saved to ../outputs/sample_predictions.png")