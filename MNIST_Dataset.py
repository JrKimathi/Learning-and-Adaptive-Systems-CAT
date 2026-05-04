# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers


# LOAD THE DATASET

# MNIST dataset contains handwritten digits (0–9)
# Images are 28x28 pixels, with values ranging from 0 to 255
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()



# PREPROCESS THE DATA

# Convert pixel values to float and normalize them to the range [0, 1]
# This helps the model train more efficiently
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Flatten each 28x28 image into a 1D vector of 784 elements
# Dense (fully connected) networks expect flat input vectors
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Display dataset sizes
print(f"Training samples: {x_train.shape[0]}")  
print(f"Test samples: {x_test.shape[0]}")     


# BUILD THE MODEL

# Define a simple feedforward neural network (Multilayer Perceptron)
model = keras.Sequential([
    # First hidden layer with 128 neurons and ReLU activation
    layers.Dense(128, activation="relu", input_shape=(784,)),

    # Dropout layer to reduce overfitting by randomly disabling 20% of neurons
    layers.Dropout(0.2),

    # Second hidden layer with 64 neurons
    layers.Dense(64, activation="relu"),

    # Output layer with 10 neurons (one for each digit class)
    # Softmax converts outputs into probability distribution
    layers.Dense(10, activation="softmax")
])



# COMPILE THE MODEL

# Configure how the model learns
model.compile(
    optimizer="adam",  # Adaptive optimizer that adjusts learning rate
    loss="sparse_categorical_crossentropy",  # Suitable for integer labels (0–9)
    metrics=["accuracy"]  # Track accuracy during training
)

# Print model architecture
model.summary()


# TRAIN THE MODEL

# Train the model using training data
history = model.fit(
    x_train,
    y_train,
    epochs=10,          # Number of full passes through the dataset
    batch_size=128,     # Number of samples per gradient update
    validation_split=0.1  # Reserve 10% of training data for validation
)


# EVALUATE ON TEST DATA

# Measure model performance on unseen test data
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")



# VISUALISE PREDICTIONS
# 
# # Generate predictions for test data
predictions = model.predict(x_test)

# Create a 2x5 grid to display sample predictions
fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):
    # Display the image (reshape back to 28x28)
    ax.imshow(x_test[i].reshape(28, 28), cmap="gray")

    # Get predicted label (highest probability)
    predicted = np.argmax(predictions[i])
    true_label = y_test[i]

    # Color title green if correct, red if incorrect
    color = "green" if predicted == true_label else "red"

    ax.set_title(f"Pred: {predicted} True: {true_label}", color=color, fontsize=10)
    ax.axis("off")

plt.suptitle("MNIST Digit Predictions (green = correct, red = wrong)")
plt.tight_layout()
plt.show()

# PLOT TRAINING HISTORY
# Visualize how accuracy and loss changed over time

plt.figure(figsize=(10, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Model Accuracy over Epochs")

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Model Loss over Epochs")

plt.tight_layout()
plt.show()