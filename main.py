
import numpy as np
import matplotlib.pyplot as plt

# Load BloodMNIST dataset
data = np.load("dataset/bloodmnist.npz")

# Access dataset
X_train = data["train_images"]
y_train = data["train_labels"]

X_val = data["val_images"]
y_val = data["val_labels"]

X_test = data["test_images"]
y_test = data["test_labels"]

# Display dataset information
print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Validation images:", X_val.shape)
print("Testing images:", X_test.shape)

print("Image dimensions:", X_train.shape[1:])
print("Number of classes:", len(np.unique(y_train)))

# Display 8 sample blood cell images
plt.figure(figsize=(10, 5))

for i in range(8):
    plt.subplot(2, 4, i + 1)
    plt.imshow(X_train[i])
    plt.title(f"Sample {i + 1}")
    plt.axis("off")

plt.tight_layout()
plt.show()



# Class distribution analysis

class_names = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature Granulocytes",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet"
]

# Count images in each class
class_counts = np.bincount(y_train.flatten())

# Display class distribution
print("\nClass Distribution:")

for i in range(len(class_names)):
    print(class_names[i], ":", class_counts[i])

# Plot class distribution
plt.figure(figsize=(9, 5))

plt.bar(class_names, class_counts)

plt.title("Blood Cell Class Distribution")
plt.xlabel("Blood Cell Categories")
plt.ylabel("Number of Images")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


import cv2

# Step 14: Image Preprocessing

# Select one sample image
sample_image = X_train[0]

# RGB to Grayscale
gray_image = cv2.cvtColor(sample_image, cv2.COLOR_RGB2GRAY)

# RGB to HSV
hsv_image = cv2.cvtColor(sample_image, cv2.COLOR_RGB2HSV)

# Display original, grayscale and HSV images
plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(sample_image)
plt.title("Original RGB Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gray_image, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(hsv_image)
plt.title("HSV Image")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Original Image Shape:", sample_image.shape)
print("Grayscale Image Shape:", gray_image.shape)
print("HSV Image Shape:", hsv_image.shape)



# Step 15: Histogram Analysis and Contrast Enhancement

# Convert grayscale image to uint8 if required
gray_image = gray_image.astype(np.uint8)

# Apply Histogram Equalization
equalized_image = cv2.equalizeHist(gray_image)

# Display original and enhanced images
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(gray_image, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(equalized_image, cmap="gray")
plt.title("Histogram Equalized Image")
plt.axis("off")

plt.tight_layout()
plt.show()

# Plot histograms
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.hist(gray_image.ravel(), bins=256, range=(0, 256))
plt.title("Original Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.subplot(1, 2, 2)
plt.hist(equalized_image.ravel(), bins=256, range=(0, 256))
plt.title("Equalized Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

print("Histogram analysis completed.")



# Step 16: Image Smoothing, Denoising and Sharpening

# Gaussian Blur
gaussian_image = cv2.GaussianBlur(gray_image, (3, 3), 0)

# Median Filtering
median_image = cv2.medianBlur(gray_image, 3)

# Image Sharpening
kernel = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])

sharpened_image = cv2.filter2D(gray_image, -1, kernel)

# Display all results
plt.figure(figsize=(10, 7))

plt.subplot(2, 2, 1)
plt.imshow(gray_image, cmap="gray", interpolation="nearest")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gaussian_image, cmap="gray", interpolation="nearest")
plt.title("Gaussian Blur")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(median_image, cmap="gray", interpolation="nearest")
plt.title("Median Filtering")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(sharpened_image, cmap="gray", interpolation="nearest")
plt.title("Sharpened Image")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Image smoothing, denoising and sharpening completed.")



# Step 17: Edge Detection

# Sobel Edge Detection
sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)

# Combine horizontal and vertical edges
sobel_image = cv2.magnitude(sobel_x, sobel_y)

# Convert to display format
sobel_image = cv2.normalize(
    sobel_image, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# Canny Edge Detection
canny_image = cv2.Canny(gray_image, 50, 150)

# Display results
plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(gray_image, cmap="gray", interpolation="nearest")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(sobel_image, cmap="gray", interpolation="nearest")
plt.title("Sobel Edges")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(canny_image, cmap="gray", interpolation="nearest")
plt.title("Canny Edges")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Sobel and Canny edge detection completed.")




# Step 18: Morphological Operations

# Convert grayscale image into binary image
_, binary_image = cv2.threshold(
    gray_image, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Create a 3x3 kernel
kernel = np.ones((3, 3), np.uint8)

# Apply morphological operations
erosion = cv2.erode(binary_image, kernel, iterations=1)
dilation = cv2.dilate(binary_image, kernel, iterations=1)

opening = cv2.morphologyEx(
    binary_image, cv2.MORPH_OPEN, kernel
)

closing = cv2.morphologyEx(
    binary_image, cv2.MORPH_CLOSE, kernel
)

# Display results
images = [
    binary_image, erosion, dilation, opening, closing
]

titles = [
    "Binary Image", "Erosion", "Dilation",
    "Opening", "Closing"
]

plt.figure(figsize=(12, 5))

for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(images[i], cmap="gray", interpolation="nearest")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()

print("Morphological operations completed.")



# Step 19: Image Segmentation Using Thresholding

# Convert grayscale image to binary
_, binary = cv2.threshold(
    gray_image, 127, 255, cv2.THRESH_BINARY
)

# Binary Inverse Thresholding
_, binary_inverse = cv2.threshold(
    gray_image, 127, 255, cv2.THRESH_BINARY_INV
)

# Adaptive Thresholding
adaptive = cv2.adaptiveThreshold(
    gray_image, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11, 2
)

# Otsu's Thresholding
_, otsu = cv2.threshold(
    gray_image, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Display results
images = [gray_image, binary, binary_inverse, adaptive, otsu]

titles = [
    "Original Grayscale",
    "Binary Threshold",
    "Binary Inverse",
    "Adaptive Threshold",
    "Otsu Threshold"
]

plt.figure(figsize=(12, 5))

for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(images[i], cmap="gray", interpolation="nearest")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()

print("Image segmentation completed.")



# Step 20: Frequency Domain Analysis using DFT / FFT

# Apply 2D Fourier Transform
dft = cv2.dft(
    np.float32(gray_image),
    flags=cv2.DFT_COMPLEX_OUTPUT
)

# Shift zero frequency to the center
dft_shift = np.fft.fftshift(dft)

# Calculate magnitude spectrum
magnitude_spectrum = cv2.magnitude(
    dft_shift[:, :, 0],
    dft_shift[:, :, 1]
)

# Apply logarithmic transformation
magnitude_spectrum = 20 * np.log(
    magnitude_spectrum + 1
)

# Display results
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(gray_image, cmap="gray", interpolation="nearest")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(magnitude_spectrum, cmap="gray", interpolation="nearest")
plt.title("DFT Magnitude Spectrum")
plt.axis("off")

plt.tight_layout()
plt.show()

print("DFT frequency analysis completed.")



# Step 21: Low-Pass and High-Pass Filtering

# Apply DFT
dft = cv2.dft(
    np.float32(gray_image),
    flags=cv2.DFT_COMPLEX_OUTPUT
)

# Shift frequency components
dft_shift = np.fft.fftshift(dft)

# Get image dimensions
rows, cols = gray_image.shape
crow, ccol = rows // 2, cols // 2

# Create a mask
mask = np.zeros((rows, cols, 2), np.uint8)

# Low-Pass Filter
mask[crow-5:crow+5, ccol-5:ccol+5] = 1

# Apply Low-Pass Filter
low_pass = dft_shift * mask

# Apply High-Pass Filter
high_pass = dft_shift * (1 - mask)

# Convert Low-Pass result back to image
low_ishift = np.fft.ifftshift(low_pass)
low_image = cv2.idft(low_ishift)
low_image = cv2.magnitude(
    low_image[:, :, 0], low_image[:, :, 1]
)

# Convert High-Pass result back to image
high_ishift = np.fft.ifftshift(high_pass)
high_image = cv2.idft(high_ishift)
high_image = cv2.magnitude(
    high_image[:, :, 0], high_image[:, :, 1]
)

# Normalize results for display
low_image = cv2.normalize(
    low_image, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

high_image = cv2.normalize(
    high_image, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# Display results
plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(gray_image, cmap="gray", interpolation="nearest")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(low_image, cmap="gray", interpolation="nearest")
plt.title("Low-Pass Filter")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(high_image, cmap="gray", interpolation="nearest")
plt.title("High-Pass Filter")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Low-pass and high-pass filtering completed.")



# Step 22: Image Compression

# Convert grayscale image to uint8
compression_image = gray_image.astype(np.uint8)

# Save image using JPEG (Lossy Compression)
cv2.imwrite(
    "sample_images/compressed.jpg",
    compression_image,
    [cv2.IMWRITE_JPEG_QUALITY, 50]
)

# Save image using PNG (Lossless Compression)
cv2.imwrite(
    "sample_images/compressed.png",
    compression_image
)

# Read compressed images
jpeg_image = cv2.imread(
    "sample_images/compressed.jpg",
    cv2.IMREAD_GRAYSCALE
)

png_image = cv2.imread(
    "sample_images/compressed.png",
    cv2.IMREAD_GRAYSCALE
)

# Get file sizes
import os

jpeg_size = os.path.getsize(
    "sample_images/compressed.jpg"
)

png_size = os.path.getsize(
    "sample_images/compressed.png"
)

# Display images
plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(compression_image, cmap="gray", interpolation="nearest")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(jpeg_image, cmap="gray", interpolation="nearest")
plt.title("JPEG Compression")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(png_image, cmap="gray", interpolation="nearest")
plt.title("PNG Compression")
plt.axis("off")

plt.tight_layout()
plt.show()

print("JPEG file size:", jpeg_size, "bytes")
print("PNG file size:", png_size, "bytes")
print("Image compression completed.")



# Step 23: Feature Extraction

# 1. Colour Features
red_mean = np.mean(sample_image[:, :, 0])
green_mean = np.mean(sample_image[:, :, 1])
blue_mean = np.mean(sample_image[:, :, 2])

# 2. Shape Features
# Use thresholding to identify the cell region
_, shape_binary = cv2.threshold(
    gray_image, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Find contours
contours, _ = cv2.findContours(
    shape_binary,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if len(contours) > 0:
    largest_contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(largest_contour)
    perimeter = cv2.arcLength(largest_contour, True)
else:
    area = 0
    perimeter = 0

# 3. Texture Features
texture_mean = np.mean(gray_image)
texture_std = np.std(gray_image)

# Display extracted features
print("\nExtracted Image Features")

print("\nColour Features:")
print("Red Mean:", red_mean)
print("Green Mean:", green_mean)
print("Blue Mean:", blue_mean)

print("\nShape Features:")
print("Area:", area)
print("Perimeter:", perimeter)

print("\nTexture Features:")
print("Texture Mean:", texture_mean)
print("Texture Standard Deviation:", texture_std)

print("\nFeature extraction completed.")



# Step 24: Feature Selection

from sklearn.feature_selection import VarianceThreshold

# Extract features from 500 training images
feature_data = []

for i in range(500):
    image = X_train[i]

    # Convert RGB to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Colour features
    r_mean = np.mean(image[:, :, 0])
    g_mean = np.mean(image[:, :, 1])
    b_mean = np.mean(image[:, :, 2])

    # Shape features
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
    else:
        area = 0
        perimeter = 0

    # Texture features
    texture_mean = np.mean(gray)
    texture_std = np.std(gray)

    feature_data.append([
        r_mean, g_mean, b_mean,
        area, perimeter,
        texture_mean, texture_std
    ])

# Convert features into NumPy array
feature_data = np.array(feature_data)

# Feature names
feature_names = [
    "Red Mean", "Green Mean", "Blue Mean",
    "Area", "Perimeter",
    "Texture Mean", "Texture Std"
]

# Apply Variance Threshold
selector = VarianceThreshold(threshold=0.01)
selected_features = selector.fit_transform(feature_data)

# Display selected features
selected_mask = selector.get_support()

print("\nFeature Selection Results")

print("Original number of features:", len(feature_names))
print("Selected number of features:", selected_features.shape[1])

print("\nSelected Features:")

for name, selected in zip(feature_names, selected_mask):
    if selected:
        print(name)

print("\nFeature selection completed.")



# Step 25: Blood Cell Classification

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Get labels for the 500 images
labels = y_train[:500].flatten()

# Split data into training and testing sets
X_train_features, X_test_features, y_train_labels, y_test_labels = train_test_split(
    selected_features,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    random_state=42
)

# Train the model
model.fit(X_train_features, y_train_labels)

# Predict test data
y_pred = model.predict(X_test_features)

# Calculate accuracy
accuracy = accuracy_score(y_test_labels, y_pred)

print("\nBlood Cell Classification Results")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Display classification report
class_names = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature Granulocytes",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet"
]

print("\nClassification Report:")
print(classification_report(
    y_test_labels,
    y_pred,
    labels=np.arange(8),
    target_names=class_names,
    zero_division=0
))

# Display confusion matrix
cm = confusion_matrix(
    y_test_labels,
    y_pred,
    labels=np.arange(8)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(10, 8))
display.plot(ax=ax, cmap="Blues", xticks_rotation=45)
plt.title("Blood Cell Classification - Confusion Matrix")
plt.tight_layout()
plt.show()

print("Blood cell classification completed.")



# Step 26: Model Evaluation

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

# Calculate performance metrics
accuracy = accuracy_score(y_test_labels, y_pred)

precision = precision_score(
    y_test_labels, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test_labels, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test_labels, y_pred,
    average="weighted",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test_labels, y_pred
)

# Display results
print("\nMODEL PERFORMANCE EVALUATION")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("Balanced Accuracy:", round(balanced_acc, 4))

print("\nModel evaluation completed.")



# Step 27: Final Model Training and Saving

from sklearn.pipeline import Pipeline
import joblib

# Use the extracted features and corresponding labels
X_features = feature_data
y_labels = y_train[:500].flatten()

# Split data before feature selection
X_train_final, X_test_final, y_train_final, y_test_final = train_test_split(
    X_features,
    y_labels,
    test_size=0.2,
    random_state=42,
    stratify=y_labels
)

# Create a pipeline for feature selection and classification
final_model = Pipeline([
    ("feature_selection", VarianceThreshold(threshold=0.01)),
    ("classifier", RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42
    ))
])

# Train the final model
final_model.fit(X_train_final, y_train_final)

# Evaluate on unseen test data
final_predictions = final_model.predict(X_test_final)

final_accuracy = accuracy_score(
    y_test_final, final_predictions
)

print("\nFINAL MODEL RESULTS")
print("Accuracy:", round(final_accuracy * 100, 2), "%")

# Save trained model
joblib.dump(
    final_model,
    "models/blood_cell_model.pkl"
)

print("Model saved successfully!")



# Export sample images for dashboard upload

import os

os.makedirs("sample_images", exist_ok=True)

class_names = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature_Granulocytes",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet"
]

# Save one image from each class
saved_classes = []

for i in range(len(X_train)):
    label = int(y_train[i][0])

    if label not in saved_classes:
        image = X_train[i]

        filename = f"sample_images/{class_names[label]}.png"

        cv2.imwrite(
            filename,
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )

        saved_classes.append(label)

    if len(saved_classes) == 8:
        break

print("8 sample blood cell images saved successfully!")
