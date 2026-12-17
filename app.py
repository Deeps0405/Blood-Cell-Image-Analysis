
import streamlit as st
import numpy as np
import cv2
import joblib
import pandas as pd
from PIL import Image
from pathlib import Path

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Blood Cell AI Analysis",
    page_icon="🔬",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "blood_cell_model.pkl"

# =====================================
# 2. CUSTOM CSS
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #101827;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #172438;
}

h1, h2, h3 {
    color: #38D9C5 !important;
}

p, label, span {
    color: #FFFFFF !important;
}

/* Upload section */
[data-testid="stFileUploader"] {
    background-color: #1E293B !important;
    border-radius: 12px;
    padding: 15px;
}

/* Upload instructions */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] p {
    color: #000000 !important;
}

/* Upload button */
[data-testid="stFileUploader"] button {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border: 1px solid #FFFFFF !important;
    border-radius: 8px;
    font-weight: bold;
}

[data-testid="stFileUploader"] button p {
    color: #000000 !important;
}

/* Info messages */
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: #000000 !important;
}

/* Predict button */
div.stButton > button {
    background-color: #14B8A6;
    color: white !important;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #0F9488;
    color: white !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# 3. LOAD MODEL
# =====================================

if not MODEL_PATH.exists():
    st.error("Model file not found in models folder.")
    st.stop()

model = joblib.load(MODEL_PATH)

# =====================================
# 4. CLASS NAMES
# =====================================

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

# =====================================
# 5. FEATURE EXTRACTION
# =====================================

def extract_features(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    r_mean = np.mean(image[:, :, 0])
    g_mean = np.mean(image[:, :, 1])
    b_mean = np.mean(image[:, :, 2])

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) > 0:

        largest = max(
            contours,
            key=cv2.contourArea
        )

        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)

    else:

        area = 0
        perimeter = 0

    texture_mean = np.mean(gray)
    texture_std = np.std(gray)

    return np.array([[
        r_mean,
        g_mean,
        b_mean,
        area,
        perimeter,
        texture_mean,
        texture_std
    ]])

# =====================================
# 6. SIDEBAR
# =====================================

with st.sidebar:

    st.title("🔬 Blood Cell AI")

    st.write("Image Processing & Classification")

    st.divider()

    st.subheader("Project Information")

    st.write("**Domain:** Digital Image Processing")
    st.write("**Dataset:** BloodMNIST")
    st.write("**Classes:** 8 Blood Cell Types")
    st.write("**Algorithm:** Random Forest")

    st.divider()

    st.subheader("Project Modules")

    st.write("1. Image Acquisition")
    st.write("2. Image Preprocessing")
    st.write("3. Image Enhancement")
    st.write("4. Image Segmentation")
    st.write("5. Feature Extraction")
    st.write("6. Machine Learning")

    st.divider()

    st.caption("Educational project only.")

# =====================================
# 7. MAIN HEADING
# =====================================

st.title("AI-Based Intelligent Image Processing")

st.subheader("Blood Cell Image Analysis System")

st.write(
    "Upload a microscopic blood cell image to perform "
    "image processing, feature extraction and classification."
)

st.divider()


# =====================================
# 8. IMAGE ACQUISITION
# =====================================

st.header("📤 Image Acquisition")

image_source = st.radio(
    "Choose Image Source",
    ["Upload Your Own Image", "Choose Sample Image"],
    horizontal=True
)

selected_image = None

if image_source == "Upload Your Own Image":

    uploaded_file = st.file_uploader(
        "Upload a blood cell image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        selected_image = Image.open(
            uploaded_file
        ).convert("RGB")

else:

    sample_files = {
        "Basophil": "Basophil.png",
        "Eosinophil": "Eosinophil.png",
        "Erythroblast": "Erythroblast.png",
        "Immature Granulocytes": "Immature_Granulocytes.png",
        "Lymphocyte": "Lymphocyte.png",
        "Monocyte": "Monocyte.png",
        "Neutrophil": "Neutrophil.png",
        "Platelet": "Platelet.png"
    }

    selected_sample = st.selectbox(
        "Select a Blood Cell Sample",
        list(sample_files.keys())
    )

    sample_path = (
        BASE_DIR / "sample_images" /
        sample_files[selected_sample]
    )

    if sample_path.exists():

        selected_image = Image.open(
            sample_path
        ).convert("RGB")

        st.image(
            selected_image,
            caption=selected_sample,
            width=200
        )

    else:
        st.error("Sample image not found.")

if selected_image is not None:

    try:

        # Resize for model processing
        image = selected_image.resize(
            (28, 28),
            Image.Resampling.LANCZOS
        )

        image_array = np.array(image)


        # =====================================
        # 9. BASIC IMAGE PROCESSING
        # =====================================

        gray = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2GRAY
        )

        enhanced = cv2.equalizeHist(gray)

        # =====================================
        # 10. IMAGE FILTERING
        # =====================================

        gaussian_image = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        median_image = cv2.medianBlur(
            gray,
            3
        )

        # Image Sharpening
        sharpening_kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        sharpened_image = cv2.filter2D(
            gray,
            -1,
            sharpening_kernel
        )

        # =====================================
        # 11. THRESHOLDING AND SEGMENTATION
        # =====================================

        # Otsu Thresholding
        _, segmented = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Binary Thresholding
        _, binary_image = cv2.threshold(
            gray, 127, 255, cv2.THRESH_BINARY
        )

        # Inverse Thresholding
        _, inverse_image = cv2.threshold(
            gray, 127, 255, cv2.THRESH_BINARY_INV
        )

        # Adaptive Thresholding
        adaptive_image = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

        # =====================================
        # 12. CONTOUR DETECTION
        # =====================================

        contours, _ = cv2.findContours(
            segmented.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contour_image = image_array.copy()

        cv2.drawContours(
            contour_image,
            contours,
            -1,
            (255, 0, 0),
            1
        )

        # =====================================
        # 13. SHAPE ANALYSIS
        # =====================================

        if len(contours) > 0:

            largest_contour = max(
                contours,
                key=cv2.contourArea
            )

            cell_area = cv2.contourArea(
                largest_contour
            )

            cell_perimeter = cv2.arcLength(
                largest_contour,
                True
            )

        else:

            cell_area = 0
            cell_perimeter = 0

        # Circularity
        if cell_perimeter > 0:

            circularity = (
                4 * np.pi * cell_area /
                (cell_perimeter ** 2)
            )

        else:

            circularity = 0

        # =====================================
        # 14. TEXTURE ANALYSIS
        # =====================================

        texture_mean = np.mean(gray)
        texture_std = np.std(gray)

        texture_variance = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        # =====================================
        # 15. MORPHOLOGICAL OPERATIONS
        # =====================================

        kernel = np.ones(
            (3, 3),
            np.uint8
        )

        opening = cv2.morphologyEx(
            segmented,
            cv2.MORPH_OPEN,
            kernel
        )

        closing = cv2.morphologyEx(
            segmented,
            cv2.MORPH_CLOSE,
            kernel
        )

        # =====================================
        # 16. EDGE DETECTION
        # =====================================

        edges = cv2.Canny(
            enhanced,
            50,
            150
        )

        # =====================================
        # 17. FREQUENCY DOMAIN ANALYSIS
        # =====================================

        dft = cv2.dft(
            np.float32(gray),
            flags=cv2.DFT_COMPLEX_OUTPUT
        )

        dft_shift = np.fft.fftshift(
            dft,
            axes=(0, 1)
        )

        magnitude_spectrum = 20 * np.log(
            cv2.magnitude(
                dft_shift[:, :, 0],
                dft_shift[:, :, 1]
            ) + 1
        )

        magnitude_spectrum = cv2.normalize(
            magnitude_spectrum,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        # =====================================
        # 18. LOW-PASS AND HIGH-PASS FILTERING
        # =====================================

        rows, cols = gray.shape

        crow = rows // 2
        ccol = cols // 2

        mask = np.zeros(
            (rows, cols, 2),
            np.uint8
        )

        mask[
            crow-5:crow+5,
            ccol-5:ccol+5
        ] = 1

        # Low-Pass Filtering
        low_pass = dft_shift * mask

        low_pass_image = cv2.idft(
            np.fft.ifftshift(
                low_pass,
                axes=(0, 1)
            )
        )

        low_pass_image = cv2.magnitude(
            low_pass_image[:, :, 0],
            low_pass_image[:, :, 1]
        )

        low_pass_image = cv2.normalize(
            low_pass_image,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        # High-Pass Filtering
        high_pass = dft_shift * (1 - mask)

        high_pass_image = cv2.idft(
            np.fft.ifftshift(
                high_pass,
                axes=(0, 1)
            )
        )

        high_pass_image = cv2.magnitude(
            high_pass_image[:, :, 0],
            high_pass_image[:, :, 1]
        )

        high_pass_image = cv2.normalize(
            high_pass_image,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        # =====================================
        # 19. IMAGE COMPRESSION
        # =====================================

        # Create larger download image
        resized_image = cv2.resize(
            image_array,
            (224, 224),
            interpolation=cv2.INTER_CUBIC
        )

        # JPEG Lossy Compression
        success_jpeg, jpeg_encoded = cv2.imencode(
            ".jpg",
            resized_image,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

        # PNG Lossless Compression
        success_png, png_encoded = cv2.imencode(
            ".png",
            resized_image
        )

        if not success_jpeg or not success_png:
            raise ValueError("Image compression failed.")

        # Calculate file sizes
        jpeg_size = len(jpeg_encoded)
        png_size = len(png_encoded)

        # =====================================
        # 20. GRAYSCALE HISTOGRAM
        # =====================================

        histogram = cv2.calcHist(
            [gray],
            [0],
            None,
            [256],
            [0, 256]
        )

        histogram_df = pd.DataFrame({
            "Pixel Intensity": range(256),
            "Pixel Count": histogram.flatten()
        })

        # =====================================
        # 21. RGB HISTOGRAM
        # =====================================

        red_hist = cv2.calcHist(
            [image_array], [0], None, [256], [0, 256]
        )

        green_hist = cv2.calcHist(
            [image_array], [1], None, [256], [0, 256]
        )

        blue_hist = cv2.calcHist(
            [image_array], [2], None, [256], [0, 256]
        )

        rgb_hist_df = pd.DataFrame({
            "Pixel Intensity": range(256),
            "Red": red_hist.flatten(),
            "Green": green_hist.flatten(),
            "Blue": blue_hist.flatten()
        })

        # =====================================
        # 22. HSV COLOUR SPACE
        # =====================================

        hsv_image = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2HSV
        )

        hsv_display = cv2.cvtColor(
            hsv_image,
            cv2.COLOR_HSV2RGB
        )

        # =====================================
        # 23. DISPLAY IMAGE PROCESSING RESULTS
        # =====================================

        st.divider()

        st.header("🖼️ Image Processing Results")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown("**Original Image**")
            st.image(image_array, width=250)

        with col2:
            st.markdown("**Grayscale Image**")
            st.image(gray, width=250)

        with col3:
            st.markdown("**Enhanced Image**")
            st.image(enhanced, width=250)

        with col4:
            st.markdown("**Segmented Image**")
            st.image(segmented, width=250)

        # =====================================
        # 24. EDGE DETECTION DISPLAY
        # =====================================

        st.markdown("### 🔍 Edge Detection Result")

        edge_col1, edge_col2, edge_col3 = st.columns([1, 2, 1])

        with edge_col2:
            st.image(
                edges,
                caption="Canny Edge Detection",
                width=300
            )

        # =====================================
        # 25. FREQUENCY DOMAIN DISPLAY
        # =====================================

        st.markdown("### 📊 Frequency Domain Analysis")

        freq_col1, freq_col2, freq_col3 = st.columns([1, 2, 1])

        with freq_col2:
            st.image(
                magnitude_spectrum,
                caption="DFT Magnitude Spectrum",
                width=300
            )

        # =====================================
        # 26. FREQUENCY FILTERING DISPLAY
        # =====================================

        st.markdown("### 🎚️ Frequency Filtering")

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            st.image(
                low_pass_image,
                caption="Low-Pass Filter",
                width=300
            )

        with filter_col2:
            st.image(
                high_pass_image,
                caption="High-Pass Filter",
                width=300
            )

        # =====================================
        # 27. IMAGE COMPRESSION DISPLAY
        # =====================================

        st.markdown("### 📦 Image Compression")

        comp_col1, comp_col2 = st.columns(2)

        with comp_col1:
            st.metric(
                "JPEG File Size",
                f"{jpeg_size} bytes"
            )
            st.caption("JPEG uses lossy compression.")

        with comp_col2:
            st.metric(
                "PNG File Size",
                f"{png_size} bytes"
            )
            st.caption("PNG uses lossless compression.")

        # Download compressed images
        st.markdown("#### 📥 Download Compressed Images")

        download_col1, download_col2 = st.columns(2)

        with download_col1:
            st.download_button(
                label="Download JPEG",
                data=jpeg_encoded.tobytes(),
                file_name="compressed_blood_cell.jpg",
                mime="image/jpeg"
            )

        with download_col2:
            st.download_button(
                label="Download PNG",
                data=png_encoded.tobytes(),
                file_name="compressed_blood_cell.png",
                mime="image/png"
            )

        st.caption(
            "Downloaded images are resized to 224 × 224 pixels. "
            "Resizing makes them larger but does not create "
            "additional microscopic detail."
        )

        # =====================================
        # 28. GRAYSCALE HISTOGRAM DISPLAY
        # =====================================

        st.markdown("### 📊 Grayscale Histogram")

        st.line_chart(
            histogram_df,
            x="Pixel Intensity",
            y="Pixel Count",
            height=300
        )

        # =====================================
        # 29. RGB HISTOGRAM DISPLAY
        # =====================================

        st.markdown("### 🌈 RGB Colour Channel Analysis")

        st.line_chart(
            rgb_hist_df,
            x="Pixel Intensity",
            y=["Red", "Green", "Blue"],
            height=300
        )

        # =====================================
        # 30. HSV DISPLAY
        # =====================================

        st.markdown("### 🎨 HSV Colour Space Analysis")

        hsv_col1, hsv_col2, hsv_col3 = st.columns([1, 2, 1])

        with hsv_col2:
            st.image(
                hsv_display,
                caption="HSV Colour Space Representation",
                width=300
            )

        # =====================================
        # 31. MORPHOLOGICAL OPERATIONS DISPLAY
        # =====================================

        st.markdown("### 🧩 Morphological Operations")

        morph_col1, morph_col2 = st.columns(2)

        with morph_col1:
            st.image(
                opening,
                caption="Morphological Opening",
                width=250
            )

        with morph_col2:
            st.image(
                closing,
                caption="Morphological Closing",
                width=250
            )

        # =====================================
        # 32. IMAGE FILTERING DISPLAY
        # =====================================

        st.markdown("### 🖼️ Image Filtering")

        filter1_col1, filter1_col2 = st.columns(2)

        with filter1_col1:
            st.image(
                gaussian_image,
                caption="Gaussian Blur",
                width=250
            )

        with filter1_col2:
            st.image(
                median_image,
                caption="Median Filtering",
                width=250
            )

        # =====================================
        # 33. IMAGE SHARPENING DISPLAY
        # =====================================

        st.markdown("### ✨ Image Sharpening")

        sharp_col1, sharp_col2, sharp_col3 = st.columns([1, 2, 1])

        with sharp_col2:
            st.image(
                sharpened_image,
                caption="Sharpened Blood Cell Image",
                width=300
            )

        # =====================================
        # 34. THRESHOLDING DISPLAY
        # =====================================

        st.markdown("### ⚫ Thresholding Techniques")

        threshold_col1, threshold_col2, threshold_col3 = st.columns(3)

        with threshold_col1:
            st.image(
                binary_image,
                caption="Binary Thresholding",
                width=200
            )

        with threshold_col2:
            st.image(
                inverse_image,
                caption="Inverse Thresholding",
                width=200
            )

        with threshold_col3:
            st.image(
                adaptive_image,
                caption="Adaptive Thresholding",
                width=200
            )

        # =====================================
        # 35. CONTOUR DETECTION DISPLAY
        # =====================================

        st.markdown("### 🔴 Contour Detection")

        contour_col1, contour_col2, contour_col3 = st.columns([1, 2, 1])

        with contour_col2:
            st.image(
                contour_image,
                caption="Detected Blood Cell Contours",
                width=300
            )

        st.metric(
            "Number of Contours Detected",
            len(contours)
        )

        # =====================================
        # 36. SHAPE ANALYSIS DISPLAY
        # =====================================

        st.markdown("### 📐 Shape Analysis")

        shape_col1, shape_col2 = st.columns(2)

        with shape_col1:
            st.metric(
                "Largest Contour Area",
                f"{cell_area:.2f} pixels"
            )

        with shape_col2:
            st.metric(
                "Contour Perimeter",
                f"{cell_perimeter:.2f} pixels"
            )

        st.metric(
            "Cell Circularity",
            f"{circularity:.4f}"
        )

        # =====================================
        # 37. TEXTURE ANALYSIS DISPLAY
        # =====================================

        st.markdown("### 🔬 Texture Analysis")

        texture_col1, texture_col2, texture_col3 = st.columns(3)

        with texture_col1:
            st.metric(
                "Mean Intensity",
                f"{texture_mean:.2f}"
            )

        with texture_col2:
            st.metric(
                "Intensity Standard Deviation",
                f"{texture_std:.2f}"
            )

        with texture_col3:
            st.metric(
                "Laplacian Variance",
                f"{texture_variance:.2f}"
            )

        # =====================================
        # 38. IMAGE INFORMATION
        # =====================================

        st.divider()

        st.header("📊 Image Information")

        c1, c2, c3 = st.columns(3)

        c1.metric("Image Width", "28 px")
        c2.metric("Image Height", "28 px")
        c3.metric("Colour Channels", "3")

        # =====================================
        # 39. FEATURE EXTRACTION
        # =====================================

        st.divider()

        st.header("🔍 Feature Extraction")

        features = extract_features(image_array)

        feature_names = [
            "Red Mean",
            "Green Mean",
            "Blue Mean",
            "Area",
            "Perimeter",
            "Texture Mean",
            "Texture Standard Deviation"
        ]

        feature_values = features.flatten()

        for name, value in zip(
            feature_names,
            feature_values
        ):
            st.write(
                f"**{name}:** {value:.4f}"
            )

        # =====================================
        # 40. CLASSIFICATION
        # =====================================

        st.divider()

        st.header("🤖 Blood Cell Classification")

        if st.button(
            "Predict Blood Cell Type",
            type="primary"
        ):

            prediction = model.predict(features)[0]

            predicted_class = class_names[int(prediction)]

            st.success(
                f"Predicted Blood Cell Type: {predicted_class}"
            )

            # =====================================
            # 41. CLASSIFICATION SCORES
            # =====================================

            st.subheader("📈 Classification Scores")

            probabilities = model.predict_proba(features)[0]

            score_data = pd.DataFrame({
                "Blood Cell Type": class_names,
                "Model Score (%)": probabilities * 100
            })

            st.bar_chart(
                score_data,
                x="Blood Cell Type",
                y="Model Score (%)",
                height=400
            )

            st.subheader("Score Details")

            for name, score in zip(
                class_names,
                probabilities
            ):
                st.write(
                    f"**{name}:** {score * 100:.2f}%"
                )

            st.info(
                "Prediction generated using Random Forest."
            )

            st.caption(
                "These are model scores, not medically "
                "validated probabilities. This project "
                "is for educational purposes only and "
                "not intended for medical diagnosis."
            )

            # =====================================
            # 42. DOWNLOAD PREDICTION REPORT
            # =====================================

            st.subheader("📥 Download Prediction Report")

            report_data = pd.DataFrame({
                "Blood Cell Type": class_names,
                "Model Score (%)": np.round(
                    probabilities * 100,
                    2
                )
            })

            csv_data = report_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Report",
                data=csv_data,
                file_name="blood_cell_prediction_report.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(
            f"Image processing error: {e}"
        )

else:

    st.info(
        "Upload a blood cell image to begin analysis."
    )

# =====================================
# 43. FOOTER
# =====================================

st.divider()

st.markdown(
    "<center>AI-Based Intelligent Image Processing "
    "and Analysis System | BloodMNIST Dataset</center>",
    unsafe_allow_html=True
)
