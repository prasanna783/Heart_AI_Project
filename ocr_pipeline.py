import cv2
import easyocr
import argparse
import numpy as np
import joblib
import os
import re
import torch

# ---------------------------------------------------------
# MODEL PATHS (FIXED)
# ---------------------------------------------------------
SVM_MODEL_PATH = os.path.join("Models", "svm_model.pkl")
SCALER_PATH = os.path.join("Models", "scaler.pkl")
RF_MODEL_PATH = os.path.join("Models", "heart_disease_model.pkl")

# DEBUG – CONFIRM EXACT PATHS PYTHON IS USING
print("\n🔍 Checking model file locations...")
print("SVM Model:", os.path.abspath(SVM_MODEL_PATH))
print("Scaler:", os.path.abspath(SCALER_PATH))
print("Random Forest Model:", os.path.abspath(RF_MODEL_PATH))

# ---------------------------------------------------------
# LOAD MODELS SAFELY
# ---------------------------------------------------------
def safe_load_model(path):
    if not os.path.exists(path):
        print(f"[ERROR] Model not found at: {path}")
        return None
    return joblib.load(path)

svm_model = safe_load_model(SVM_MODEL_PATH)
scaler = safe_load_model(SCALER_PATH)
rf_model = safe_load_model(RF_MODEL_PATH)

# Abort if any model is missing
if svm_model is None or scaler is None or rf_model is None:
    print("\n❌ Pipeline stopped because a required model is missing.\n")
    exit()

# ---------------------------------------------------------
# FEATURE EXTRACTION FROM OCR TEXT
# ---------------------------------------------------------
def extract_features(text):

    patterns = {
        "age": r"Age[:\s]*([0-9]+)",
        "sex": r"Sex[:\s]*(Male|Female|0|1)",
        "cp": r"Chest Pain Type.*?([0-9]+)",
        "trestbps": r"Blood Pressure.*?([0-9]+)",
        "chol": r"Cholesterol.*?([0-9]+)",
        "fbs": r"Fasting Blood Sugar.*?([01])",
        "restecg": r"Resting ECG.*?([0-9]+)",
        "thalach": r"Maximum Heart Rate.*?([0-9]+)",
        "exang": r"Exercise Induced Angina.*?([01])",
        "oldpeak": r"ST Depression.*?([0-9.]+)",
        "slope": r"Slope.*?([0-9])",
        "ca": r"Number of Major Vessels.*?([0-9])",
        "thal": r"Thalassemia.*?([0-9])",
    }

    features = []

    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            value = match.group(1)

            # Convert Male/Female to numbers
            if key == "sex":
                if value.lower() == "male":
                    value = 1
                elif value.lower() == "female":
                    value = 0
            features.append(float(value))
        else:
            features.append(0.0)

    return features


# ---------------------------------------------------------
# OCR + ML PIPELINE
# ---------------------------------------------------------
def run_pipeline(image_path):

    print("\n🚀 Starting OCR + Prediction Pipeline...\n")

    # OCR
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    result = reader.readtext(image_path, detail=0)

    extracted_text = " ".join(result)
    print("📝 OCR Extracted Text:")
    print(extracted_text)

    # Extract structured features
    features = extract_features(extracted_text)
    print("\n📊 Extracted Features:", features)

    # Scale
    features_scaled = scaler.transform([features])

    # Predictions
    svm_pred = svm_model.predict(features_scaled)[0]
    rf_pred = rf_model.predict(features_scaled)[0]

    print("\n---------------------------------------")
    print("🔮 SVM Prediction →", svm_pred)
    print("🔮 Random Forest Prediction →", rf_pred)
    print("---------------------------------------")

    if svm_pred == 1 or rf_pred == 1:
        print("\n❤️❗ Final Result: HEART DISEASE DETECTED")
    else:
        print("\n💚✔ Final Result: NO HEART DISEASE")

    print("\n✅ Pipeline Completed Successfully.\n")

# ---------------------------------------------------------
# COMMAND LINE ENTRY
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR + Heart Disease Prediction")
    parser.add_argument("--image", required=True, help="Path to input image")

    args = parser.parse_args()
    run_pipeline(args.image)
