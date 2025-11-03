# app.py
"""
Flask app: upload PDF lab report -> extract HGB, Glucose, BP -> rule-based + ML prediction -> show result
Run after creating model: python train_model.py
Then: python app.py
"""

import os
import re
from flask import Flask, render_template, request, send_file, redirect, url_for
import joblib
import numpy as np
import fitz   # PyMuPDF

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "health_model.pkl")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------------------------------------------------------------
# ✅ Load model bundle safely (handles dict or plain model)
# -------------------------------------------------------------

import time
pipeline = None
scaler = None
label_encoder = None
feature_order = ["HGB", "Glucose", "Blood_Pressure"]

if os.path.exists(MODEL_PATH):
    for attempt in range(3):
        try:
            model_bundle = joblib.load(MODEL_PATH)
            if isinstance(model_bundle, dict):
                pipeline = model_bundle.get("pipeline")
                scaler = model_bundle.get("scaler")
                feature_order = model_bundle.get("feature_order", feature_order)
            else:
                pipeline = model_bundle

            print("✅ Model bundle loaded successfully.")
            break
        except Exception as e:
            print(f"❌ Error loading model bundle (attempt {attempt+1}):", e)
            time.sleep(1)
    else:
        print("🚫 Failed to load model after multiple attempts.")
else:
    print("⚠️ Model file not found. Please run train_model.py first.")



# ------------------------------
# Rule-based analyzer
# ------------------------------
def analyze_health(user_input):
    explanation = []
    hgb = user_input.get("HGB")
    glucose = user_input.get("Glucose")
    bp = user_input.get("Blood_Pressure")

    if hgb is not None:
        if hgb < 12:
            explanation.append("Low Hemoglobin (HGB) suggests possible anemia.")
        elif hgb > 17:
            explanation.append("High HGB may indicate dehydration or polycythemia.")

    if glucose is not None:
        if glucose > 140:
            explanation.append("High Glucose level indicates diabetes risk.")
        elif glucose < 70:
            explanation.append("Low Glucose level may cause dizziness or hypoglycemia.")

    if bp is not None:
        if bp < 90:
            explanation.append("Low Blood Pressure may cause weakness or fainting.")
        elif bp > 140:
            explanation.append("High Blood Pressure increases cardiac risk.")

    # Simple rule decision precedence: diabetes > cardio > anemia > normal
    disease = "Normal"
    if glucose and glucose > 140:
        disease = "Diabetes"
    elif bp and bp > 140:
        disease = "Cardio"
    elif hgb and hgb < 12:
        disease = "Anemia"

    return disease, " ".join(explanation) if explanation else "All readings appear normal."

# ------------------------------
# PDF extraction helper
# ------------------------------
def extract_values_from_pdf(pdf_path):
    text = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text("text") + "\n"
    except Exception as e:
        raise ValueError(f"Failed to read PDF: {e}")

    # Normalize text for easier matching
    norm = text.replace("\xa0", " ").replace("\t", " ").lower()

    # Patterns (these will match typical lab report formats; may need tweak for your PDFs)
    def find_first_number_after(keyword_patterns):
        for pat in keyword_patterns:
            # patterns like 'hgb: 13.2' or 'hgb 13.2' or 'hemoglobin 13.2 g/dl'
            match = re.search(pat + r'[:\s]*([0-9]+(?:\.[0-9]+)?)', norm, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except:
                    continue
        return None

    hgb = find_first_number_after([r"hgb", r"hemoglobin"])
    glucose = find_first_number_after([r"glucose", r"blood sugar", r"serum glucose"])
    # BP: sometimes "120/80" or "BP: 120/80". We'll take systolic (before '/')
    bp_match = re.search(r"(bp|blood pressure)[:\s]*([0-9]{2,3})(?:[/\s]([0-9]{2,3}))?", norm, re.IGNORECASE)
    bp = None
    if bp_match:
        try:
            bp = float(bp_match.group(2))
        except:
            bp = None

    # If any are None, try looser numeric scanning near keywords
    if hgb is None:
        hgb = find_first_number_after([r"hemoglobin", r"hgb"])
    if glucose is None:
        glucose = find_first_number_after([r"glucose", r"blood sugar"])
    if bp is None:
        # search for pattern like '120/80'
        m2 = re.search(r'([0-9]{2,3})\/([0-9]{2,3})', norm)
        if m2:
            bp = float(m2.group(1))

    return {"HGB": hgb, "Glucose": glucose, "Blood_Pressure": bp, "raw_text_sample": norm[:500]}

# ------------------------------
# Routes
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Accept file upload named "pdf_file"
    uploaded = request.files.get("pdf_file")
    if uploaded is None:
        return render_template("result.html", condition="Error", explanation="No file uploaded.", symptoms="N/A", age="N/A")

    filename = uploaded.filename
    if filename == "":
        return render_template("result.html", condition="Error", explanation="Empty filename.", symptoms="N/A", age="N/A")

    # Save file safely
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    uploaded.save(save_path)

    try:
        extracted = extract_values_from_pdf(save_path)
    except Exception as e:
        return render_template("result.html", condition="Error", explanation=f"PDF processing failed: {e}", symptoms="N/A", age="N/A")

    # debug: show raw sample if nothing found
    if not any([extracted.get("HGB"), extracted.get("Glucose"), extracted.get("Blood_Pressure")]):
        # optionally show a short snippet of the extracted text to help debugging
        snippet = extracted.get("raw_text_sample", "")
        return render_template("result.html",
                               condition="Error",
                               explanation="Could not extract HGB/Glucose/BP from PDF. See sample text below:",
                               symptoms=snippet,
                               age="N/A")

    # Rule-based
    rule_disease, explanation = analyze_health(extracted)

    # ML-based prediction
    ml_label = None
    if pipeline is not None:
        # Ensure feature order
        feature_values = [extracted.get(k) or 0.0 for k in feature_order]
        X = np.array([feature_values])
        try:
            pred_num = pipeline.predict(X)[0]
            if label_encoder is not None:
                ml_label = label_encoder.inverse_transform([pred_num])[0]
            else:
                ml_label = str(pred_num)
        except Exception as e:
            ml_label = f"ML error: {e}"
    else:
        ml_label = "Model not available"

    # final: combine (rule takes precedence)
    final = rule_disease if rule_disease != "Normal" else ml_label

    # Build symptoms string
    symptoms_str = f"HGB: {extracted.get('HGB')}, Glucose: {extracted.get('Glucose')}, BP: {extracted.get('Blood_Pressure')}"

    return render_template("result.html",
                           condition=final,
                           explanation=explanation,
                           symptoms=symptoms_str,
                           age="Detected from report")

# route to download sample uploaded file (optional)
@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    path = os.path.join(UPLOAD_FOLDER, filename)
    if os.path.exists(path):
        return send_file(path)
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False, port=5000)











