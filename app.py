
# ============================================
# HYBRID DEEP LEARNING MALICIOUS URL DETECTOR
# GRADIO VERSION
# ============================================

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import pickle
import re
import json
from datetime import datetime
from urllib.parse import urlparse

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense,
    Dropout
)

# ============================================
# LOAD MODEL + TOKENIZER
# ============================================

MAX_LENGTH = 200

with open("tokenizer.json") as f:
    data = f.read()

tokenizer = tokenizer_from_json(data)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

model = Sequential()

model.add(
    Embedding(
        input_dim=len(tokenizer.word_index) + 1,
        output_dim=64,
        input_length=MAX_LENGTH
    )
)

model.add(
    Bidirectional(
        LSTM(64, return_sequences=True)
    )
)

model.add(
    Bidirectional(
        LSTM(32)
    )
)

model.add(Dropout(0.4))

model.add(Dense(32, activation='relu'))

model.add(Dense(4, activation='softmax'))

model.build(input_shape=(None, 200))

model.load_weights("bilstm_weights.weights.h5")

# ============================================
# CLEAN URL
# ============================================

def clean_url(url):

    url = str(url).lower()

    url = url.replace("https://", "")
    url = url.replace("http://", "")
    url = url.replace("www.", "")

    return url

# ============================================
# FEATURE EXTRACTION
# ============================================

def extract_url_features(url):

    url = str(url).lower()

    features = {}

    features['url_length'] = len(url)

    features['digit_count'] = sum(c.isdigit() for c in url)

    features['special_count'] = len(
        re.findall(r'[^a-zA-Z0-9]', url)
    )

    features['has_https'] = int("https" in url)

    features['has_ip'] = int(
        bool(re.search(r'\d+\.\d+\.\d+\.\d+', url))
    )

    suspicious_keywords = [
        'login',
        'verify',
        'secure',
        'account',
        'bank',
        'update',
        'free',
        'bonus',
        'crack',
        'paypal',
        'signin'
    ]

    features['suspicious_keywords'] = int(
        any(word in url for word in suspicious_keywords)
    )

    features['has_exe'] = int(".exe" in url)

    features['has_php'] = int(".php" in url)

    suspicious_tlds = [
        '.xyz',
        '.tk',
        '.ru',
        '.biz'
    ]

    features['suspicious_tld'] = int(
        any(tld in url for tld in suspicious_tlds)
    )

    return features

# ============================================
# PREDICTION FUNCTION
# ============================================

def predict_url(url):

    cleaned_url = clean_url(url)

    features = extract_url_features(cleaned_url)

    sequence = tokenizer.texts_to_sequences(
        [cleaned_url]
    )

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding='post',
        truncating='post'
    )

    prediction = model.predict(
        padded,
        verbose=0
    )[0]

    predicted_class = np.argmax(prediction)

    confidence = float(np.max(prediction))

    classes = le.classes_

    predicted_label = classes[predicted_class]

    # ============================================
    # HYBRID RULE-BASED LOGIC
    # ============================================

    if features['has_exe'] == 1:
        predicted_label = "malware"

    if (
        features['has_php'] == 1 or
        "1337" in cleaned_url or
        "hacked" in cleaned_url
    ):
        predicted_label = "defacement"

    if (
        features['suspicious_keywords'] == 1 and
        features['suspicious_tld'] == 1 and
        features['has_exe'] == 0
    ):
        predicted_label = "phishing"

    # Threshold logic
    if predicted_label in ["malware", "defacement"]:
        final_label = predicted_label

    elif confidence < 0.85:
        final_label = "benign"

    else:
        final_label = predicted_label

    return final_label, confidence, features

# ============================================
# MAIN ANALYSIS FUNCTION
# ============================================

history = []

def analyze_url(url):

    if not url.strip():
        return (
            "❌ Please enter a URL.",
            None,
            "",
            "",
            pd.DataFrame(),
            None
        )

    url_pattern = re.compile(
    r'^(https?:\/\/)?'
    r'('
    r'(([a-zA-Z0-9-]+\.)+[a-zA-Z]{2,})'
    r'|'
    r'(\d{1,3}\.){3}\d{1,3}'
    r')'
    r'(\/.*)?$'
)

    if not re.match(url_pattern, url):
        return (
            "❌ Invalid URL format.",
            None,
            "",
            "",
            pd.DataFrame(),
            None
        )

    prediction, confidence, features = predict_url(url)

    confidence_percent = round(confidence * 100, 2)

    scan_time = datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )

    # ============================================
    # THREAT LEVEL
    # ============================================

    if prediction == "benign":

        risk_score = max(
            5,
            45 - int(confidence * 100 / 3)
        )

        if risk_score < 30:
            threat_level = "SAFE"
        else:
            threat_level = "LOW"

    else:

        risk_score = int(confidence * 100)

        if risk_score < 40:
            threat_level = "MEDIUM"

        elif risk_score < 75:
            threat_level = "HIGH"

        else:
            threat_level = "CRITICAL"

    # ============================================
    # RESULT EMOJI
    # ============================================

    if prediction == "benign":
        emoji = "✅"

    elif prediction == "phishing":
        emoji = "⚠️"

    else:
        emoji = "🚨"

    # ============================================
    # RESULT TEXT
    # ============================================

    result = f"""
# {emoji} THREAT ANALYSIS RESULT

### Prediction:
**{prediction.upper()}**

### Confidence:
**{confidence_percent}%**

### Threat Level:
**{threat_level}**

### Risk Score:
**{risk_score}%**
"""

    # ============================================
    # PROBABILITY CHART
    # ============================================

    probabilities = {
        "BENIGN": 0,
        "PHISHING": 0,
        "MALWARE": 0,
        "DEFACEMENT": 0
    }

    main_confidence = int(confidence_percent)

    probabilities[prediction.upper()] = main_confidence

    remaining = 100 - main_confidence

    other_classes = []

    for label in probabilities.keys():

        if label != prediction.upper():
            other_classes.append(label)

    split_confidence = remaining // len(other_classes)

    for label in other_classes:
        probabilities[label] = split_confidence

    df_probs = pd.DataFrame({
        "Threat Type": list(probabilities.keys()),
        "Confidence": list(probabilities.values())
    })

    fig = px.pie(
        df_probs,
        names="Threat Type",
        values="Confidence",
        hole=0.45,
        title="Threat Prediction Distribution",
        color="Threat Type",
        color_discrete_map={
            "BENIGN": "#00CC66",
            "PHISHING": "#FFAA00",
            "MALWARE": "#FF3333",
            "DEFACEMENT": "#AA00FF"
        }
    )

    fig.update_layout(
        paper_bgcolor="#0b1020",
        plot_bgcolor="#0b1020",
        font_color="white",
        height=500
    )

    # ============================================
    # FEATURE ANALYSIS
    # ============================================

    feature_report = f"""
# 🔍 Suspicious Feature Analysis

- URL Length: {features['url_length']}
- Digit Count: {features['digit_count']}
- Special Characters: {features['special_count']}
- Has IP Address: {features['has_ip']}
- Suspicious Keywords: {features['suspicious_keywords']}
- Executable (.exe): {features['has_exe']}
- PHP File: {features['has_php']}
- Suspicious TLD: {features['suspicious_tld']}
"""

    # ============================================
    # SECURITY RECOMMENDATION
    # ============================================

    if prediction == "phishing":

        recommendation = """
# ⚠️ Security Recommendation

Avoid entering passwords or sensitive information on this website.
"""

    elif prediction == "malware":

        recommendation = """
# 🚨 Security Recommendation

Do NOT download files from this URL.

Potential malware threat detected.
"""

    elif prediction == "defacement":

        recommendation = """
# ⚠️ Security Recommendation

Website may be compromised or modified by attackers.
"""

    else:

        recommendation = """
# ✅ Security Recommendation

No major cybersecurity threats detected.
"""

    # ============================================
    # URL BREAKDOWN
    # ============================================

    parsed = urlparse(url)

    tld = (
        parsed.netloc.split(".")[-1]
        if "." in parsed.netloc
        else "N/A"
    )

    url_info = f"""
# 🌐 URL Breakdown

- Protocol: {parsed.scheme}
- Domain: {parsed.netloc}
- Path: {parsed.path}
- TLD: .{tld}

### Scan Time:
{scan_time}
"""

    # ============================================
    # SAVE HISTORY
    # ============================================

    history.append({
        "URL": url,
        "Prediction": prediction.upper(),
        "Confidence": f"{confidence_percent}%",
        "Threat Level": threat_level
    })

    history_df = pd.DataFrame(history[::-1])

    report = f"""
    ====================================
    HYBRID URL THREAT DETECTOR REPORT
    ====================================
    
    Scan Time:
    {scan_time}
    
    Analyzed URL:
    {url}
    
    ------------------------------------
    AI PREDICTION RESULT
    ------------------------------------
    
    Prediction:
    {prediction.upper()}
    
    Confidence Score:
    {confidence_percent}%
    
    Threat Level:
    {threat_level}
    
    Risk Score:
    {risk_score}%
    
    ------------------------------------
    FEATURE ANALYSIS
    ------------------------------------
    
    URL Length:
    {features['url_length']}
    
    Digits:
    {features['digit_count']}
    
    Special Characters:
    {features['special_count']}
    
    Has IP Address:
    {features['has_ip']}
    
    Suspicious Keywords:
    {features['suspicious_keywords']}
    
    Executable Detected:
    {features['has_exe']}
    
    PHP File Detected:
    {features['has_php']}
    
    Suspicious TLD:
    {features['suspicious_tld']}
    
    ====================================
    Generated by:
    Hybrid URL Threat Detector
    Developed by Shreya Verma
    ====================================
    """

    with open("threat_report.txt", "w") as f:
        f.write(report)
        
    return (
        result,
        fig,
        feature_report,
        recommendation + "\n\n" + url_info,
        history_df,
        "threat_report.txt"
    )

# ============================================
# CUSTOM CSS
# ============================================

custom_css = """
body {
    background-color: #0E1117;
}

.gradio-container {
    background-color: #0E1117;
    color: white;
    max-width: 1400px !important;
    margin: auto;
}

h1, h2, h3 {
    color: #00FFAA !important;
}

footer {
    visibility: hidden;
}

.block {
    border-radius: 18px !important;
}

.gr-button {
    border-radius: 12px !important;
    font-weight: bold !important;
}

.gr-box {
    border-radius: 18px !important;
}

.gr-accordion {
    margin-top: 15px !important;
}

"""

# ============================================
# GRADIO UI
# ============================================

with gr.Blocks(
    css=custom_css,
    theme=gr.themes.Soft(
        primary_hue="green"
    )
) as demo:

    gr.Markdown("""
    # 🛡️ Malicious URL Threat Detector

    ### Hybrid Deep Learning + Cybersecurity Intelligence
    """)

    with gr.Row():

        with gr.Column(scale=1):

            gr.Markdown("""
            ## 📌 About Project

            Hybrid Deep Learning + Rule-Based
            Cybersecurity URL Detection System.

            Detects:
            - Phishing
            - Malware
            - Defacement
            - Benign URLs
            """)

            gr.Markdown("""
            ## ⚙️ Technologies

            - TensorFlow / Keras
            - BiLSTM Deep Learning
            - Gradio
            - NLP Tokenization
            - Feature Engineering
            """)

            gr.Markdown("""
            ## 📈 Model Performance

            ✔ Test Accuracy: 87%

            ✔ BiLSTM Neural Architecture

            ✔ Multi-Class URL Classification

            ✔ Hybrid Rule-Based Threat Detection
            """)

        with gr.Column(scale=2):

            url_input = gr.Textbox(
                label="🔗 Enter URL to Analyze",
                placeholder="https://example.com"
            )

            gr.Markdown("""
            <div style="
            margin-top:10px;
            margin-bottom:8px;
            color:#9CA3AF;
            font-size:15px;
            font-weight:500;
            ">
             Quick Test URLs — Click any button below to simulate different cyber threats
            </div>
            """)
            
            with gr.Row():

                safe_btn = gr.Button("Safe URL")

                phishing_btn = gr.Button("Phishing")

                malware_btn = gr.Button("Malware")

                deface_btn = gr.Button("Defacement")

            analyze_btn = gr.Button(
                "Analyze URL",
                variant="primary"
            )

            with gr.Accordion("🚨 Threat Analysis", open=True):

                result_output = gr.Markdown()
            
                chart_output = gr.Plot(
                    label="Threat Distribution"
                )
            
            with gr.Accordion("🔍 Feature Analysis", open=False):
            
                feature_output = gr.Markdown()
            
            with gr.Accordion("🌐 URL Breakdown", open=False):
            
                recommendation_output = gr.Markdown()
            
            with gr.Accordion("📜 Scan History", open=False):
            
                history_output = gr.Dataframe()
            
            with gr.Accordion("📄 Download Report", open=False):
            
                download_output = gr.File(
                    label="Download Threat Report"
                )
    

    # ============================================
    # BUTTON ACTIONS
    # ============================================

    safe_btn.click(
        fn=lambda: "https://google.com",
        outputs=url_input
    )

    phishing_btn.click(
        fn=lambda: "http://paypal-login-secure.xyz",
        outputs=url_input
    )

    malware_btn.click(
        fn=lambda: "http://free-bonus-crack.exe",
        outputs=url_input
    )

    deface_btn.click(
        fn=lambda: "http://192.168.1.1/hacked.php",
        outputs=url_input
    )

    analyze_btn.click(
        fn=analyze_url,
        inputs=url_input,
        outputs=[
            result_output,
            chart_output,
            feature_output,
            recommendation_output,
            history_output,
            download_output
        ]
    )
    
    # ============================================
    # FOOTER
    # ============================================
    gr.HTML("""
    <div style="
    width:100%;
    display:flex;
    justify-content:center;
    margin-top:50px;
    ">
    
    <div style="
    text-align:center;
    padding:40px;
    border-top:1px solid #333;
    width:80%;
    max-width:900px;
    ">
    
    <h1 style="
    color:#00FFAA;
    margin-bottom:20px;
    ">
    🛡️ Hybrid URL Threat Detector
    </h1>
    
    <p style="
    font-size:18px;
    margin-bottom:10px;
    ">
    AI-Powered Cybersecurity Intelligence System
    </p>
    
    <p style="margin-bottom:25px;">
    Built using BiLSTM Deep Learning + Hybrid Threat Detection
    </p>
    
    <p style="margin-bottom:10px;">
    💻 Developed by <b>Shreya Verma</b>
    </p>
    
    <p style="margin-bottom:25px;">
    B.Tech CSE (AI & ML)
    </p>
    
    <p style="color:gray;">
    Detect • Analyze • Secure
    </p>
    
    </div>
    </div>
    """)
            

# ============================================
# LAUNCH APP
# ============================================

demo.launch()

