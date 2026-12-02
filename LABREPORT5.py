
# =========================================================
# WINDOWS FIX
# =========================================================
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# =========================================================
# STEP 1: IMPORT LIBRARIES
# =========================================================
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd
from html import escape

# =========================================================
# STEP 2: PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="VisionAI | Image Classifier",
    page_icon="🔮",
    layout="wide"
)

DEVICE = torch.device("cpu")

# =========================================================
# STEP 3: CUSTOM CSS
# =========================================================
st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F5F5FC;
}

/* Remove default top space */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Main heading */
.hero {
    background: linear-gradient(120deg, #172554, #4338CA, #7C3AED);
    padding: 42px 35px;
    border-radius: 25px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(67,56,202,0.18);
}

.hero h1 {
    color: white !important;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #E0E7FF !important;
    font-size: 17px;
    margin-bottom: 18px;
}

/* Model badges */
.badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    color: white !important;
    padding: 7px 15px;
    border-radius: 30px;
    font-size: 13px;
    font-weight: 600;
    margin: 4px;
}

/* Section headings */
.section-title {
    color: #172554 !important;
    font-size: 21px;
    font-weight: 750;
    margin: 15px 0;
}

/* Cards */
.custom-card {
    background: white;
    padding: 23px;
    border-radius: 20px;
    border: 1px solid #E5E7F3;
    box-shadow: 0 5px 18px rgba(31,41,55,0.05);
    margin-bottom: 18px;
}

/* Upload area */
[data-testid="stFileUploader"] section {
    background: #EEF0FF;
    border: 2px dashed #818CF8;
    border-radius: 18px;
    padding: 15px;
}

[data-testid="stFileUploader"] section * {
    color: #312E81 !important;
}

/* Image */
[data-testid="stImage"] img {
    border-radius: 15px;
}

/* Prediction card */
.result-card {
    background: linear-gradient(135deg, #312E81, #6D28D9);
    padding: 28px;
    border-radius: 20px;
    color: white !important;
    text-align: center;
    margin-bottom: 20px;
}

.result-card * {
    color: white !important;
}

.result-label {
    font-size: 14px;
    opacity: 0.85;
    font-weight: 600;
}

.result-name {
    font-size: 30px;
    font-weight: 800;
    margin: 12px 0;
}

.result-confidence {
    font-size: 23px;
    font-weight: 700;
}

/* Prediction bars */
.prediction-row {
    margin: 17px 0;
}

.prediction-header {
    display: flex;
    justify-content: space-between;
    color: #312E81;
    font-size: 14px;
    font-weight: 650;
    margin-bottom: 7px;
}

.progress-bg {
    height: 12px;
    background: #E9E7F7;
    border-radius: 20px;
    overflow: hidden;
}

.progress-fill {
    height: 12px;
    background: linear-gradient(90deg, #6366F1, #A78BFA);
    border-radius: 20px;
}

/* Info text */
.info-text {
    color: #64748B !important;
    font-size: 13px;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# STEP 4: LOAD PRETRAINED RESNET18
# =========================================================
@st.cache_resource
def load_model():

    weights = models.ResNet18_Weights.DEFAULT

    model = models.resnet18(weights=weights)

    model.to(DEVICE)

    model.eval()

    return model, weights


with st.spinner("Loading AI model..."):
    model, weights = load_model()


# =========================================================
# STEP 5: IMAGE PREPROCESSING
# =========================================================
preprocess = weights.transforms()

class_names = weights.meta["categories"]


# =========================================================
# STEP 6: HEADER
# =========================================================
st.markdown("""
<div class="hero">

    <h1>🔮 VisionAI</h1>

    <p>
        Intelligent Image Recognition System
        <br>
        Upload an image and let Artificial Intelligence
        discover what's inside!
    </p>

    <span class="badge">🧠 ResNet18</span>
    <span class="badge">🔥 PyTorch</span>
    <span class="badge">⚡ 1000 Classes</span>
    <span class="badge">💻 CPU Processing</span>

</div>
""", unsafe_allow_html=True)


# =========================================================
# STEP 7: IMAGE UPLOAD
# =========================================================
st.markdown(
    '<div class="section-title">📤 Upload Your Image</div>',
    unsafe_allow_html=True
)

with st.container():

    uploaded_file = st.file_uploader(
        "Choose an image to analyse",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG and PNG"
    )


# =========================================================
# STEP 8: IMAGE CLASSIFICATION
# =========================================================
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    input_tensor = preprocess(image)

    input_batch = input_tensor.unsqueeze(0).to(DEVICE)

    with st.spinner("🔍 AI is analysing your image..."):

        with torch.no_grad():

            outputs = model(input_batch)

            probabilities = F.softmax(outputs[0], dim=0)

            top5_prob, top5_idx = torch.topk(
                probabilities, 5
            )

    # Create results dataframe
    df = pd.DataFrame({

        "Class": [
            class_names[i]
            for i in top5_idx.tolist()
        ],

        "Probability": top5_prob.tolist()

    })

    best = df.iloc[0]

    # =====================================================
    # STEP 9: TWO-COLUMN DASHBOARD
    # =====================================================
    left, right = st.columns([1, 1.15], gap="large")

    # -----------------------------------------------------
    # LEFT: IMAGE PREVIEW
    # -----------------------------------------------------
    with left:

        st.markdown(
            '<div class="section-title">🖼️ Image Preview</div>',
            unsafe_allow_html=True
        )

        with st.container():

            st.image(
                image,
                caption="Uploaded Image",
                width="stretch"
            )

            st.markdown(
                f"""
                <p class="info-text">
                    📁 File: {escape(uploaded_file.name)}
                </p>
                <p class="info-text">
                    📐 Image size: {image.width} × {image.height}
                </p>
                """,
                unsafe_allow_html=True
            )

    # -----------------------------------------------------
    # RIGHT: PREDICTION RESULT
    # -----------------------------------------------------
    with right:

        st.markdown(
            '<div class="section-title">🎯 AI Prediction Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-card">

                <div class="result-label">
                    🏆 MOST LIKELY PREDICTION
                </div>

                <div class="result-name">
                    {escape(best['Class'])}
                </div>

                <div class="result-confidence">
                    {best['Probability']:.2%}
                </div>

                <div class="result-label">
                    Prediction Confidence
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

        # Top 5 predictions
        st.markdown(
            '<div class="section-title">📊 Top 5 Predictions</div>',
            unsafe_allow_html=True
        )

        medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]

        for medal, row in zip(
            medals, df.itertuples(index=False)
        ):

            pct = row.Probability * 100

            st.markdown(
                f"""
                <div class="prediction-row">

                    <div class="prediction-header">

                        <span>
                            {medal} {escape(row.Class)}
                        </span>

                        <span>
                            {pct:.2f}%
                        </span>

                    </div>

                    <div class="progress-bg">

                        <div class="progress-fill"
                             style="width:{pct:.2f}%">
                        </div>

                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


    # =====================================================
    # STEP 10: PROBABILITY CHART
    # =====================================================
    st.markdown("---")

    st.markdown(
        '<div class="section-title">📈 Prediction Analysis</div>',
        unsafe_allow_html=True
    )

    chart_col, table_col = st.columns(
        [1.2, 0.8],
        gap="large"
    )

    with chart_col:

        st.markdown(
            '<div class="custom-card">',
            unsafe_allow_html=True
        )

        st.markdown("**Probability Distribution**")

        chart_data = df.set_index("Class")["Probability"]

        st.bar_chart(
            chart_data,
            color="#6366F1"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    with table_col:

        st.markdown(
            '<div class="custom-card">',
            unsafe_allow_html=True
        )

        st.markdown("**Detailed Results**")

        display_df = df.copy()

        display_df["Probability"] = (
            display_df["Probability"].map(
                lambda x: f"{x:.2%}"
            )
        )

        st.dataframe(
            display_df,
            hide_index=True,
            width="stretch"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


# =========================================================
# STEP 11: EMPTY STATE
# =========================================================
else:

    st.markdown("""
    <div class="custom-card"
         style="text-align:center; padding:50px 20px;">

        <div style="font-size:55px;">📸</div>

        <h2 style="color:#312E81;">
            Ready to Recognise?
        </h2>

        <p style="color:#64748B;">
            Upload an image above to start your
            AI-powered image classification.
        </p>

        <p style="color:#818CF8; font-size:13px;">
            Supports JPG and PNG formats
        </p>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# STEP 12: FOOTER
# =========================================================
st.markdown("""
<div class="footer">

    <p>
        🔮 VisionAI | Powered by ResNet18 & PyTorch
    </p>

    <p>
        Artificial Intelligence Image Classification System
    </p>

</div>
""", unsafe_allow_html=True)
