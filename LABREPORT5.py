
# =========================================================
# VISIONAI - INTELLIGENT IMAGE CLASSIFICATION SYSTEM
# ResNet18 + PyTorch + Streamlit
# =========================================================

# ---------------------------------------------------------
# STEP 0: WINDOWS FIX
# ---------------------------------------------------------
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
    layout="wide",
    initial_sidebar_state="collapsed"
)

DEVICE = torch.device("cpu")


# =========================================================
# STEP 3: CUSTOM CSS STYLING
# =========================================================
st.markdown("""
<style>

/* =====================================================
   MAIN PAGE - BLACK DEFAULT TEXT
   ===================================================== */

.stApp {
    background: #F5F5FC;
    color: #111827 !important;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Force normal Streamlit text to black */
.stApp p,
.stApp label,
.stApp small,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] strong,
.stApp [data-testid="stMarkdownContainer"] span,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: #111827 !important;
}

/* =====================================================
   HEADER
   ===================================================== */

.hero {
    background: linear-gradient(
        120deg,
        #172554,
        #4338CA,
        #7C3AED
    );

    padding: 40px 25px;
    border-radius: 24px;
    text-align: center;
    margin-bottom: 30px;

    box-shadow: 0 10px 30px rgba(67,56,202,0.18);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 43px;
    font-weight: 800;
    margin: 0 0 10px 0;
}

.hero p {
    color: #E0E7FF !important;
    font-size: 16px;
    line-height: 1.7;
}

.badge {
    display: inline-block;

    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);

    color: #FFFFFF !important;

    padding: 8px 16px;
    border-radius: 30px;

    font-size: 13px;
    font-weight: 600;

    margin: 4px;
}

/* =====================================================
   SECTION HEADINGS
   ===================================================== */

.section-title {
    color: #312E81 !important;
    font-size: 21px;
    font-weight: 750;
    margin: 18px 0 14px 0;
}

/* =====================================================
   IMAGE UPLOAD AREA
   ===================================================== */

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    padding: 15px;

    border: 2px dashed #818CF8;
    border-radius: 17px;
}

[data-testid="stFileUploader"] section {
    background: #EEF0FF !important;
    border: none;
    border-radius: 12px;
}

/* Upload labels and instructions */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label p,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section div {
    color: #111827 !important;
}

/* Upload button */
[data-testid="stFileUploader"] button {
    color: #FFFFFF !important;
    background: #312E81 !important;
    border: none;
}

/* Uploaded file name */
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] {
    color: #111827 !important;
}

/* =====================================================
   IMAGE PREVIEW
   ===================================================== */

[data-testid="stImage"] img {
    border-radius: 18px;
    border: 1px solid #E5E7F3;
}

/* =====================================================
   MAIN PREDICTION CARD
   ===================================================== */

.result-card {
    background: linear-gradient(
        135deg,
        #312E81,
        #6D28D9
    );

    padding: 30px 20px;
    border-radius: 20px;

    text-align: center;

    box-shadow: 0 8px 22px rgba(109,40,217,0.18);

    margin-bottom: 22px;
}

.result-card,
.result-card * {
    color: #FFFFFF !important;
}

.result-label {
    color: #DDD6FE !important;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-name {
    color: #FFFFFF !important;
    font-size: 30px;
    font-weight: 800;
    margin: 15px 0;
    overflow-wrap: anywhere;
}

.result-confidence {
    color: #FFFFFF !important;
    font-size: 35px;
    font-weight: 800;
    margin-bottom: 5px;
}

/* =====================================================
   TOP 5 PREDICTION BARS
   ===================================================== */

.prediction-row {
    background: #FFFFFF;

    padding: 16px;

    border: 1px solid #E5E7F3;
    border-radius: 14px;

    margin-bottom: 13px;
}

.prediction-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;

    color: #312E81 !important;

    font-size: 14px;
    font-weight: 700;

    margin-bottom: 10px;
}

.prediction-name {
    color: #312E81 !important;
    overflow-wrap: anywhere;
}

.prediction-percentage {
    color: #312E81 !important;
    white-space: nowrap;
}

.progress-bg {
    height: 11px;
    background: #E9E7F7;
    border-radius: 20px;
    overflow: hidden;
}

.progress-fill {
    height: 100%;

    background: linear-gradient(
        90deg,
        #6366F1,
        #A78BFA
    );

    border-radius: 20px;
}

/* =====================================================
   INFORMATION CARD
   ===================================================== */

.info-card {
    background: #FFFFFF;

    padding: 17px;

    border-radius: 15px;
    border: 1px solid #E5E7F3;

    margin-top: 12px;
}

.info-text {
    color: #475569 !important;
    font-size: 13px;
    margin: 5px 0;
}

/* =====================================================
   CHART SECTION
   ===================================================== */

.chart-card {
    background: #FFFFFF;

    border: 1px solid #E5E7F3;
    border-radius: 18px;

    padding: 20px;
}

/* Chart headings */
[data-testid="stMarkdownContainer"] strong {
    color: #111827 !important;
}

/* Chart axis labels and numbers */
[data-testid="stVegaLiteChart"] svg text,
[data-testid="stVegaLiteChart"] text {
    fill: #111827 !important;
    color: #111827 !important;
}

/* Chart background */
[data-testid="stVegaLiteChart"] {
    background: #FFFFFF !important;
}

/* =====================================================
   DATAFRAME / TABLE
   ===================================================== */

[data-testid="stDataFrame"] {
    border: 1px solid #E5E7F3;
    border-radius: 12px;
    overflow: hidden;
}

/* =====================================================
   EMPTY STATE
   ===================================================== */

.empty-card {
    background: #FFFFFF;

    border: 1px solid #E5E7F3;
    border-radius: 22px;

    padding: 45px 20px;

    text-align: center;
    margin-top: 20px;
}

.empty-icon {
    font-size: 55px;
}

.empty-title {
    color: #312E81 !important;
    font-size: 24px;
    font-weight: 800;
}

.empty-description {
    color: #475569 !important;
    font-size: 15px;
}

/* =====================================================
   FOOTER
   ===================================================== */

.footer {
    text-align: center;

    color: #64748B !important;

    font-size: 13px;
    padding: 30px 0 10px 0;

    border-top: 1px solid #E5E7F3;
    margin-top: 35px;
}

.footer p {
    color: #64748B !important;
}

/* =====================================================
   STREAMLIT BUTTONS AND INPUTS
   ===================================================== */

.stButton button {
    color: #FFFFFF !important;
    background: #4338CA !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# STEP 4: LOAD PRETRAINED RESNET18 MODEL
# =========================================================
@st.cache_resource
def load_model():

    weights = models.ResNet18_Weights.DEFAULT

    model = models.resnet18(weights=weights)

    model.to(DEVICE)

    model.eval()

    return model, weights


with st.spinner("🔄 Loading VisionAI model..."):

    model, weights = load_model()


# =========================================================
# STEP 5: IMAGE PREPROCESSING
# =========================================================
preprocess = weights.transforms()

class_names = weights.meta["categories"]


# =========================================================
# STEP 6: VISIONAI HEADER
# =========================================================
st.html("""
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
""")


# =========================================================
# STEP 7: IMAGE UPLOAD
# =========================================================
st.html("""
<div class="section-title">
    📤 Upload Your Image
</div>
""")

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

    # Image preprocessing
    input_tensor = preprocess(image)

    input_batch = input_tensor.unsqueeze(0).to(DEVICE)

    # Run model inference
    with st.spinner("🔍 VisionAI is analysing your image..."):

        with torch.no_grad():

            outputs = model(input_batch)

            probabilities = F.softmax(outputs[0], dim=0)

            top5_prob, top5_idx = torch.topk(
                probabilities,
                5
            )

    # Create prediction dataframe
    df = pd.DataFrame({

        "Class": [
            class_names[i]
            for i in top5_idx.tolist()
        ],

        "Probability": top5_prob.tolist()

    })

    best = df.iloc[0]


    # =====================================================
    # STEP 9: IMAGE PREVIEW AND PREDICTION RESULT
    # =====================================================

    left_col, right_col = st.columns(
        [1, 1.15],
        gap="large"
    )


    # -----------------------------------------------------
    # LEFT COLUMN: IMAGE PREVIEW
    # -----------------------------------------------------
    with left_col:

        st.html("""
        <div class="section-title">
            🖼️ Image Preview
        </div>
        """)

        st.image(
            image,
            caption="Your Uploaded Image 📸",
            width="stretch"
        )

        st.html(f"""
        <div class="info-card">

            <p class="info-text">
                📁 <b>File:</b> {escape(uploaded_file.name)}
            </p>

            <p class="info-text">
                📐 <b>Image size:</b>
                {image.width} × {image.height}
            </p>

            <p class="info-text">
                💻 <b>Processing:</b> CPU
            </p>

        </div>
        """)


    # -----------------------------------------------------
    # RIGHT COLUMN: AI PREDICTION
    # -----------------------------------------------------
    with right_col:

        st.html("""
        <div class="section-title">
            🎯 AI Prediction Result
        </div>
        """)

        # Main prediction card
        st.html(f"""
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
                PREDICTION CONFIDENCE
            </div>

        </div>
        """)


        # Top 5 heading
        st.html("""
        <div class="section-title">
            📊 Top 5 Predictions
        </div>
        """)

        medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]


        # Display Top 5 predictions
        for medal, row in zip(
            medals,
            df.itertuples(index=False)
        ):

            pct = row.Probability * 100

            st.html(f"""
            <div class="prediction-row">

                <div class="prediction-header">

                    <span class="prediction-name">
                        {medal} {escape(row.Class)}
                    </span>

                    <span class="prediction-percentage">
                        {pct:.2f}%
                    </span>

                </div>

                <div class="progress-bg">

                    <div class="progress-fill"
                         style="width:{pct:.2f}%">
                    </div>

                </div>

            </div>
            """)


    # =====================================================
    # STEP 10: PREDICTION ANALYSIS
    # =====================================================
    st.divider()

    st.html("""
    <div class="section-title">
        📈 Prediction Analysis
    </div>
    """)

    chart_col, table_col = st.columns(
        [1.2, 0.8],
        gap="large"
    )


    # -----------------------------------------------------
    # LEFT: PROBABILITY CHART
    # -----------------------------------------------------
    with chart_col:

        st.markdown("**📊 Probability Distribution**")

        chart_data = df.set_index("Class")["Probability"]

        st.bar_chart(
            chart_data,
            color="#6366F1",
            height=320
        )


    # -----------------------------------------------------
    # RIGHT: DETAILED RESULTS TABLE
    # -----------------------------------------------------
    with table_col:

        st.markdown("**📋 Detailed Results**")

        display_df = df.copy()

        display_df["Probability"] = (
            display_df["Probability"].apply(
                lambda x: f"{x:.2%}"
            )
        )

        # Style table with black text and white background
        styled_df = (
            display_df.style
            .set_properties(**{
                "color": "#111827",
                "background-color": "#FFFFFF",
                "border-color": "#E5E7F3"
            })
            .set_table_styles([
                {
                    "selector": "th",
                    "props": [
                        ("color", "#111827"),
                        ("background-color", "#EEF0FF"),
                        ("font-weight", "bold")
                    ]
                }
            ])
        )

        st.dataframe(
            styled_df,
            hide_index=True,
            width="stretch"
        )


    # =====================================================
    # STEP 11: MODEL INFORMATION
    # =====================================================
    st.divider()

    st.html("""
    <div class="section-title">
        🧠 About VisionAI
    </div>

    <div class="info-card">

        <p class="info-text">
            <b>Model:</b> ResNet18
        </p>

        <p class="info-text">
            <b>Framework:</b> PyTorch
        </p>

        <p class="info-text">
            <b>Dataset:</b> ImageNet
        </p>

        <p class="info-text">
            <b>Classification categories:</b> 1,000
        </p>

        <p class="info-text">
            <b>Processing device:</b> CPU
        </p>

    </div>
    """)


# =========================================================
# STEP 12: EMPTY STATE
# =========================================================
else:

    st.html("""
    <div class="empty-card">

        <div class="empty-icon">
            📸
        </div>

        <div class="empty-title">
            Ready to Recognise?
        </div>

        <p class="empty-description">
            Upload an image above to start your
            AI-powered image classification.
        </p>

        <p class="info-text">
            ✨ Supports JPG and PNG formats
        </p>

    </div>
    """)


# =========================================================
# STEP 13: FOOTER
# =========================================================
st.html("""
<div class="footer">

    <p>
        🔮 VisionAI | Powered by ResNet18 & PyTorch
    </p>

    <p>
        Artificial Intelligence Image Classification System
    </p>

    <p>
        Intelligent • Accurate • Efficient
    </p>

</div>
""")
