# ---------------------------------------------------------
# Windows fix: avoids "OMP: Error #15 ... libiomp5md.dll already initialized".
# Must be set BEFORE torch is imported.
# ---------------------------------------------------------
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# =========================================================
# Step 1: Create a Streamlit application with page title and layout
# =========================================================
import streamlit as st

st.set_page_config(
    page_title="Image Classifier",
    layout="centered",
)

# =========================================================
# Step 2: Import required libraries
# (Streamlit is imported above because set_page_config must be the first Streamlit call)
# =========================================================
from html import escape

import torch                                  # PyTorch
import torch.nn.functional as F
from torchvision import models                # Torchvision
from PIL import Image                         # PIL
import pandas as pd                           # Pandas

# =========================================================
# Step 3: Configure the application to run on CPU only
# =========================================================
DEVICE = torch.device("cpu")

# ---------------------------------------------------------
# Cute styling (pastel theme, rounded cards)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    /* White page, black text, dark blue panes */
    .stApp { background: #FFFFFF; }
    .stApp h1, .stApp h2, .stApp h3, .stApp h5, .stApp p, .stApp label, .stApp span,
    .stApp [data-testid="stMarkdownContainer"] { color: #000000; }
    header[data-testid="stHeader"] { background: transparent; }

    .hero { text-align: center; padding: 8px 0 4px 0; }
    .hero h1 { font-size: 2.4rem; margin-bottom: 0; color: #000000; }
    .hero p { font-size: 1.05rem; margin-top: 4px; color: #000000; }

    .badge {
        display: inline-block; padding: 4px 12px; margin: 2px 3px;
        border-radius: 999px; background: #0B2559; color: #FFFFFF !important;
        font-size: 0.85rem; font-weight: 600;
    }

    /* Dark blue panes: white text inside so it stays readable */
    .card {
        background: #0B2559; border-radius: 14px; padding: 18px 20px;
        margin: 12px 0; border: 1px solid #0B2559;
    }
    .card, .card *, .card h3 { color: #FFFFFF !important; }
    .top-card { text-align: center; }
    .top-card .label { font-size: 1.8rem; font-weight: 800; }
    .top-card .conf  { font-size: 1.1rem; font-weight: 700; }

    .row { margin: 10px 0; }
    .row-head { display: flex; justify-content: space-between;
                font-weight: 600; font-size: 0.95rem; }
    .track { background: #1E3F85; border-radius: 999px; height: 12px; overflow: hidden; }
    .fill  { height: 100%; border-radius: 999px; background: #FFFFFF; }

    [data-testid="stFileUploader"] section {
        background: #0B2559; border: 2px dashed #FFFFFF; border-radius: 14px;
    }
    [data-testid="stFileUploader"] section * { color: #FFFFFF !important; }
    [data-testid="stImage"] img { border-radius: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# Step 4: Load pre-trained ResNet18 and set evaluation mode
# =========================================================
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()                              # evaluation mode
    return model, weights


model, weights = load_model()

# =========================================================
# Step 5: Recommended preprocessing for the ResNet18 pretrained weights
# (Resize 256 -> CenterCrop 224 -> ToTensor -> Normalize with ImageNet mean/std)
# =========================================================
preprocess = weights.transforms()
class_names = weights.meta["categories"]      # 1000 ImageNet class labels

# =========================================================
# Step 6: User interface - upload a JPG or PNG image
# =========================================================
st.markdown(
    """
    <div class="hero">
        <h1> Image Classifier</h1>
        <p>Show me a picture and I'll guess what's in it!</p>
        <span class="badge">🧠 ResNet18</span>
        <span class="badge">🔥 PyTorch</span>
        <span class="badge">💻 CPU only</span>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader("📤 Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Your picture 📸", width="stretch")

    # =====================================================
    # Step 7: Convert image to tensor and run inference without gradients
    # =====================================================
    input_tensor = preprocess(image)                        # [3, 224, 224]
    input_batch = input_tensor.unsqueeze(0).to(DEVICE)      # [1, 3, 224, 224]

    with torch.no_grad():
        outputs = model(input_batch)                        # logits [1, 1000]

        # =================================================
        # Step 8: Softmax and top-5 predictions
        # =================================================
        probabilities = F.softmax(outputs[0], dim=0)
        top5_prob, top5_idx = torch.topk(probabilities, 5)

    df = pd.DataFrame({
        "Class": [class_names[i] for i in top5_idx.tolist()],
        "Probability": top5_prob.tolist(),
    })

    # Top-1 highlight card
    best = df.iloc[0]
    st.markdown(
        f"""
        <div class="card top-card">
            <div>🎉 I think this is...</div>
            <div class="label">{escape(best['Class'])}</div>
            <div class="conf">{best['Probability']:.2%} sure</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top-5 list with cute progress bars
    medals = ["🥇", "🥈", "🥉", "🎀", "🌸"]
    rows = ""
    for medal, row in zip(medals, df.itertuples(index=False)):
        pct = row.Probability * 100
        rows += f"""
        <div class="row">
            <div class="row-head"><span>{medal} {escape(row.Class)}</span><span>{pct:.2f}%</span></div>
            <div class="track"><div class="fill" style="width:{max(pct, 1):.2f}%"></div></div>
        </div>"""
    st.markdown(
        f'<div class="card"><h3 style="margin-top:0">🔍 Top-5 Predictions</h3>{rows}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("##### 📋 Predictions Table")
    st.dataframe(df, hide_index=True, width="stretch")

    # =====================================================
    # Step 9: Bar chart of prediction probabilities
    # =====================================================
    st.markdown("##### 📊 Probability Bar Chart")
    st.bar_chart(df.set_index("Class")["Probability"], color="#0B2559")
else:
    st.info("👆 Upload a picture to get started!")

# =========================================================
# Step 10: Run and test
#   Terminal:  streamlit run app.py
#   Test with several images and record the top-5 results.
# =========================================================
