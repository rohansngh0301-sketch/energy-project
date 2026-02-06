import streamlit as st
import numpy as np
import joblib
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Pune Energy Prediction",
    page_icon="⚡",
    layout="wide"
)

# ---------------- LOAD MODELS ----------------
model = joblib.load(r"C:\Users\rohan\OneDrive\Desktop\enery_model.pkl")
scaler = joblib.load(r"C:\Users\rohan\OneDrive\Desktop\scaler.pkl")
pca = joblib.load(r"C:\Users\rohan\OneDrive\Desktop\pca.pkl")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}
div.stButton > button {
    background-color: #ff9800;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    padding: 10px 20px;
}
.metric-box {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("<h1 style='text-align:center;'>⚡ Pune Office Energy Consumption Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;font-size:18px;'>Machine Learning | PCA | Streamlit Dashboard</p>", unsafe_allow_html=True)

st.markdown("---")

# ---------------- SIDEBAR INPUTS ----------------
st.sidebar.header("🔧 Input Parameters")

load = st.sidebar.number_input("Average Load (kW)", 0.0)
voltage = st.sidebar.slider("Voltage (V)", 180, 260, 230)
current = st.sidebar.number_input("Current (A)", 0.0)
power_factor = st.sidebar.slider("Power Factor", 0.7, 1.0, 0.95)
temperature = st.sidebar.slider("Temperature (°C)", 0, 50, 25)

# ---------------- DASHBOARD METRICS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("📊 Model Used", "Random Forest")

with col2:
    st.metric("⚙️ Dimensionality", "PCA Applied")

with col3:
    st.metric("📂 Features", "19 → Reduced")

# ---------------- PREDICTION ----------------
st.markdown("## 🔋 Energy Consumption Prediction")

if st.button("⚡ Predict Energy"):

    input_data = np.zeros((1, 19))
    input_data[0, 0] = load
    input_data[0, 1] = voltage
    input_data[0, 2] = current
    input_data[0, 3] = power_factor
    input_data[0, 4] = temperature

    input_scaled = scaler.transform(input_data)
    input_pca = pca.transform(input_scaled)

    prediction = model.predict(input_pca)

    st.success(f"🔋 **Predicted Energy Consumption: {prediction[0]:.2f} kWh**")

    # ---------------- VISUALIZATION ----------------
    st.markdown("### 📈 Energy Consumption Visualization")

    sample_data = pd.DataFrame({
        "Hour": list(range(1, 11)),
        "Energy (kWh)": np.random.randint(
            int(prediction[0] - 20),
            int(prediction[0] + 20),
            10
        )
    })

    col4, col5 = st.columns(2)

    with col4:
        st.subheader("🔹 Hourly Energy Trend")
        st.line_chart(sample_data.set_index("Hour"))

    with col5:
        st.subheader("🔹 Energy Distribution")
        st.bar_chart(sample_data.set_index("Hour"))

    st.balloons()

# ---------------- FEATURE TABLE ----------------
st.markdown("## 📂 Input Feature Description")

feature_df = pd.DataFrame({
    "Feature": ["Average Load", "Voltage", "Current", "Power Factor", "Temperature"],
    "Unit": ["kW", "V", "A", "-", "°C"],
    "Description": [
        "Average power demand",
        "Electrical voltage level",
        "Current flowing in circuit",
        "Efficiency of power usage",
        "Ambient temperature"
    ]
})

st.table(feature_df)

# ---------------- EXPLANATION ----------------
with st.expander("📘 How does the system work?"):
    st.write("""
    1. User inputs electrical parameters  
    2. Data is scaled using StandardScaler  
    3. PCA reduces dimensionality  
    4. Machine learning model predicts energy  
    5. Result is visualized using charts  
    """)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center;'>Developed by Rohan | Capstone Project | 2025</p>",
    unsafe_allow_html=True
)
