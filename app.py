import streamlit as st
import pandas as pd

from data_loader import load_data, prepare_data
from modeling import train_models

# Page config
st.set_page_config(
    page_title="Sales Prediction Dashboard",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Sales Prediction Dashboard")
st.write("Predict product sales based on advertising budget")

# Load data
df = load_data("Advertising.csv")

# Show dataset
with st.expander("📁 View Dataset"):
    st.dataframe(df.head())

# Prepare data
X, y = prepare_data(df)

# Train models
models, _, _ = train_models(X, y)

# Select best model
model = models["Tuned Random Forest"]

# Sidebar inputs
st.sidebar.header("📌 Enter Advertising Budget")

tv = st.sidebar.slider("TV Advertising Budget", 0, 300, 150)
radio = st.sidebar.slider("Radio Advertising Budget", 0, 50, 25)
newspaper = st.sidebar.slider("Newspaper Advertising Budget", 0, 100, 30)

# Prediction
prediction = model.predict([[tv, radio, newspaper]])

st.subheader("📈 Predicted Sales")
st.success(f"Estimated Sales: {prediction[0]:.2f}")

# Feature importance
st.subheader("📊 Feature Importance")
if hasattr(model, "feature_importances_"):
    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    st.bar_chart(importance_df.set_index("Feature"))
