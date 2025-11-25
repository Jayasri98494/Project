# -----------------------------------------------
# app.py — Geo-AI Disease Outbreak Prediction Dashboard (Fixed Version)
# -----------------------------------------------
import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

# ------------------------------------------------
# 1️⃣ PAGE CONFIGURATION
# ------------------------------------------------
st.set_page_config(
    page_title="Geo-AI Disease Outbreak Predictor",
    layout="wide",
    page_icon="🌍"
)

st.title("🌍 Geo-AI Disease Outbreak Prediction Dashboard")
st.markdown("#### Predict and visualize disease outbreak risk using satellite-inferred environmental data.")

# ------------------------------------------------
# 2️⃣ LOAD DATA
# ------------------------------------------------
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"✅ Dataset Loaded! Shape: {df.shape}")
else:
    st.warning("⚠️ Please upload your `Final_data.csv` file to proceed.")
    st.stop()

# ------------------------------------------------
# 3️⃣ PREPROCESSING
# ------------------------------------------------
df["Cases"] = pd.to_numeric(df["Cases"], errors="coerce").fillna(0)
df["Deaths"] = pd.to_numeric(df["Deaths"], errors="coerce").fillna(0)
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])
df["day"] = df["day"].fillna(1)
df["mon"] = df["mon"].fillna(1)
df["date"] = pd.to_datetime(dict(year=df.year, month=df.mon, day=df.day), errors="coerce")

# Encode categorical features
label_encoders = {}
for col in ["state_ut", "district", "Disease", "week_of_outbreak"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# ------------------------------------------------
# 4️⃣ FEATURE SELECTION AND MODEL TRAINING
# ------------------------------------------------
X = df[[
    "state_ut", "district", "Disease", "week_of_outbreak",
    "year", "mon", "day", "Latitude", "Longitude",
    "preci", "LAI", "Temp"
]]
y = df["Cases"]
y_log = np.log1p(y)

scaler = StandardScaler()
num_features = ["Latitude", "Longitude", "preci", "LAI", "Temp"]
X[num_features] = scaler.fit_transform(X[num_features])

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)

# Model choice
model_choice = st.radio("Select Model", ["Random Forest", "XGBoost"])

if model_choice == "Random Forest":
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
else:
    model = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1)

model.fit(X_train, y_train)
y_pred = np.expm1(model.predict(X_test))
y_true = np.expm1(y_test)

# ------------------------------------------------
# 5️⃣ METRICS (Fixed for older sklearn)
# ------------------------------------------------
r2 = r2_score(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))   # ✅ fixed here
mae = mean_absolute_error(y_true, y_pred)

col1, col2, col3 = st.columns(3)
col1.metric("R² Score", f"{r2:.3f}")
col2.metric("RMSE", f"{rmse:.2f}")
col3.metric("MAE", f"{mae:.2f}")

# ------------------------------------------------
# 6️⃣ FEATURE IMPORTANCE
# ------------------------------------------------
feat_imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)

st.subheader("🌿 Feature Importance")
fig, ax = plt.subplots(figsize=(8,5))
sns.barplot(x=feat_imp.values, y=feat_imp.index, palette="viridis", ax=ax)
st.pyplot(fig)

# ------------------------------------------------
# 7️⃣ OUTBREAK RISK CLASSIFICATION
# ------------------------------------------------
def classify_risk(value, low_thresh, high_thresh):
    if value < low_thresh:
        return "Low"
    elif value < high_thresh:
        return "Medium"
    else:
        return "High"

low_thresh, high_thresh = np.percentile(y_pred, [33, 66])
df_risk = X_test.copy()
df_risk["Predicted_Cases"] = y_pred
df_risk["Risk_Level"] = df_risk["Predicted_Cases"].apply(classify_risk, args=(low_thresh, high_thresh))

# ------------------------------------------------
# 8️⃣ INTERACTIVE HEATMAP
# ------------------------------------------------
st.subheader("🗺️ Predicted Outbreak Heatmap")
heat_data = df_risk[["Latitude", "Longitude", "Predicted_Cases"]].values.tolist()
m = folium.Map(location=[22.5, 79.0], zoom_start=5, tiles="CartoDB positron")
HeatMap(heat_data, radius=10, blur=15, max_zoom=5, min_opacity=0.4).add_to(m)
st_folium(m, width=1100, height=550)

# ------------------------------------------------
# 9️⃣ DISTRICT RISK TABLE
# ------------------------------------------------
st.subheader("📋 District-Level Predicted Risk")
st.dataframe(df_risk[["district", "Predicted_Cases", "Risk_Level"]].head(20))

# ------------------------------------------------
# 🔟 DOWNLOAD RESULTS
# ------------------------------------------------
csv = df_risk.to_csv(index=False).encode("utf-8")
st.download_button("📥 Download Predictions as CSV", csv, "predicted_risks.csv", "text/csv")

st.success("✅ Dashboard Ready — You can visualize risk, download predictions, or re-train with new data!")
