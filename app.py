# app.py  --- Final Clean Version
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# --------------------------------------------------
# Streamlit Page Setup
# --------------------------------------------------
st.set_page_config(page_title="Predictive Delivery Optimizer", layout="wide")
st.title("🚛 Predictive Delivery Optimizer")
st.caption("Developed by **Sukhesh E.** — OFI AI Internship 2025")
st.write("AI-powered delay prediction and operational analytics for NexGen Logistics")

# --------------------------------------------------
# Data Loading
# --------------------------------------------------
@st.cache_data
def load_data():
    orders = pd.read_csv("orders.csv")
    delivery = pd.read_csv("delivery_performance.csv")
    routes = pd.read_csv("routes_distance.csv")
    vehicles = pd.read_csv("vehicle_fleet.csv")
    return orders, delivery, routes, vehicles

orders, delivery, routes, vehicles = load_data()

# --------------------------------------------------
# Clean Column Names (standardize for safety)
# --------------------------------------------------
def clean_columns(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df

orders = clean_columns(orders)
delivery = clean_columns(delivery)
routes = clean_columns(routes)
vehicles = clean_columns(vehicles)

# --------------------------------------------------
# Data Merging
# --------------------------------------------------
common_key = "order_id"
df = orders.merge(delivery, on=common_key, how="inner")
df = df.merge(routes, on=common_key, how="left")

# --------------------------------------------------
# Feature Engineering
# --------------------------------------------------
# Convert numeric delivery days and compute delay
df["promised_delivery_days"] = pd.to_numeric(df["promised_delivery_days"], errors="coerce")
df["actual_delivery_days"] = pd.to_numeric(df["actual_delivery_days"], errors="coerce")
df["delay_days"] = df["actual_delivery_days"] - df["promised_delivery_days"]
df["delayed"] = np.where(df["delay_days"] > 0, 1, 0)
df["delay_hours"] = df["delay_days"] * 24

# Encode categoricals
cat_cols = df.select_dtypes(include="object").columns
le = LabelEncoder()
for col in cat_cols:
    try:
        df[col] = le.fit_transform(df[col].astype(str))
    except Exception:
        pass

# --------------------------------------------------
# Model Training
# --------------------------------------------------
features = [c for c in df.columns if c not in [common_key, "actual_delivery_days",
                                               "promised_delivery_days", "delay_days", "delayed"]]
X = df[features].fillna(0)
y = df["delayed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# --------------------------------------------------
# Streamlit Tabs
# --------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 Overview", "🔍 Delay Prediction", "📊 Visual Analytics", "💡 Recommendations"]
)

# ---------------------  TAB 1  ---------------------
with tab1:
    st.subheader("Overall Delivery KPIs")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Orders", len(df))
    c2.metric("Delayed Deliveries", int(df["delayed"].sum()))
    c3.metric("Model Accuracy", f"{acc*100:.2f}%")
    st.dataframe(df.head())

# ---------------------  TAB 2  ---------------------
with tab2:
    st.subheader("Predict Delivery Delay for New Orders")
    uploaded = st.file_uploader("Upload new order data (CSV)", type=["csv"])
    if uploaded:
        new_data = pd.read_csv(uploaded)
        new_data = clean_columns(new_data)

        # Encode categorical columns present in upload
        for col in cat_cols:
            if col in new_data.columns:
                new_data[col] = le.fit_transform(new_data[col].astype(str))

        # --- Align features with training set ---
        missing_cols = set(X.columns) - set(new_data.columns)
        for col in missing_cols:
            new_data[col] = 0
        new_data = new_data[X.columns]  # same order

        preds = model.predict(new_data.fillna(0))
        new_data["Predicted_Delay"] = np.where(preds == 1, "Likely Delayed", "On-Time")

        st.success("✅ Prediction Completed")
        st.dataframe(new_data)

        csv = new_data.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Predictions", csv, "predictions.csv", "text/csv")

# ---------------------  TAB 3  ---------------------
with tab3:
    st.subheader("Visual Analytics")

    if "carrier" in df.columns:
        fig1 = px.bar(df, x="carrier", y="delay_hours",
                      color="delayed", title="Average Delay by Carrier")
        st.plotly_chart(fig1, use_container_width=True)

    if "distance_km" in df.columns:
        fig2 = px.scatter(df, x="distance_km", y="delay_hours",
                          color="priority", title="Distance vs Delay")
        st.plotly_chart(fig2, use_container_width=True)

    if "order_value_inr" in df.columns:
        fig3 = px.box(df, x="priority", y="order_value_inr",
                      color="delayed", title="Order Value vs Delay by Priority")
        st.plotly_chart(fig3, use_container_width=True)

# ---------------------  TAB 4  ---------------------
with tab4:
    st.subheader("Recommendations & Insights")
    st.markdown("""
    - 🏆 **Best Performing Carriers:** focus on those with the lowest average delay hours.  
    - 🚚 **Vehicle Efficiency:** assign long-distance deliveries to high MPG vehicles.  
    - 🕓 **Predictive Scheduling:** reschedule or reroute high-risk orders.  
    - 🌦️ **Weather Mitigation:** monitor routes with frequent weather impact.  
    """)

    st.write("### Feature Importance")
    feat_imp = (pd.DataFrame({"Feature": X.columns,
                              "Importance": model.feature_importances_})
                .sort_values(by="Importance", ascending=False))
    st.bar_chart(feat_imp.set_index("Feature"))

# --------------------------------------------------
# Sidebar Info
# --------------------------------------------------
st.sidebar.header("About This App")
st.sidebar.info("Build by Sukhesh using Python + Streamlit for OFI's Logistics Innovation Challenge 2025.")
