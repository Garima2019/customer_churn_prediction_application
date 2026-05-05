"""
Customer Churn Prediction - Streamlit App
Run: streamlit run app.py
"""

import streamlit as st
import pickle
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #dce9f5 0%, #eaf2fb 100%); }
    h1 { text-align: center; color: #1a1a2e; font-weight: 700; }
    .subtitle { text-align: center; color: #555; margin-bottom: 2rem; }
    h3 { color: #1a1a2e; border-bottom: 2px solid #4a90d9; padding-bottom: 4px; }

    .stButton > button {
        width: 100%; background: #1e6feb; color: white;
        font-size: 1.1rem; font-weight: 600; padding: 0.6rem;
        border-radius: 8px; border: none;
    }
    .stButton > button:hover { background: #1558c0; }

    .result-churn {
        background: #fff0f0; border-left: 6px solid #e53e3e;
        padding: 1.2rem; border-radius: 8px; margin: 0.5rem 0;
    }
    .result-stay {
        background: #f0fff4; border-left: 6px solid #38a169;
        padding: 1.2rem; border-radius: 8px; margin: 0.5rem 0;
    }
    .metric-card {
        background: white; border-radius: 10px;
        padding: 1rem 1.5rem; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center; margin-bottom: 0.8rem;
    }
    .team-card {
        background: white; border-radius: 12px;
        padding: 1.5rem; box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        text-align: center; margin-bottom: 1rem;
    }
    .info-box {
        background: white; border-radius: 10px;
        padding: 1.2rem 1.5rem; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-bottom: 1rem; border-left: 4px solid #4a90d9;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    section[data-testid="stSidebar"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)


# ── Load model artifacts ──────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model/churn_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    with open("model/feature_columns.pkl", "rb") as f:
        features = pickle.load(f)
    return model, encoders, features

model, label_encoders, feature_columns = load_artifacts()


# ── Sidebar Navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Churn Predictor")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Prediction", "📖 Documentation", "👥 About Us"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Model Info**")
    st.markdown("🤖 Random Forest (class-balanced)")
    st.markdown("✅ F1 (churn): **~0.93**")
    st.markdown("📈 ROC-AUC: **~0.98**")
    st.markdown("<small>5-fold CV · imbalance-corrected</small>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<small>© 2024 Churn Predictor</small>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Prediction":

    st.markdown("<h1>📊 Customer Churn Prediction</h1>", unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Fill in the customer details below and click <b>Predict</b> to see the churn probability.</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 🧾 Customer Details")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=4)
        city_tier = st.number_input("City Tier", min_value=1, max_value=3, value=2)
        preferred_login = st.selectbox("Preferred Login Device", ["Mobile Phone", "Phone", "Computer"])

    with col2:
        warehouse_to_home = st.number_input("Warehouse To Home (km)", min_value=1, max_value=130, value=6)
        gender = st.selectbox("Gender", ["Male", "Female"])
        preferred_payment = st.selectbox("Preferred Payment Mode",
            ["Debit Card", "UPI", "Cash on Delivery", "E wallet", "Credit Card", "COD", "CC"])

    with col3:
        hour_spend = st.number_input("Hour Spend On App", min_value=0, max_value=5, value=3)
        num_devices = st.number_input("Number Of Devices Registered", min_value=1, max_value=6, value=4)
        satisfaction = st.number_input("Satisfaction Score", min_value=1, max_value=5, value=2)

    with col4:
        marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced"])
        num_address = st.number_input("Number Of Address", min_value=1, max_value=22, value=9)
        preferred_order_cat = st.selectbox("Preferred Order Category",
            ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others", "Mobile"])

    col5, col6, col7 = st.columns(3)
    with col5:
        complain = st.selectbox("Complain (last month)", [0, 1], index=1)
        order_hike = st.number_input("Order Amount Hike From Last Year (%)", min_value=11, max_value=26, value=11)
    with col6:
        coupon_used = st.number_input("Coupons Used", min_value=0, max_value=16, value=1)
        order_count = st.number_input("Order Count", min_value=1, max_value=16, value=5)
    with col7:
        days_since = st.number_input("Days Since Last Order", min_value=0, max_value=46, value=5)
        cashback = st.number_input("Cashback Amount ($)", min_value=0.0, max_value=325.0, value=159.93)

    st.markdown("---")

    if st.button("🔍 Predict Customer Churn"):
        raw = {
            "Tenure": tenure, "PreferredLoginDevice": preferred_login,
            "CityTier": city_tier, "WarehouseToHome": warehouse_to_home,
            "PreferredPaymentMode": preferred_payment, "Gender": gender,
            "HourSpendOnApp": hour_spend, "NumberOfDeviceRegistered": num_devices,
            "PreferedOrderCat": preferred_order_cat, "SatisfactionScore": satisfaction,
            "MaritalStatus": marital_status, "NumberOfAddress": num_address,
            "Complain": complain, "OrderAmountHikeFromlastYear": order_hike,
            "CouponUsed": coupon_used, "OrderCount": order_count,
            "DaySinceLastOrder": days_since, "CashbackAmount": cashback,
        }

        encoded = {}
        for col, val in raw.items():
            if col in label_encoders:
                le = label_encoders[col]
                encoded[col] = le.transform([val])[0] if val in le.classes_ else 0
            else:
                encoded[col] = val

        input_arr = np.array([[encoded[c] for c in feature_columns]])
        prob = model.predict_proba(input_arr)[0]
        churn_prob, stay_prob = prob[1], prob[0]
        prediction = model.predict(input_arr)[0]

        st.markdown("## 📈 Prediction Results")
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if prediction == 1:
                st.markdown(f"""<div class="result-churn">
                    <h2 style="color:#e53e3e;margin:0">🚨 Likely to Churn</h2>
                    <p style="margin:0.4rem 0 0 0;color:#555">
                        Churn Probability: <b style="color:#e53e3e;font-size:1.4rem">{churn_prob:.1%}</b>
                    </p></div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="result-stay">
                    <h2 style="color:#38a169;margin:0">✅ Likely to Stay</h2>
                    <p style="margin:0.4rem 0 0 0;color:#555">
                        Retention Probability: <b style="color:#38a169;font-size:1.4rem">{stay_prob:.1%}</b>
                    </p></div>""", unsafe_allow_html=True)

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f'<div class="metric-card"><b style="color:#e53e3e">Churn Risk</b><br><span style="font-size:1.6rem;font-weight:700">{churn_prob:.1%}</span></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="metric-card"><b style="color:#38a169">Stay Chance</b><br><span style="font-size:1.6rem;font-weight:700">{stay_prob:.1%}</span></div>', unsafe_allow_html=True)

        with res_col2:
            tab1, tab2, tab3 = st.tabs(["🎯 Gauge Chart", "📊 Probability Bar", "🔑 Feature Impact"])

            with tab1:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta", value=churn_prob * 100,
                    title={"text": "Churn Risk (%)"},
                    delta={"reference": 50},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#e53e3e" if prediction == 1 else "#38a169"},
                        "steps": [{"range": [0, 30], "color": "#c6f6d5"},
                                  {"range": [30, 60], "color": "#fef3c7"},
                                  {"range": [60, 100], "color": "#fed7d7"}],
                        "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.75, "value": 50},
                    },
                ))
                fig_gauge.update_layout(height=300, margin=dict(t=40, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with tab2:
                fig_bar = go.Figure(go.Bar(
                    x=["Will Stay", "Will Churn"],
                    y=[stay_prob * 100, churn_prob * 100],
                    marker_color=["#38a169", "#e53e3e"],
                    text=[f"{stay_prob:.1%}", f"{churn_prob:.1%}"],
                    textposition="outside", width=0.4,
                ))
                fig_bar.update_layout(
                    title="Churn vs Retention Probability", yaxis_title="Probability (%)",
                    yaxis_range=[0, 110], height=300, margin=dict(t=50, b=10),
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with tab3:
                importances = model.feature_importances_
                feat_df = sorted(zip(feature_columns, importances), key=lambda x: x[1], reverse=True)[:10]
                labels, values = zip(*feat_df)
                fig_feat = px.bar(x=list(values), y=list(labels), orientation="h",
                    color=list(values), color_continuous_scale="Blues",
                    labels={"x": "Importance", "y": "Feature"},
                    title="Top 10 Feature Importances")
                fig_feat.update_layout(height=350, margin=dict(t=50, b=10),
                    yaxis={"categoryorder": "total ascending"}, showlegend=False,
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_feat, use_container_width=True)

        st.markdown("### 💡 Recommended Action")
        if churn_prob >= 0.7:
            st.error("🔴 **High Risk** – Immediate intervention needed. Offer a personalised discount, dedicated support, or loyalty reward.")
        elif churn_prob >= 0.4:
            st.warning("🟡 **Medium Risk** – Monitor this customer closely. Consider a re-engagement email or exclusive coupon.")
        else:
            st.success("🟢 **Low Risk** – Customer appears satisfied. Continue delivering quality service to maintain loyalty.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DOCUMENTATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📖 Documentation":

    st.markdown("<h1>📖 Documentation</h1>", unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Everything you need to know about this application.</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 🎯 Project Overview")
    st.markdown("""<div class="info-box">
    This application uses a <b>class-balanced Random Forest Classifier</b> trained on an E-Commerce customer dataset
    to predict whether a customer is likely to <b>churn</b> (leave the platform) or <b>stay</b>.
    The model analyses 18 customer attributes across demographics, behaviour, and transaction history
    to generate a real-time churn probability score. The model was selected via <b>5-fold stratified cross-validation</b>
    against XGBoost and Logistic Regression baselines, with class imbalance (~83/17 split) explicitly corrected.
    </div>""", unsafe_allow_html=True)

    st.markdown("### 🛠️ Tech Stack")
    tc1, tc2, tc3, tc4 = st.columns(4)
    with tc1:
        st.markdown('<div class="metric-card">🐍<br><b>Python 3.10+</b><br><small>Core language</small></div>', unsafe_allow_html=True)
    with tc2:
        st.markdown('<div class="metric-card">🎈<br><b>Streamlit</b><br><small>Web UI</small></div>', unsafe_allow_html=True)
    with tc3:
        st.markdown('<div class="metric-card">🤖<br><b>scikit-learn</b><br><small>ML model</small></div>', unsafe_allow_html=True)
    with tc4:
        st.markdown('<div class="metric-card">📊<br><b>Plotly</b><br><small>Charts</small></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🗂️ Project Structure")
    st.code("""
customer_churn_prediction/
│
├── app.py                      # Streamlit UI (this file)
├── main.py                     # Model training script
├── E_Commerce_Dataset.xlsx     # Source dataset
├── requirements.txt            # Python dependencies
├── README.md
│
└── model/                      # Auto-generated after running main.py
    ├── churn_model.pkl         # Trained Random Forest model
    ├── label_encoders.pkl      # Categorical encoders
    └── feature_columns.pkl     # Feature column order
    """, language="bash")

    st.markdown("### 🚀 How to Run")
    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown("**Step 1 — Install dependencies**")
        st.code("pip install -r requirements.txt", language="bash")
        st.markdown("**Step 2 — Train the model**")
        st.code("python main.py", language="bash")
    with rc2:
        st.markdown("**Step 3 — Launch the app**")
        st.code("streamlit run app.py", language="bash")
        st.markdown("**Step 4 — Open in browser**")
        st.code("http://localhost:8501", language="bash")

    st.markdown("### 🧠 Model Details")
    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown("""| Property | Value |\n|---|---|\n| Algorithm | Random Forest (balanced) |\n| Trees | 200 |\n| Imbalance handling | class_weight='balanced' |\n| Validation | 5-fold stratified CV |\n| Train/Test Split | 80% / 20% |\n| Random State | 42 |""")
    with mc2:
        st.markdown("""| Metric | Score |\n|---|---|\n| Accuracy | ~96% |\n| ROC-AUC (CV) | **~0.98** |\n| F1 – Churn class | **~0.93** |\n| Top Feature | Tenure |\n| Dataset Size | 5,630 rows |""")

    st.markdown("### 📋 Input Features")
    with st.expander("Click to see all 18 input features"):
        st.markdown("""
| Feature | Type | Description |
|---|---|---|
| Tenure | Numeric | Months the customer has been on the platform |
| CityTier | Numeric | City classification (1, 2, or 3) |
| WarehouseToHome | Numeric | Distance from warehouse to customer (km) |
| Gender | Categorical | Male / Female |
| HourSpendOnApp | Numeric | Hours spent on app per day |
| NumberOfDeviceRegistered | Numeric | Devices linked to account |
| SatisfactionScore | Numeric | Customer satisfaction rating (1–5) |
| MaritalStatus | Categorical | Married / Single / Divorced |
| NumberOfAddress | Numeric | Number of saved delivery addresses |
| Complain | Binary | Raised a complaint last month (0/1) |
| OrderAmountHikeFromlastYear | Numeric | % increase in order value vs last year |
| CouponUsed | Numeric | Number of coupons used |
| OrderCount | Numeric | Total orders placed |
| DaySinceLastOrder | Numeric | Days since the most recent order |
| CashbackAmount | Numeric | Average cashback received ($) |
| PreferredLoginDevice | Categorical | Mobile Phone / Phone / Computer |
| PreferredPaymentMode | Categorical | Debit Card / UPI / COD / etc. |
| PreferedOrderCat | Categorical | Laptop / Mobile / Fashion / etc. |
        """)

    st.markdown("### 🚦 Risk Level Guide")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.success("🟢 **Low Risk** (< 40%)\n\nCustomer is likely satisfied. Maintain current service quality.")
    with r2:
        st.warning("🟡 **Medium Risk** (40–70%)\n\nMonitor closely. Consider re-engagement campaigns.")
    with r3:
        st.error("🔴 **High Risk** (> 70%)\n\nImmediate action needed. Offer discounts or loyalty rewards.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ABOUT US
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👥 About Us":

    st.markdown("<h1>👥 About Us</h1>", unsafe_allow_html=True)
    st.markdown('<p class="subtitle">The team behind the Customer Churn Prediction App.</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 🎯 Our Mission")
    st.markdown("""<div class="info-box">
    We build intelligent, data-driven tools that help businesses <b>understand and retain their customers</b>.
    This application demonstrates how machine learning can be made accessible and actionable through clean,
    interactive interfaces — turning raw predictions into real business decisions.
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🧑‍💻 Meet the Developer")
    t1, t2, t3 = st.columns(3)

    with t1:
        st.markdown("""<div class="team-card">
            <div style="font-size:3rem">👩‍💻</div>
            <h3 style="margin:0.5rem 0 0.2rem">Garima Agrawal</h3>
            <p style="color:#4a90d9;font-weight:600;margin:0">ML Engineer</p>
            <hr style="margin:0.8rem 0">
            <p style="color:#666;font-size:0.9rem">Model development, training pipeline, and feature engineering.</p>
            <a href="https://github.com/garima2019" target="_blank">🔗 GitHub</a> &nbsp;
            <a href="https://www.linkedin.com/in/garima-agrawal-291a78185/" target="_blank">💼 LinkedIn</a>
                    <a href="https://garimaagw01.wixsite.com/garima_portfolio" target="_blank">🌐 Website</a>
        </div>""", unsafe_allow_html=True)

    # with t2:
    #     st.markdown("""<div class="team-card">
    #         <div style="font-size:3rem">📊</div>
    #         <h3 style="margin:0.5rem 0 0.2rem">Data Source</h3>
    #         <hr style="margin:0.8rem 0">
    #         <a href="https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction/data" target="_blank">🔗 GitHub</a> &nbsp;
    #     </div>""", unsafe_allow_html=True)

    # with t3:
    #     st.markdown("""<div class="team-card">
    #         <div style="font-size:3rem">👩‍📊</div>
    #         <h3 style="margin:0.5rem 0 0.2rem">Team Member 3</h3>
    #         <p style="color:#4a90d9;font-weight:600;margin:0">Data Analyst</p>
    #         <hr style="margin:0.8rem 0">
    #         <p style="color:#666;font-size:0.9rem">Exploratory data analysis, dataset cleaning, and evaluation.</p>
    #         <a href="#" target="_blank">🔗 GitHub</a> &nbsp;
    #         <a href="#" target="_blank">💼 LinkedIn</a>
    #     </div>""", unsafe_allow_html=True)

    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📊 Project Stats")
    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        st.markdown('<div class="metric-card"><b style="color:#4a90d9">Dataset</b><br><span style="font-size:1.5rem;font-weight:700">5,630</span><br><small>customer records</small></div>', unsafe_allow_html=True)
    with s2:
        st.markdown('<div class="metric-card"><b style="color:#4a90d9">Features</b><br><span style="font-size:1.5rem;font-weight:700">18</span><br><small>input variables</small></div>', unsafe_allow_html=True)
    with s3:
        st.markdown('<div class="metric-card"><b style="color:#4a90d9">F1 Score</b><br><span style="font-size:1.5rem;font-weight:700">~0.93</span><br><small>churn class (CV)</small></div>', unsafe_allow_html=True)
    with s4:
        st.markdown('<div class="metric-card"><b style="color:#4a90d9">ROC-AUC</b><br><span style="font-size:1.5rem;font-weight:700">~0.98</span><br><small>5-fold CV score</small></div>', unsafe_allow_html=True)
    with s5:
        st.markdown('<div class="metric-card"><b style="color:#4a90d9">Data Source</b><br><a href="https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction/data" target="_blank" style="font-size:1.1rem;font-weight:700;text-decoration:none;">🔗 View Dataset</a><br><small>Kaggle dataset</small></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📬 Get In Touch")
    st.markdown("""<div class="info-box">
    Have questions, suggestions, or want to collaborate? We'd love to hear from you!<br><br>
    📧 <b>Email:</b> garima.agw01@gmail.com<br>
    🔗 <b>GitHub:</b> <a href="https://github.com/garima2019/customer_churn_prediction_application">github.com/garima2019/customer_churn_prediction_application</a><br>
    💼 <b>LinkedIn:</b> <a href="https://www.linkedin.com/in/garima-agrawal-291a78185/">linkedin.com/in/garima-agrawal-291a78185/</a>
    </div>""", unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<p style='text-align:center; color:#888'>© 2024 – Customer Churn Prediction App</p>", unsafe_allow_html=True)