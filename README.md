# 📊 Customer Churn Prediction App

A machine learning web application that predicts whether an e-commerce customer is likely to churn, built with **Python**, **scikit-learn**, and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🖥️ App Preview

| Input Form | Prediction Result |
|---|---|
| Fill in customer details (tenure, satisfaction score, complaints, etc.) | Gauge chart, probability bar, and feature importance visualised instantly |

---

## 🚀 Features

- **Interactive Input Form** — 18 customer attributes across demographics, behaviour, and transaction history
- **Real-time Churn Prediction** using a trained Random Forest Classifier
- **3 Visual Charts:**
  - 🎯 Gauge Chart — churn risk meter with green/yellow/red zones
  - 📊 Probability Bar — Stay vs Churn side-by-side
  - 🔑 Feature Importance — top 10 drivers of the prediction
- **Actionable Recommendations** — Low / Medium / High risk advice
- **98.6% Accuracy** and **99.9% ROC-AUC** on the E-Commerce dataset

---

## 🗂️ Project Structure

```
customer_churn_prediction/
│
├── app.py                      # Streamlit UI
├── main.py                     # Model training script
├── E_Commerce_Dataset.xlsx     # Source dataset
├── requirements.txt            # Python dependencies
├── README.md
│
└── model/                      # Auto-generated after training
    ├── churn_model.pkl
    ├── label_encoders.pkl
    └── feature_columns.pkl
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🏋️ Train the Model

Place `E_Commerce_Dataset.xlsx` in the project root, then run:

```bash
python main.py
```

This will:
- Load and preprocess the dataset (handle nulls, encode categoricals)
- Train a Random Forest Classifier (200 estimators)
- Print accuracy, ROC-AUC, and classification report
- Save the trained model and encoders to the `model/` folder

**Expected output:**
```
Dataset shape: (5630, 20)

── Model Evaluation ──────────────────────────────
Accuracy : 0.9858
ROC-AUC  : 0.9993
```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

> ⚠️ Make sure you run `main.py` first to generate the `model/` folder before launching the app.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `pandas` | Data loading and preprocessing |
| `numpy` | Numerical operations |
| `scikit-learn` | Model training and evaluation |
| `streamlit` | Web UI |
| `plotly` | Interactive charts |
| `openpyxl` | Reading `.xlsx` files |

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 📊 Dataset

**Source:** E-Commerce Customer Dataset (`E_Commerce_Dataset.xlsx`)

| Column | Description |
|---|---|
| `Tenure` | Months the customer has been with the platform |
| `CityTier` | City classification (1, 2, or 3) |
| `WarehouseToHome` | Distance from warehouse to customer (km) |
| `Gender` | Male / Female |
| `HourSpendOnApp` | Hours spent on app per day |
| `NumberOfDeviceRegistered` | Number of devices linked |
| `SatisfactionScore` | Customer satisfaction (1–5) |
| `MaritalStatus` | Married / Single / Divorced |
| `NumberOfAddress` | Number of saved addresses |
| `Complain` | Whether the customer raised a complaint (0/1) |
| `OrderAmountHikeFromlastYear` | % increase in order value vs last year |
| `CouponUsed` | Number of coupons used |
| `OrderCount` | Total orders placed |
| `DaySinceLastOrder` | Days since the last order |
| `CashbackAmount` | Average cashback received ($) |
| `Churn` | **Target** — 1 = Churned, 0 = Retained |

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Estimators | 200 trees |
| Train/Test Split | 80% / 20% |
| Accuracy | 98.58% |
| ROC-AUC | 99.93% |
| Top Feature | `Tenure` |

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

1. Fork the repository
2. Create your feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

This project was developed for academic purposes to predict customer churn using machine learning techniques.

---

## 👤 Author

**Garima Agrawal**
- GitHub: [@Garima2019](https://github.com/Garima2019)

---

> ⭐ If you found this project useful, please consider giving it a star!
