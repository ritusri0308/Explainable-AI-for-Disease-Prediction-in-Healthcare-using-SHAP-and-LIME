# Explainable AI for Disease Prediction in Healthcare 🩺🤖

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-lightgrey.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange.svg)

A production-ready full-stack web application designed to predict the likelihood of diabetes using a Machine Learning pipeline. Beyond just simple predictions, this application leverages cutting-edge **Explainable AI (XAI)** frameworks like **SHAP** and **LIME** to crack open the "black box" of the model, allowing medical professionals to understand *exactly why* the AI made its decision.

## ✨ Key Features
- **Intelligent Prediction:** Trained via `RandomForestClassifier` using predictive medical indicators.
- **Glass-Box Explainability:**
  - **SHAP (SHapley Additive exPlanations):** Waterfall charts visualizing the weight and contribution of every individual patient data point.
  - **LIME (Local Interpretable Model-agnostic Explanations):** Generates a localized tabular ruleset predicting exactly why the AI flagged a specific label.
- **Dynamic Frontend Dashboard:** Beautiful Glassmorphism UI fully equipped with real-time responsive Light/Dark modes, form validation, and Medical Tooltips.
- **Evaluation Metrics Route:** Built in `/metrics` UI tab that dynamically generates ROC Curves and Confusion Matrices to evaluate data integrity.
- **Lazy Initialization Engine:** Bypass standard Windows OS and Werkzeug locks to speed up initialization via `joblib` model caching.

## 🚀 Quickstart Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/XAI-Healthcare.git
   cd XAI-Healthcare
   ```

2. **Install dependencies:**
   It is highly recommended you run this inside a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the Production App:**
   ```bash
   python app.py
   ```
   *Then access the UI at `http://127.0.0.1:5000/`*

## 📁 Directory Structure
```
XAI-Healthcare/
│
├── app.py                   # Main Flask Application Router
├── model.py                 # Core Machine Learning & XAI logic
├── requirements.txt         # Dependency Manifest
├── data/                    
│   └── diabetes.csv         # Core dataset
├── static/                  
│   ├── style.css            # Custom responsive Glassmorphic styling
│   └── (Generated Images)   # System will automatically generate dynamic plots here!
└── templates/
    ├── index.html           # Main Predictor Dashboard UI
    └── metrics.html         # Evaluation Metrics Dashboard UI
```

## 🧠 Medical Disclaimer
This application relies on the Pima Indians Diabetes dataset. It is strictly an academic/research tool built to showcase Explainable Machine Learning architectures. It should **not** be used for genuine medical diagnosis without human healthcare professional clearance.
