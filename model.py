import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

import seaborn as sns

# Global variables
model = None
explainer_shap = None
explainer_lime = None
X_train_data = None
feature_names = None
model_metrics = None


def init_model():
    global model, X_train_data, feature_names, model_metrics
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'model.pkl')
    data_path = os.path.join(base_dir, 'data', 'diabetes.csv')
    static_dir = os.path.join(base_dir, 'static')
    os.makedirs(static_dir, exist_ok=True)
    
    if model is not None:
        return

    if os.path.exists(model_path) and os.path.exists(os.path.join(base_dir, 'X_train.pkl')):
        print("Loading pre-trained model from disk...")
        model = joblib.load(model_path)
        X_train_data = joblib.load(os.path.join(base_dir, 'X_train.pkl'))
        feature_names = X_train_data.columns.tolist()
        
        # Load metrics if exists
        metrics_path = os.path.join(base_dir, 'model_metrics.pkl')
        if os.path.exists(metrics_path):
            model_metrics = joblib.load(metrics_path)

    else:
        print("Training model from scratch...")
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset not found at {data_path}.")
            
        df = pd.read_csv(data_path)
        
        # Preprocessing
        cols_to_replace = ['Glucose', 'BloodPressure', 'BMI', 'Insulin']
        for col in cols_to_replace:
            df[col] = df[col].replace(0, np.nan)
            df[col] = df[col].fillna(df[col].median())
            
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        feature_names = X.columns.tolist()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_train_data = X_train
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Save model
        joblib.dump(model, model_path)
        joblib.dump(X_train, os.path.join(base_dir, 'X_train.pkl'))
        
        # Metrics
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        # Confusion Matrix
        plt.figure(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Not Diabetic', 'Diabetic'],
                    yticklabels=['Not Diabetic', 'Diabetic'])
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(os.path.join(static_dir, 'confusion_matrix.png'))
        plt.close()
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(6,4))
        plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
        plt.plot([0,1], [0,1], linestyle='--')
        plt.legend()
        plt.title('ROC Curve')
        plt.tight_layout()
        plt.savefig(os.path.join(static_dir, 'roc_curve.png'))
        plt.close()
        
        model_metrics = {
            'accuracy': round(acc * 100, 2),
            'precision': round(prec * 100, 2),
            'recall': round(rec * 100, 2),
            'f1': round(f1 * 100, 2)
        }
        
        joblib.dump(model_metrics, os.path.join(base_dir, 'model_metrics.pkl'))

    print("Model ready (no explainers yet).")


def get_metrics():
    global model_metrics
    if model is None:
        init_model()
    return model_metrics


def get_prediction(input_data):
    if model is None:
        init_model()
        
    df_input = pd.DataFrame([input_data])
    df_input = df_input[feature_names]
    
    prediction = model.predict(df_input)[0]
    probabilities = model.predict_proba(df_input)[0]
    
    return int(prediction), probabilities


def get_shap_plot(input_data, output_path):
    global explainer_shap
    
    import shap

    if model is None:
        init_model()
    
    if explainer_shap is None:
        print("Initializing SHAP...")
        explainer_shap = shap.TreeExplainer(model)

    df_input = pd.DataFrame([input_data])
    df_input = df_input[feature_names]
    
    shap_values = explainer_shap(df_input)
    
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]
    
    plt.figure()
    shap.waterfall_plot(shap_values[0], show=False)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()


def get_lime_explanation(input_data):
    global explainer_lime
    
    import lime.lime_tabular
    
    if model is None:
        init_model()
    
    if explainer_lime is None:
        print("Initializing LIME...")
        explainer_lime = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train_data.values,
            feature_names=feature_names,
            class_names=['Not Diabetic', 'Diabetic'],
            mode='classification',
            random_state=42
        )
    
    df_input = pd.DataFrame([input_data])
    df_input = df_input[feature_names]
    
    exp = explainer_lime.explain_instance(
        data_row=df_input.iloc[0].values,
        predict_fn=model.predict_proba,
        num_features=8
    )
    
    return exp.as_list()