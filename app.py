from flask import Flask, render_template, request
import os
print("Step 1: Core imports done")

# Model imports removed from top-level to bypass Windows initialization freezing

app = Flask(__name__)
print("Step 3: Flask app created")

# Ensure static and templates directories exist
base_dir = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(base_dir, 'static'), exist_ok=True)
os.makedirs(os.path.join(base_dir, 'templates'), exist_ok=True)
print("Step 4: Directories ensured")

@app.route('/')
def home():
    print("Step 5: Home route accessed")
    return render_template('index.html')

@app.route('/metrics')
def metrics():
    print("Step 6: Metrics route accessed")
    from model import get_metrics
    m = get_metrics()
    return render_template('metrics.html', metrics=m)

@app.route('/predict', methods=['POST'])
def predict():
    print("Step 7: Predict route started")
    try:
        data = request.form
        
        input_data = {
            'Pregnancies': float(data['pregnancies']),
            'Glucose': float(data['glucose']),
            'BloodPressure': float(data['blood_pressure']),
            'SkinThickness': float(data['skin_thickness']),
            'Insulin': float(data['insulin']),
            'BMI': float(data['bmi']),
            'DiabetesPedigreeFunction': float(data['dpf']),
            'Age': float(data['age'])
        }
        print("Step 8: Input parsed")

        from model import get_prediction, get_shap_plot, get_lime_explanation
        prediction, probs = get_prediction(input_data)
        print("Step 9: Prediction done")

        result = "Diabetic" if prediction == 1 else "Not Diabetic"
        prob_percentage = round(probs[prediction] * 100, 2)

        shap_plot_name = "shap_plot.png"
        shap_plot_path = os.path.join(base_dir, 'static', shap_plot_name)

        print("Step 10: Generating SHAP plot...")
        get_shap_plot(input_data, shap_plot_path)

        print("Step 11: Generating LIME explanation...")
        lime_exp = get_lime_explanation(input_data)

        print("Step 12: Rendering result")
        return render_template('index.html', 
                               result=result,
                               probability=prob_percentage,
                               shap_plot=shap_plot_name,
                               lime_exp=lime_exp,
                               input_data=input_data)
                               
    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    print("Step 13: Starting Flask server...")
    print("Server starting at http://127.0.0.1:5000/")
    app.run(debug=False, port=5000)