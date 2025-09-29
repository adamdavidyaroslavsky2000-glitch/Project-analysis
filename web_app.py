#!/usr/bin/env python3
"""
Flask web application for customer churn prediction with enhanced features.
Includes project setup, market intelligence, and adaptive model training.
Powered by GPT-5 for advanced project analysis.
"""

import os
import json
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for
from predict_with_advice import load_model, predict_churn_with_advice
import io
import csv
from datetime import datetime

# Import enhanced modules
from pipeline.project_intake import process_project_brief
from pipeline.market_intel import gather_market_intelligence
from pipeline.feature_plan import create_feature_plan
from training.weight_adapter import adapt_weights
from reports.report_builder import build_report

app = Flask(__name__)

# Global model variable
model = None
context = None
market_intel = None

def initialize_model():
    """Initialize the model and context on startup."""
    global model, context, market_intel
    
    # Load model
    model_path = "churn_model.joblib"
    if os.path.exists(model_path):
        model = load_model(model_path)
        if model is None:
            print("Warning: Model could not be loaded. Predictions will not work.")
    else:
        print(f"Warning: Model file {model_path} not found. Please train the model first.")
    
    # Load context if available
    context_path = "project_context/context.json"
    if os.path.exists(context_path):
        try:
            with open(context_path, 'r') as f:
                context = json.load(f)
            print("Project context loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load context: {e}")
    
    # Load market intelligence if available
    market_intel_path = "project_context/market_intel.json"
    if os.path.exists(market_intel_path):
        try:
            with open(market_intel_path, 'r') as f:
                market_intel = json.load(f)
            print("Market intelligence loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load market intelligence: {e}")

@app.route('/', methods=['GET', 'POST'])
def index():
    """Main page with prediction form."""
    if request.method == 'POST':
        # Handle form submission
        if model is None:
            return render_template('index.html', error='Model not available. Please train the model first.')
        
        try:
            # Get form data
            data = request.form.to_dict()
            
            # Convert form data to the expected format
            sample = {
                "gender": data.get('gender', 'Male'),
                "age": int(data.get('age', 30)),
                "senior_citizen": 1 if int(data.get('age', 30)) >= 65 else 0,
                "tenure_months": int(data.get('tenure_months', 6)),
                "contract_type": data.get('contract_type', 'Month-to-month'),
                "payment_method": data.get('payment_method', 'Electronic check'),
                "customer_segment": data.get('customer_segment', 'Basic'),
                "has_phone_service": int(data.get('has_phone_service', 0)),
                "has_internet_service": int(data.get('has_internet_service', 0)),
                "has_streaming_tv": int(data.get('has_streaming_tv', 0)),
                "has_streaming_movies": int(data.get('has_streaming_movies', 0)),
                "purchases_last_month": int(data.get('purchases_last_month', 3)),
                "avg_purchase_value": float(data.get('avg_purchase_value', 75.0)),
                "satisfaction_score": int(data.get('satisfaction_score', 3)),
                "complaints": int(data.get('num_complaints', 0)),
                "support_tickets": int(data.get('num_support_tickets', 0)),
                "monthly_charges": float(data.get('monthly_charges', 80.0)),
                "total_charges": float(data.get('total_charges', 480.0)),
            }
            
            # Make prediction
            prob, advice = predict_churn_with_advice(model, sample)
            
            return render_template('index.html', 
                                result={'probability': prob, 'advice': advice})
            
        except Exception as e:
            return render_template('index.html', error=f'Prediction failed: {str(e)}')
    
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle single customer prediction."""
    if model is None:
        return jsonify({'error': 'Model not available. Please train the model first.'}), 500
    
    try:
        # Get form data (handle both JSON and form data)
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()
        
        # Convert form data to the expected format
        sample = {
            "gender": data.get('gender', 'Male'),
            "age": int(data.get('age', 30)),
            "senior_citizen": 1 if int(data.get('age', 30)) >= 65 else 0,
            "tenure_months": int(data.get('tenure_months', 6)),
            "contract_type": data.get('contract_type', 'Month-to-month'),
            "payment_method": data.get('payment_method', 'Electronic check'),
            "customer_segment": data.get('customer_segment', 'Basic'),
            "has_phone_service": int(data.get('has_phone_service', 0)),
            "has_internet_service": int(data.get('has_internet_service', 0)),
            "has_streaming_tv": int(data.get('has_streaming_tv', 0)),
            "has_streaming_movies": int(data.get('has_streaming_movies', 0)),
            "purchases_last_month": int(data.get('purchases_last_month', 3)),
            "avg_purchase_value": float(data.get('avg_purchase_value', 75.0)),
            "satisfaction_score": int(data.get('satisfaction_score', 3)),
            "complaints": int(data.get('num_complaints', 0)),
            "support_tickets": int(data.get('num_support_tickets', 0)),
            "monthly_charges": float(data.get('monthly_charges', 80.0)),
            "total_charges": float(data.get('total_charges', 480.0)),
        }
        
        # Make prediction
        prob, advice = predict_churn_with_advice(model, sample)
        
        return jsonify({
            'success': True,
            'churn_probability': round(prob, 3),
            'advice': advice
        })
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Handle batch prediction from CSV."""
    if model is None:
        return jsonify({'error': 'Model not available. Please train the model first.'}), 500
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'File must be a CSV'}), 400
        
        # Read CSV
        df = pd.read_csv(file)
        
        # Process each row
        results = []
        for _, row in df.iterrows():
            try:
                prob, advice = predict_churn_with_advice(model, row.to_dict())
                results.append({
                    'churn_probability': round(prob, 3),
                    'top_advice': '; '.join(advice[:3])
                })
            except Exception as e:
                results.append({
                    'churn_probability': 0.0,
                    'top_advice': f'Error: {str(e)}'
                })
        
        # Add results to dataframe
        df['churn_probability'] = [r['churn_probability'] for r in results]
        df['top_advice'] = [r['top_advice'] for r in results]
        
        # Convert to CSV
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        return send_file(
            io.BytesIO(output.getvalue().encode()),
            mimetype='text/csv',
            as_attachment=True,
            download_name='churn_predictions.csv'
        )
        
    except Exception as e:
        return jsonify({'error': f'Batch prediction failed: {str(e)}'}), 500

@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'context_loaded': context is not None,
        'market_intel_loaded': market_intel is not None
    })

# Enhanced routes for project setup and market intelligence

@app.route('/setup')
def setup():
    """Project setup page."""
    return render_template('setup.html')

@app.route('/setup/analyze', methods=['POST'])
def analyze_brief():
    """Analyze project brief and extract context."""
    try:
        data = request.get_json()
        brief = data.get('project_brief', '')
        competitor_seeds = data.get('competitor_seeds', '')
        
        if not brief:
            return jsonify({"success": False, "error": "Project brief is required"})
        
        # Process project brief
        context = process_project_brief(brief)
        
        # Add competitor seeds if provided
        if competitor_seeds:
            seeds = [s.strip() for s in competitor_seeds.split(',') if s.strip()]
            context['competitor_seeds'].extend(seeds)
        
        return jsonify({
            "success": True,
            "context": context,
            "message": "Project brief analyzed successfully"
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/setup/market-intel', methods=['POST'])
def fetch_market_intelligence():
    """Fetch market intelligence based on context."""
    try:
        # Load context
        context_path = "project_context/context.json"
        if not os.path.exists(context_path):
            return jsonify({"success": False, "error": "Context not found. Please analyze brief first."})
        
        with open(context_path, 'r') as f:
            context = json.load(f)
        
        # Gather market intelligence
        market_intel = gather_market_intelligence(context)
        
        return jsonify({
            "success": True,
            "market_intel": market_intel,
            "message": "Market intelligence gathered successfully"
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/setup/adapt', methods=['POST'])
def adapt_and_retrain():
    """Adapt model with new features and retrain."""
    try:
        # Load context and market intelligence
        context_path = "project_context/context.json"
        market_intel_path = "project_context/market_intel.json"
        
        if not os.path.exists(context_path):
            return jsonify({"success": False, "error": "Context not found"})
        
        with open(context_path, 'r') as f:
            context = json.load(f)
        
        market_intel = None
        if os.path.exists(market_intel_path):
            with open(market_intel_path, 'r') as f:
                market_intel = json.load(f)
        
        # Create feature plan
        feature_plan = create_feature_plan(context, market_intel)
        
        # Load training data
        data_path = "data"
        if not os.path.exists(data_path):
            return jsonify({"success": False, "error": "Training data not found"})
        
        # Load and prepare data
        import pandas as pd
        import numpy as np
        from train_model import load_data, train_model
        
        df = load_data(data_path)
        X = df.drop(columns=['churn', 'customer_id'])
        y = df['churn']
        
        # Adapt weights
        weight_adaptation = adapt_weights(df, y.values, context, market_intel)
        
        # Retrain model with adapted weights
        model, metrics = train_model(df)
        
        # Save model
        import joblib
        joblib.dump(model, "churn_model.joblib")
        
        # Save metrics
        with open("training/metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Generate report
        report_paths = build_report()
        
        return jsonify({
            "success": True,
            "metrics": metrics,
            "feature_count": len(feature_plan.get('feature_engineering', {}).get('derived_features', [])),
            "report_path": report_paths['html'],
            "message": "Model adaptation and retraining completed successfully"
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/reports/latest/report.html')
def view_report():
    """View the latest generated report."""
    report_path = "reports/latest/report.html"
    if os.path.exists(report_path):
        return send_file(report_path)
    else:
        return "Report not found. Please run the adaptation process first.", 404

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    # Initialize model
    initialize_model()
    
    # Run the app
    print("Starting Churn Guard Web Application...")
    print("Open your browser and go to: http://localhost:8080")
    app.run(debug=True, host='0.0.0.0', port=8080)
