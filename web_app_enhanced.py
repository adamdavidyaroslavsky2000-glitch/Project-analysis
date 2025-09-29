#!/usr/bin/env python3
"""
Enhanced Flask web application for Churn Guard with advanced features.

This enhanced version includes:
- Data mapping for different project types
- Extended feature support
- Hybrid advice engine (rules + ML)
- SHAP/LIME explainability
- Advanced UI with visualizations
"""

import os
import json
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for
from predict_with_advice import load_model, predict_churn_with_advice
import io
import csv
from datetime import datetime
import warnings

# Import new modules
from mapper import SchemaMapper, ProjectType, FeatureExtractor
from advice import AdviceEngine
from explainability import ExplanationGenerator

app = Flask(__name__)

# Global variables
model = None
schema_mapper = None
advice_engine = None
explanation_generator = None
current_project_type = "generic"

def initialize_system():
    """Initialize the enhanced system with all modules."""
    global model, schema_mapper, advice_engine, explanation_generator, current_project_type
    
    # Load model
    model_path = "churn_model.joblib"
    if os.path.exists(model_path):
        model = load_model(model_path)
        if model is None:
            print("Warning: Model could not be loaded. Predictions will not work.")
    else:
        print(f"Warning: Model file {model_path} not found. Please train the model first.")
    
    # Initialize schema mapper
    schema_mapper = SchemaMapper(ProjectType.GENERIC)
    
    # Initialize advice engine
    advice_engine = AdviceEngine("generic", "advice/data")
    
    # Initialize explanation generator (requires training data)
    if model is not None:
        try:
            # Load some training data for explanation generator
            training_data = load_training_data()
            if training_data is not None:
                feature_names = get_feature_names()
                explanation_generator = ExplanationGenerator(
                    model, feature_names, training_data, "generic"
                )
        except Exception as e:
            print(f"Warning: Could not initialize explanation generator: {e}")

def load_training_data():
    """Load training data for explanation generator."""
    try:
        # Try to load from existing data files
        data_files = [f"data/customer_churn_{i:02d}.csv" for i in range(1, 21)]
        
        for file_path in data_files:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                if len(df) > 100:  # Ensure we have enough data
                    return df.values
        return None
    except Exception as e:
        print(f"Error loading training data: {e}")
        return None

def get_feature_names():
    """Get feature names for the model."""
    return [
        'gender', 'age', 'senior_citizen', 'tenure_months', 'contract_type',
        'payment_method', 'customer_segment', 'has_phone_service',
        'has_internet_service', 'has_streaming_tv', 'has_streaming_movies',
        'purchases_last_month', 'avg_purchase_value', 'satisfaction_score',
        'complaints', 'support_tickets', 'monthly_charges', 'total_charges'
    ]

@app.route('/')
def index():
    """Main page with enhanced prediction form."""
    return render_template('index_enhanced.html', project_type=current_project_type)

@app.route('/setup', methods=['GET', 'POST'])
def setup():
    """Project setup page for configuring project type and data mapping."""
    if request.method == 'POST':
        global current_project_type, schema_mapper, advice_engine, explanation_generator
        
        # Get project type
        project_type = request.form.get('project_type', 'generic')
        current_project_type = project_type
        
        # Update schema mapper
        schema_mapper = SchemaMapper(ProjectType(project_type))
        
        # Update advice engine
        advice_engine = AdviceEngine(project_type, "advice/data")
        
        # Update explanation generator
        if model is not None:
            try:
                training_data = load_training_data()
                if training_data is not None:
                    feature_names = get_feature_names()
                    explanation_generator = ExplanationGenerator(
                        model, feature_names, training_data, project_type
                    )
            except Exception as e:
                print(f"Warning: Could not update explanation generator: {e}")
        
        return redirect(url_for('index'))
    
    return render_template('setup.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Enhanced prediction endpoint with explanations and advice."""
    if model is None:
        return jsonify({'error': 'Model not available. Please train the model first.'}), 500
    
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
        prob, basic_advice = predict_churn_with_advice(model, sample)
        
        # Get enhanced advice
        enhanced_advice = None
        if advice_engine is not None:
            enhanced_advice = advice_engine.generate_advice(sample, prob)
        
        # Get explanation
        explanation = None
        if explanation_generator is not None:
            explanation = explanation_generator.generate_comprehensive_explanation(sample, prob)
        
        return jsonify({
            'success': True,
            'churn_probability': round(prob, 3),
            'basic_advice': basic_advice,
            'enhanced_advice': enhanced_advice,
            'explanation': explanation,
            'project_type': current_project_type
        })
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Enhanced batch prediction with explanations."""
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
                # Convert row to dictionary
                sample = row.to_dict()
                
                # Make prediction
                prob, basic_advice = predict_churn_with_advice(model, sample)
                
                # Get enhanced advice
                enhanced_advice = None
                if advice_engine is not None:
                    enhanced_advice = advice_engine.generate_advice(sample, prob)
                
                # Get explanation
                explanation = None
                if explanation_generator is not None:
                    explanation = explanation_generator.generate_comprehensive_explanation(sample, prob)
                
                results.append({
                    'churn_probability': round(prob, 3),
                    'basic_advice': basic_advice,
                    'enhanced_advice': enhanced_advice,
                    'explanation': explanation
                })
                
            except Exception as e:
                results.append({
                    'churn_probability': 0.0,
                    'basic_advice': [],
                    'enhanced_advice': None,
                    'explanation': None,
                    'error': str(e)
                })
        
        # Add results to dataframe
        df['churn_probability'] = [r['churn_probability'] for r in results]
        df['basic_advice'] = [r['basic_advice'] for r in results]
        df['enhanced_advice'] = [r['enhanced_advice'] for r in results]
        df['explanation'] = [r['explanation'] for r in results]
        
        # Convert to CSV
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        return send_file(
            io.BytesIO(output.getvalue().encode()),
            mimetype='text/csv',
            as_attachment=True,
            download_name='churn_predictions_enhanced.csv'
        )
        
    except Exception as e:
        return jsonify({'error': f'Batch prediction failed: {str(e)}'}), 500

@app.route('/data_mapping', methods=['GET', 'POST'])
def data_mapping():
    """Data mapping interface for different project types."""
    if request.method == 'POST':
        # Handle mapping configuration
        mappings = request.get_json()
        
        # Save mappings
        if schema_mapper is not None:
            for user_col, model_feature in mappings.items():
                schema_mapper.add_custom_mapping(user_col, model_feature)
        
        return jsonify({'success': True})
    
    # Get mapping data for UI
    mapping_data = None
    if schema_mapper is not None:
        mapping_data = schema_mapper.get_mapping_ui_data()
    
    return render_template('data_mapping.html', mapping_data=mapping_data)

@app.route('/advice_effectiveness')
def advice_effectiveness():
    """Get advice effectiveness statistics."""
    if advice_engine is None:
        return jsonify({'error': 'Advice engine not available'}), 500
    
    effectiveness = advice_engine.get_advice_effectiveness()
    return jsonify(effectiveness)

@app.route('/explanation/<int:customer_id>')
def get_explanation(customer_id):
    """Get explanation for a specific customer."""
    if explanation_generator is None:
        return jsonify({'error': 'Explanation generator not available'}), 500
    
    # This would typically load customer data from database
    # For now, return a placeholder
    return jsonify({'error': 'Customer data not found'}), 404

@app.route('/health')
def health():
    """Enhanced health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'schema_mapper_available': schema_mapper is not None,
        'advice_engine_available': advice_engine is not None,
        'explanation_generator_available': explanation_generator is not None,
        'project_type': current_project_type,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/project_types')
def get_project_types():
    """Get available project types."""
    return jsonify({
        'project_types': [
            {'value': 'generic', 'label': 'Generic', 'description': 'General churn prediction'},
            {'value': 'saas', 'label': 'SaaS', 'description': 'Software as a Service'},
            {'value': 'ecommerce', 'label': 'E-commerce', 'description': 'Online retail'},
            {'value': 'mobile_app', 'label': 'Mobile App', 'description': 'Mobile application'},
            {'value': 'telecom', 'label': 'Telecom', 'description': 'Telecommunications'}
        ]
    })

@app.route('/api/feature_mappings/<project_type>')
def get_feature_mappings(project_type):
    """Get feature mappings for a project type."""
    if schema_mapper is None:
        return jsonify({'error': 'Schema mapper not available'}), 500
    
    # Update project type
    schema_mapper.project_type = ProjectType(project_type)
    
    mappings = schema_mapper.get_available_mappings()
    return jsonify({'mappings': mappings})

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('templates', exist_ok=True)
    os.makedirs('advice/data', exist_ok=True)
    os.makedirs('advice/data/models', exist_ok=True)
    os.makedirs('advice/data/history', exist_ok=True)
    
    # Initialize system
    initialize_system()
    
    # Run the app
    print("Starting Enhanced Churn Guard Web Application...")
    print("Open your browser and go to: http://localhost:8080")
    print("Setup page: http://localhost:8080/setup")
    app.run(debug=True, host='0.0.0.0', port=8080)
