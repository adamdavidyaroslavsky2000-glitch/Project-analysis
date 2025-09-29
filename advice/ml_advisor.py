"""
ML-based Advice Advisor for Churn Guard

Learns from historical advice outcomes to provide data-driven recommendations
for churn prevention based on what has worked in the past.
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings


class MLAdvisor:
    """
    ML-based advisor that learns from historical advice outcomes.
    
    Uses machine learning to predict which advice will be most effective
    for specific customer profiles based on historical success patterns.
    """
    
    def __init__(self, project_type: str = "generic", data_dir: str = "advice/data"):
        """
        Initialize ML advisor.
        
        Args:
            project_type: Type of project (saas, ecommerce, mobile_app, telecom, generic)
            data_dir: Directory to store ML models and data
        """
        self.project_type = project_type.lower()
        self.data_dir = data_dir
        self.model = None
        self.feature_columns = []
        self.advice_types = set()
        self.model_file = f"{data_dir}/models/ml_advisor_{self.project_type}.pkl"
        
        # Load existing model if available
        self._load_model()
    
    def _load_model(self):
        """Load existing ML model if available."""
        if os.path.exists(self.model_file):
            try:
                with open(self.model_file, 'rb') as f:
                    model_data = pickle.load(f)
                    self.model = model_data['model']
                    self.feature_columns = model_data['feature_columns']
                    self.advice_types = set(model_data['advice_types'])
            except Exception as e:
                print(f"Warning: Could not load ML model: {e}")
                self.model = None
    
    def _save_model(self):
        """Save ML model to file."""
        if self.model is not None:
            model_data = {
                'model': self.model,
                'feature_columns': self.feature_columns,
                'advice_types': list(self.advice_types),
                'project_type': self.project_type,
                'timestamp': datetime.now().isoformat()
            }
            
            os.makedirs(os.path.dirname(self.model_file), exist_ok=True)
            with open(self.model_file, 'wb') as f:
                pickle.dump(model_data, f)
    
    def _prepare_training_data(self, advice_history: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data from advice history.
        
        Args:
            advice_history: List of historical advice records
            
        Returns:
            Tuple of (features, targets)
        """
        if not advice_history:
            return np.array([]), np.array([])
        
        # Extract features and targets
        features_list = []
        targets_list = []
        
        for record in advice_history:
            if 'advice_given' not in record or 'churn_occurred' not in record:
                continue
            
            # Extract customer features
            customer_features = self._extract_customer_features(record)
            if not customer_features:
                continue
            
            # For each advice given, create a training example
            for advice in record['advice_given']:
                advice_type = advice.get('type', 'unknown')
                self.advice_types.add(advice_type)
                
                # Create feature vector
                feature_vector = list(customer_features.values())
                feature_vector.append(1 if advice_type in ['engagement_boost', 'satisfaction_recovery'] else 0)
                feature_vector.append(1 if advice_type in ['early_retention', 'comprehensive_retention'] else 0)
                feature_vector.append(1 if advice_type in ['support_intervention', 'dedicated_support'] else 0)
                
                features_list.append(feature_vector)
                
                # Target: 1 if advice was successful (no churn), 0 otherwise
                targets_list.append(0 if record['churn_occurred'] else 1)
        
        if not features_list:
            return np.array([]), np.array([])
        
        # Convert to numpy arrays
        features = np.array(features_list)
        targets = np.array(targets_list)
        
        # Store feature column names
        if not self.feature_columns:
            self.feature_columns = list(customer_features.keys()) + [
                'is_engagement_advice', 'is_retention_advice', 'is_support_advice'
            ]
        
        return features, targets
    
    def _extract_customer_features(self, record: Dict) -> Dict[str, float]:
        """
        Extract customer features from a record.
        
        Args:
            record: Historical record dictionary
            
        Returns:
            Dictionary of customer features
        """
        # This is a simplified feature extraction
        # In practice, you'd want more sophisticated feature engineering
        
        features = {
            'satisfaction_score': record.get('satisfaction_score', 3.0),
            'tenure_months': record.get('tenure_months', 0.0),
            'engagement_score': record.get('engagement_score', 0.0),
            'monthly_charges': record.get('monthly_charges', 0.0),
            'complaints': record.get('complaints', 0.0),
            'support_tickets': record.get('support_tickets', 0.0),
            'churn_probability': record.get('churn_probability', 0.5)
        }
        
        # Add project-specific features
        if self.project_type == "saas":
            features.update({
                'usage_intensity': record.get('usage_intensity', 0.0),
                'feature_usage': record.get('feature_usage', 0.0),
                'payment_consistency': record.get('payment_consistency', 1.0)
            })
        elif self.project_type == "ecommerce":
            features.update({
                'purchases_last_month': record.get('purchases_last_month', 0.0),
                'avg_purchase_value': record.get('avg_purchase_value', 0.0),
                'cart_abandonment_rate': record.get('cart_abandonment_rate', 0.3)
            })
        elif self.project_type == "mobile_app":
            features.update({
                'session_time': record.get('session_time', 0.0),
                'feature_usage': record.get('feature_usage', 0.0),
                'subscription_status': record.get('subscription_status', 0.0)
            })
        elif self.project_type == "telecom":
            features.update({
                'usage_intensity': record.get('usage_intensity', 0.0),
                'service_issues': record.get('service_issues', 0.0),
                'payment_consistency': record.get('payment_consistency', 1.0)
            })
        
        return features
    
    def train_model(self, advice_history: List[Dict]) -> Dict[str, Any]:
        """
        Train the ML model on historical advice data.
        
        Args:
            advice_history: List of historical advice records
            
        Returns:
            Training results dictionary
        """
        if not advice_history:
            return {"error": "No training data available"}
        
        # Prepare training data
        X, y = self._prepare_training_data(advice_history)
        
        if len(X) == 0:
            return {"error": "No valid training examples found"}
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Get feature importance
        feature_importance = dict(zip(self.feature_columns, self.model.feature_importances_))
        
        # Save model
        self._save_model()
        
        return {
            "accuracy": accuracy,
            "training_samples": len(X_train),
            "test_samples": len(X_test),
            "feature_importance": feature_importance,
            "advice_types": list(self.advice_types)
        }
    
    def generate_advice(self, customer_data: Dict, churn_probability: float) -> List[Dict]:
        """
        Generate ML-based advice for a customer.
        
        Args:
            customer_data: Customer data dictionary
            churn_probability: Predicted churn probability
            
        Returns:
            List of ML-based advice recommendations
        """
        if self.model is None:
            return []
        
        # Extract customer features
        customer_features = self._extract_customer_features(customer_data)
        
        # Generate advice for different advice types
        advice_recommendations = []
        
        for advice_type in self.advice_types:
            # Create feature vector for this advice type
            feature_vector = list(customer_features.values())
            feature_vector.append(1 if advice_type in ['engagement_boost', 'satisfaction_recovery'] else 0)
            feature_vector.append(1 if advice_type in ['early_retention', 'comprehensive_retention'] else 0)
            feature_vector.append(1 if advice_type in ['support_intervention', 'dedicated_support'] else 0)
            
            # Predict success probability
            success_prob = self.model.predict_proba([feature_vector])[0][1]
            
            # Only recommend if success probability is high
            if success_prob > 0.6:
                advice_recommendations.append({
                    'type': advice_type,
                    'advice': self._get_advice_text(advice_type, customer_data),
                    'confidence': success_prob,
                    'priority': 'high' if success_prob > 0.8 else 'medium',
                    'impact': 'high' if success_prob > 0.8 else 'medium',
                    'source': 'ml'
                })
        
        # Sort by confidence
        advice_recommendations.sort(key=lambda x: x['confidence'], reverse=True)
        
        return advice_recommendations[:3]  # Return top 3 recommendations
    
    def _get_advice_text(self, advice_type: str, customer_data: Dict) -> str:
        """
        Get advice text for a specific advice type.
        
        Args:
            advice_type: Type of advice
            customer_data: Customer data dictionary
            
        Returns:
            Advice text string
        """
        advice_templates = {
            'engagement_boost': "Increase customer engagement through personalized interactions and value-added services.",
            'satisfaction_recovery': "Implement immediate satisfaction improvement measures with dedicated support.",
            'early_retention': "Deploy early-stage retention program with onboarding support and regular check-ins.",
            'comprehensive_retention': "Execute comprehensive retention strategy with multiple touchpoints and incentives.",
            'support_intervention': "Provide proactive support intervention to address potential issues before escalation.",
            'dedicated_support': "Assign dedicated account manager for personalized support and relationship building.",
            'feature_adoption': "Promote feature adoption through targeted training and demonstration of value.",
            'contract_extension': "Offer contract extension incentives with exclusive benefits and price protection.",
            'payment_support': "Implement flexible payment options and assistance programs to improve payment consistency.",
            'value_justification': "Demonstrate value through ROI analysis and premium feature showcase.",
            're_engagement': "Launch re-engagement campaign with personalized offers and exclusive content.",
            'cart_recovery': "Implement cart abandonment recovery with targeted follow-up campaigns.",
            'loyalty_program': "Enroll in loyalty program with early rewards and member-exclusive benefits.",
            'usage_boost': "Increase service utilization through usage-based incentives and promotional offers.",
            'service_recovery': "Execute immediate service recovery with issue resolution and compensation.",
            'monetization': "Implement monetization strategies with freemium upgrades and promotional offers.",
            'session_improvement': "Improve session quality through enhanced user experience and engaging content.",
            'tier_upgrade': "Encourage tier upgrade through value demonstration and exclusive benefits.",
            'executive_intervention': "Escalate to executive level for immediate intervention and relationship recovery."
        }
        
        return advice_templates.get(advice_type, "Implement targeted retention strategy based on customer profile.")
    
    def update_model(self, new_record: Dict):
        """
        Update the model with new advice outcome data.
        
        Args:
            new_record: New advice outcome record
        """
        # This is a simplified update - in production, you'd want incremental learning
        # For now, we'll retrain periodically rather than online learning
        
        # Store the record for batch retraining
        history_file = f"{self.data_dir}/history/advice_history.json"
        
        if os.path.exists(history_file):
            try:
                with open(history_file, 'r') as f:
                    history = json.load(f)
            except:
                history = []
        else:
            history = []
        
        history.append(new_record)
        
        # Save updated history
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=2)
        
        # Retrain model if we have enough new data
        if len(history) % 10 == 0:  # Retrain every 10 new records
            self.train_model(history)
    
    def get_model_performance(self) -> Dict[str, Any]:
        """
        Get model performance metrics.
        
        Returns:
            Dictionary with performance metrics
        """
        if self.model is None:
            return {"error": "No model available"}
        
        # Load recent history for evaluation
        history_file = f"{self.data_dir}/history/advice_history.json"
        
        if not os.path.exists(history_file):
            return {"error": "No history data available"}
        
        try:
            with open(history_file, 'r') as f:
                history = json.load(f)
        except:
            return {"error": "Could not load history data"}
        
        if len(history) < 10:
            return {"error": "Insufficient data for evaluation"}
        
        # Prepare evaluation data
        X, y = self._prepare_training_data(history)
        
        if len(X) == 0:
            return {"error": "No valid evaluation data"}
        
        # Evaluate model
        y_pred = self.model.predict(X)
        accuracy = accuracy_score(y, y_pred)
        
        # Get feature importance
        feature_importance = dict(zip(self.feature_columns, self.model.feature_importances_))
        
        return {
            "accuracy": accuracy,
            "total_samples": len(X),
            "feature_importance": feature_importance,
            "advice_types_learned": list(self.advice_types),
            "model_timestamp": datetime.now().isoformat()
        }
    
    def export_model(self, filepath: str):
        """
        Export the trained model to a file.
        
        Args:
            filepath: Path to export file
        """
        if self.model is not None:
            model_data = {
                'model': self.model,
                'feature_columns': self.feature_columns,
                'advice_types': list(self.advice_types),
                'project_type': self.project_type,
                'timestamp': datetime.now().isoformat()
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
    
    def import_model(self, filepath: str):
        """
        Import a trained model from a file.
        
        Args:
            filepath: Path to import file
        """
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
                
            self.model = model_data['model']
            self.feature_columns = model_data['feature_columns']
            self.advice_types = set(model_data['advice_types'])
            
            # Save to default location
            self._save_model()
            
        except Exception as e:
            print(f"Error importing model: {e}")
    
    def get_advice_effectiveness_by_type(self) -> Dict[str, float]:
        """
        Get effectiveness rates for different advice types.
        
        Returns:
            Dictionary mapping advice types to effectiveness rates
        """
        if self.model is None:
            return {}
        
        # Load history
        history_file = f"{self.data_dir}/history/advice_history.json"
        
        if not os.path.exists(history_file):
            return {}
        
        try:
            with open(history_file, 'r') as f:
                history = json.load(f)
        except:
            return {}
        
        # Calculate effectiveness by advice type
        advice_effectiveness = {}
        
        for record in history:
            if 'advice_given' not in record or 'churn_occurred' not in record:
                continue
            
            for advice in record['advice_given']:
                advice_type = advice.get('type', 'unknown')
                
                if advice_type not in advice_effectiveness:
                    advice_effectiveness[advice_type] = {'total': 0, 'successful': 0}
                
                advice_effectiveness[advice_type]['total'] += 1
                if not record['churn_occurred']:
                    advice_effectiveness[advice_type]['successful'] += 1
        
        # Calculate effectiveness rates
        effectiveness_rates = {}
        for advice_type, stats in advice_effectiveness.items():
            if stats['total'] > 0:
                effectiveness_rates[advice_type] = stats['successful'] / stats['total']
        
        return effectiveness_rates
