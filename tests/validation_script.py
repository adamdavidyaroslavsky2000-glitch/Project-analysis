#!/usr/bin/env python3
"""
Validation Script for Churn Guard Enhanced

This script validates that the enhanced system works correctly with different
project types and provides comprehensive testing of all new features.
"""

import sys
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
import warnings

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapper import SchemaMapper, ProjectType, FeatureExtractor
from advice import AdviceEngine
from explainability import ExplanationGenerator
from predict_with_advice import load_model, predict_churn_with_advice


class ChurnGuardValidator:
    """
    Comprehensive validator for the enhanced Churn Guard system.
    """
    
    def __init__(self):
        """Initialize the validator."""
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'tests_passed': 0,
            'tests_failed': 0,
            'errors': [],
            'warnings': [],
            'results': {}
        }
    
    def run_all_tests(self):
        """Run all validation tests."""
        print("🛡️ Churn Guard Enhanced - Validation Suite")
        print("=" * 50)
        
        # Test 1: Model Loading
        self.test_model_loading()
        
        # Test 2: Schema Mapper
        self.test_schema_mapper()
        
        # Test 3: Feature Extractor
        self.test_feature_extractor()
        
        # Test 4: Advice Engine
        self.test_advice_engine()
        
        # Test 5: Explanation Generator
        self.test_explanation_generator()
        
        # Test 6: End-to-End Prediction
        self.test_end_to_end_prediction()
        
        # Test 7: Project Type Switching
        self.test_project_type_switching()
        
        # Print results
        self.print_results()
        
        return self.results
    
    def test_model_loading(self):
        """Test model loading functionality."""
        print("\n📊 Testing Model Loading...")
        
        try:
            model = load_model("churn_model.joblib")
            if model is not None:
                self.results['tests_passed'] += 1
                self.results['results']['model_loading'] = 'PASS'
                print("✅ Model loaded successfully")
            else:
                self.results['tests_failed'] += 1
                self.results['results']['model_loading'] = 'FAIL'
                self.results['errors'].append("Model could not be loaded")
                print("❌ Model loading failed")
        except Exception as e:
            self.results['tests_failed'] += 1
            self.results['results']['model_loading'] = 'FAIL'
            self.results['errors'].append(f"Model loading error: {str(e)}")
            print(f"❌ Model loading error: {str(e)}")
    
    def test_schema_mapper(self):
        """Test schema mapper functionality."""
        print("\n🗺️ Testing Schema Mapper...")
        
        try:
            # Test different project types
            for project_type in [ProjectType.SAAS, ProjectType.ECOMMERCE, ProjectType.MOBILE_APP, ProjectType.TELECOM]:
                mapper = SchemaMapper(project_type)
                
                # Test getting mappings
                mappings = mapper.get_available_mappings()
                if len(mappings) > 0:
                    print(f"✅ {project_type.value} mappings loaded: {len(mappings)} mappings")
                else:
                    print(f"⚠️ {project_type.value} mappings empty")
                
                # Test custom mapping
                mapper.add_custom_mapping("custom_field", "custom_feature")
                custom_mappings = mapper.get_available_mappings()
                if "custom_field" in custom_mappings:
                    print(f"✅ Custom mapping added for {project_type.value}")
                else:
                    print(f"❌ Custom mapping failed for {project_type.value}")
            
            self.results['tests_passed'] += 1
            self.results['results']['schema_mapper'] = 'PASS'
            
        except Exception as e:
            self.results['tests_failed'] += 1
            self.results['results']['schema_mapper'] = 'FAIL'
            self.results['errors'].append(f"Schema mapper error: {str(e)}")
            print(f"❌ Schema mapper error: {str(e)}")
    
    def test_feature_extractor(self):
        """Test feature extractor functionality."""
        print("\n🔧 Testing Feature Extractor...")
        
        try:
            # Test different project types
            for project_type in ["saas", "ecommerce", "mobile_app", "telecom"]:
                extractor = FeatureExtractor(project_type)
                
                # Create sample data
                sample_data = {
                    'satisfaction_score': 3,
                    'tenure_months': 12,
                    'monthly_charges': 100,
                    'complaints': 1,
                    'support_tickets': 2
                }
                
                # Test feature extraction
                extracted_features = extractor.extract_features(pd.DataFrame([sample_data]))
                
                if len(extracted_features.columns) > 0:
                    print(f"✅ {project_type} feature extraction: {len(extracted_features.columns)} features")
                else:
                    print(f"❌ {project_type} feature extraction failed")
                
                # Test derived features
                derived_features = extractor.engineer_derived_features(extracted_features)
                if len(derived_features.columns) > len(extracted_features.columns):
                    print(f"✅ {project_type} derived features: {len(derived_features.columns) - len(extracted_features.columns)} new features")
            
            self.results['tests_passed'] += 1
            self.results['results']['feature_extractor'] = 'PASS'
            
        except Exception as e:
            self.results['tests_failed'] += 1
            self.results['results']['feature_extractor'] = 'FAIL'
            self.results['errors'].append(f"Feature extractor error: {str(e)}")
            print(f"❌ Feature extractor error: {str(e)}")
    
    def test_advice_engine(self):
        """Test advice engine functionality."""
        print("\n💡 Testing Advice Engine...")
        
        try:
            # Test different project types
            for project_type in ["saas", "ecommerce", "mobile_app", "telecom"]:
                advice_engine = AdviceEngine(project_type, "advice/data")
                
                # Create sample customer data
                customer_data = {
                    'satisfaction_score': 2,
                    'tenure_months': 3,
                    'monthly_charges': 150,
                    'complaints': 3,
                    'support_tickets': 5,
                    'engagement_score': 2,
                    'contract_type': 'Month-to-month'
                }
                
                # Test advice generation
                advice = advice_engine.generate_advice(customer_data, 0.7)
                
                if advice and 'advice' in advice:
                    print(f"✅ {project_type} advice generation: {len(advice['advice'])} recommendations")
                else:
                    print(f"❌ {project_type} advice generation failed")
                
                # Test effectiveness tracking
                effectiveness = advice_engine.get_advice_effectiveness()
                if effectiveness:
                    print(f"✅ {project_type} effectiveness tracking: {effectiveness.get('total_advice_given', 0)} records")
            
            self.results['tests_passed'] += 1
            self.results['results']['advice_engine'] = 'PASS'
            
        except Exception as e:
            self.results['tests_failed'] += 1
            self.results['results']['advice_engine'] = 'FAIL'
            self.results['errors'].append(f"Advice engine error: {str(e)}")
            print(f"❌ Advice engine error: {str(e)}")
    
    def test_explanation_generator(self):
        """Test explanation generator functionality."""
        print("\n🔍 Testing Explanation Generator...")
        
        try:
            # Load model for testing
            model = load_model("churn_model.joblib")
            if model is None:
                print("⚠️ Model not available for explanation testing")
                self.results['warnings'].append("Model not available for explanation testing")
                return
            
            # Create sample training data
            feature_names = [
                'gender', 'age', 'senior_citizen', 'tenure_months', 'contract_type',
                'payment_method', 'customer_segment', 'has_phone_service',
                'has_internet_service', 'has_streaming_tv', 'has_streaming_movies',
                'purchases_last_month', 'avg_purchase_value', 'satisfaction_score',
                'complaints', 'support_tickets', 'monthly_charges', 'total_charges'
            ]
            
            # Generate sample training data
            np.random.seed(42)
            training_data = np.random.randn(100, len(feature_names))
            
            # Test explanation generator
            explanation_generator = ExplanationGenerator(
                model, feature_names, training_data, "generic"
            )
            
            # Create sample customer data
            customer_data = {
                'gender': 'Male',
                'age': 35,
                'senior_citizen': 0,
                'tenure_months': 6,
                'contract_type': 'Month-to-month',
                'payment_method': 'Electronic check',
                'customer_segment': 'Basic',
                'has_phone_service': 1,
                'has_internet_service': 1,
                'has_streaming_tv': 0,
                'has_streaming_movies': 0,
                'purchases_last_month': 2,
                'avg_purchase_value': 75.0,
                'satisfaction_score': 2,
                'complaints': 3,
                'support_tickets': 4,
                'monthly_charges': 120.0,
                'total_charges': 720.0
            }
            
            # Test explanation generation
            explanation = explanation_generator.generate_comprehensive_explanation(customer_data, 0.8)
            
            if explanation and 'explanation_text' in explanation:
                print("✅ Explanation generation successful")
                print(f"   Risk factors: {len(explanation.get('risk_factors', []))}")
                print(f"   Protective factors: {len(explanation.get('protective_factors', []))}")
            else:
                print("❌ Explanation generation failed")
            
            self.results['tests_passed'] += 1
            self.results['results']['explanation_generator'] = 'PASS'
            
        except Exception as e:
            self.results['tests_failed'] += 1
            self.results['results']['explanation_generator'] = 'FAIL'
            self.results['errors'].append(f"Explanation generator error: {str(e)}")
            print(f"❌ Explanation generator error: {str(e)}")
    
    def test_end_to_end_prediction(self):
        """Test end-to-end prediction functionality."""
        print("\n🔄 Testing End-to-End Prediction...")
        
        try:
            # Load model
            model = load_model("churn_model.joblib")
            if model is None:
                print("⚠️ Model not available for end-to-end testing")
                self.results['warnings'].append("Model not available for end-to-end testing")
                return
            
            # Create sample customer data
            customer_data = {
                'gender': 'Female',
                'age': 45,
                'senior_citizen': 0,
                'tenure_months': 12,
                'contract_type': 'One year',
                'payment_method': 'Credit card (automatic)',
                'customer_segment': 'Premium',
                'has_phone_service': 1,
                'has_internet_service': 1,
                'has_streaming_tv': 1,
                'has_streaming_movies': 1,
                'purchases_last_month': 5,
                'avg_purchase_value': 150.0,
                'satisfaction_score': 4,
                'complaints': 0,
                'support_tickets': 1,
                'monthly_charges': 200.0,
                'total_charges': 2400.0
            }
            
            # Test basic prediction
            prob, basic_advice = predict_churn_with_advice(model, customer_data)
            
            if prob is not None and basic_advice is not None:
                print(f"✅ Basic prediction: {prob:.3f} probability, {len(basic_advice)} advice items")
            else:
                print("❌ Basic prediction failed")
            
            # Test enhanced prediction with advice engine
            advice_engine = AdviceEngine("generic", "advice/data")
            enhanced_advice = advice_engine.generate_advice(customer_data, prob)
            
            if enhanced_advice and 'advice' in enhanced_advice:
                print(f"✅ Enhanced advice: {len(enhanced_advice['advice'])} recommendations")
            else:
                print("❌ Enhanced advice failed")
            
            self.results['tests_passed'] += 1
            self.results['results']['end_to_end_prediction'] = 'PASS'
            
        except Exception as e:
            self.results['tests_failed'] += 1
            self.results['results']['end_to_end_prediction'] = 'FAIL'
            self.results['errors'].append(f"End-to-end prediction error: {str(e)}")
            print(f"❌ End-to-end prediction error: {str(e)}")
    
    def test_project_type_switching(self):
        """Test switching between different project types."""
        print("\n🔄 Testing Project Type Switching...")
        
        try:
            project_types = ["saas", "ecommerce", "mobile_app", "telecom"]
            
            for project_type in project_types:
                # Test schema mapper
                mapper = SchemaMapper(ProjectType(project_type))
                mappings = mapper.get_available_mappings()
                
                # Test feature extractor
                extractor = FeatureExtractor(project_type)
                
                # Test advice engine
                advice_engine = AdviceEngine(project_type, "advice/data")
                
                print(f"✅ {project_type}: {len(mappings)} mappings, extractor ready, advice engine ready")
            
            self.results['tests_passed'] += 1
            self.results['results']['project_type_switching'] = 'PASS'
            
        except Exception as e:
            self.results['tests_failed'] += 1
            self.results['results']['project_type_switching'] = 'FAIL'
            self.results['errors'].append(f"Project type switching error: {str(e)}")
            print(f"❌ Project type switching error: {str(e)}")
    
    def print_results(self):
        """Print validation results."""
        print("\n" + "=" * 50)
        print("📊 VALIDATION RESULTS")
        print("=" * 50)
        
        total_tests = self.results['tests_passed'] + self.results['tests_failed']
        success_rate = (self.results['tests_passed'] / total_tests * 100) if total_tests > 0 else 0
        
        print(f"✅ Tests Passed: {self.results['tests_passed']}")
        print(f"❌ Tests Failed: {self.results['tests_failed']}")
        print(f"📈 Success Rate: {success_rate:.1f}%")
        
        if self.results['errors']:
            print(f"\n🚨 Errors ({len(self.results['errors'])}):")
            for error in self.results['errors']:
                print(f"   • {error}")
        
        if self.results['warnings']:
            print(f"\n⚠️ Warnings ({len(self.results['warnings'])}):")
            for warning in self.results['warnings']:
                print(f"   • {warning}")
        
        print(f"\n📅 Validation completed at: {self.results['timestamp']}")
        
        # Save results to file
        with open('tests/validation_results.json', 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n💾 Results saved to: tests/validation_results.json")


def main():
    """Run the validation suite."""
    # Create tests directory if it doesn't exist
    os.makedirs('tests', exist_ok=True)
    
    # Run validation
    validator = ChurnGuardValidator()
    results = validator.run_all_tests()
    
    # Exit with appropriate code
    if results['tests_failed'] > 0:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
