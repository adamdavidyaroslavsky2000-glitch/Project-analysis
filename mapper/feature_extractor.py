"""
Feature Extractor for Churn Guard

Extracts and engineers features from raw data for churn prediction.
Supports different project types with specialized feature engineering.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
from datetime import datetime, timedelta
import warnings


class FeatureExtractor:
    """
    Extracts and engineers features from customer data.
    
    Supports different project types with specialized feature engineering
    for SaaS, e-commerce, mobile apps, and telecom data.
    """
    
    def __init__(self, project_type: str = "generic"):
        """
        Initialize feature extractor.
        
        Args:
            project_type: Type of project (saas, ecommerce, mobile_app, telecom)
        """
        self.project_type = project_type.lower()
    
    def extract_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract basic features common to all project types.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with basic features
        """
        features_df = df.copy()
        
        # Convert dates if present
        date_columns = ['signup_date', 'last_activity', 'registration_date', 'install_date']
        for col in date_columns:
            if col in features_df.columns:
                features_df[col] = pd.to_datetime(features_df[col], errors='coerce')
        
        # Calculate tenure if possible
        if 'signup_date' in features_df.columns:
            current_date = datetime.now()
            features_df['tenure_months'] = (
                (current_date - features_df['signup_date']).dt.days / 30.5
            ).fillna(0)
        elif 'registration_date' in features_df.columns:
            current_date = datetime.now()
            features_df['tenure_months'] = (
                (current_date - features_df['registration_date']).dt.days / 30.5
            ).fillna(0)
        elif 'install_date' in features_df.columns:
            current_date = datetime.now()
            features_df['tenure_months'] = (
                (current_date - features_df['install_date']).dt.days / 30.5
            ).fillna(0)
        
        # Calculate age if birth_date is available
        if 'birth_date' in features_df.columns:
            current_date = datetime.now()
            features_df['age'] = (
                (current_date - pd.to_datetime(features_df['birth_date'], errors='coerce')).dt.days / 365.25
            ).fillna(30)  # Default age
        elif 'age' not in features_df.columns:
            features_df['age'] = 30  # Default age
        
        # Senior citizen flag
        features_df['senior_citizen'] = (features_df['age'] >= 65).astype(int)
        
        # Gender encoding
        if 'gender' in features_df.columns:
            features_df['gender'] = features_df['gender'].map({
                'Male': 'Male', 'M': 'Male', 'male': 'Male',
                'Female': 'Female', 'F': 'Female', 'female': 'Female'
            }).fillna('Male')
        else:
            features_df['gender'] = 'Male'
        
        return features_df
    
    def extract_saas_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract SaaS-specific features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with SaaS features
        """
        features_df = self.extract_basic_features(df)
        
        # Usage intensity (active seats, logins, API calls)
        if 'active_seats' in features_df.columns:
            features_df['usage_intensity'] = features_df['active_seats'].fillna(1)
        elif 'logins_30d' in features_df.columns:
            features_df['usage_intensity'] = features_df['logins_30d'].fillna(0)
        elif 'api_calls' in features_df.columns:
            features_df['usage_intensity'] = features_df['api_calls'].fillna(0)
        else:
            features_df['usage_intensity'] = 1
        
        # Engagement score
        if 'logins_30d' in features_df.columns:
            features_df['engagement_score'] = features_df['logins_30d'].fillna(0)
        elif 'feature_adoption' in features_df.columns:
            features_df['engagement_score'] = features_df['feature_adoption'].fillna(0)
        else:
            features_df['engagement_score'] = 3
        
        # Session time
        if 'session_duration' in features_df.columns:
            features_df['session_time'] = features_df['session_duration'].fillna(0)
        else:
            features_df['session_time'] = 30  # Default 30 minutes
        
        # Feature usage
        if 'feature_adoption' in features_df.columns:
            features_df['feature_usage'] = features_df['feature_adoption'].fillna(0)
        else:
            features_df['feature_usage'] = 0
        
        # Payment consistency
        if 'payment_frequency' in features_df.columns:
            features_df['payment_consistency'] = features_df['payment_frequency'].fillna(1)
        else:
            features_df['payment_consistency'] = 1
        
        # Contract type
        if 'plan_type' in features_df.columns:
            features_df['contract_type'] = features_df['plan_type'].map({
                'Basic': 'Month-to-month',
                'Standard': 'One year',
                'Premium': 'Two year',
                'Enterprise': 'Two year'
            }).fillna('Month-to-month')
        else:
            features_df['contract_type'] = 'Month-to-month'
        
        # Customer segment
        if 'plan_type' in features_df.columns:
            features_df['customer_segment'] = features_df['plan_type'].fillna('Basic')
        else:
            features_df['customer_segment'] = 'Basic'
        
        return features_df
    
    def extract_ecommerce_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract e-commerce specific features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with e-commerce features
        """
        features_df = self.extract_basic_features(df)
        
        # Purchase behavior
        if 'orders_30d' in features_df.columns:
            features_df['purchases_last_month'] = features_df['orders_30d'].fillna(0)
        else:
            features_df['purchases_last_month'] = 1
        
        if 'avg_order_value' in features_df.columns:
            features_df['avg_purchase_value'] = features_df['avg_order_value'].fillna(50)
        else:
            features_df['avg_purchase_value'] = 50
        
        # Engagement metrics
        if 'page_views' in features_df.columns:
            features_df['engagement_score'] = features_df['page_views'].fillna(10)
        elif 'time_on_site' in features_df.columns:
            features_df['engagement_score'] = features_df['time_on_site'].fillna(5)
        else:
            features_df['engagement_score'] = 5
        
        # Session time
        if 'time_on_site' in features_df.columns:
            features_df['session_time'] = features_df['time_on_site'].fillna(5)
        else:
            features_df['session_time'] = 5
        
        # Cart abandonment
        if 'cart_abandonment' in features_df.columns:
            features_df['cart_abandonment_rate'] = features_df['cart_abandonment'].fillna(0.3)
        else:
            features_df['cart_abandonment_rate'] = 0.3
        
        # Payment consistency
        if 'purchase_frequency' in features_df.columns:
            features_df['payment_consistency'] = features_df['purchase_frequency'].fillna(1)
        else:
            features_df['payment_consistency'] = 1
        
        # Customer tier
        if 'customer_tier' in features_df.columns:
            features_df['customer_segment'] = features_df['customer_tier'].fillna('Basic')
        else:
            features_df['customer_segment'] = 'Basic'
        
        # Contract type (subscription)
        if 'subscription_type' in features_df.columns:
            features_df['contract_type'] = features_df['subscription_type'].fillna('Month-to-month')
        else:
            features_df['contract_type'] = 'Month-to-month'
        
        return features_df
    
    def extract_mobile_app_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract mobile app specific features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with mobile app features
        """
        features_df = self.extract_basic_features(df)
        
        # Usage metrics
        if 'daily_active' in features_df.columns:
            features_df['engagement_score'] = features_df['daily_active'].fillna(0)
        elif 'session_count' in features_df.columns:
            features_df['engagement_score'] = features_df['session_count'].fillna(1)
        else:
            features_df['engagement_score'] = 1
        
        # Session time
        if 'session_duration' in features_df.columns:
            features_df['session_time'] = features_df['session_duration'].fillna(5)
        else:
            features_df['session_time'] = 5
        
        # Feature adoption
        if 'feature_usage' in features_df.columns:
            features_df['feature_usage'] = features_df['feature_usage'].fillna(0)
        else:
            features_df['feature_usage'] = 0
        
        # Purchase behavior
        if 'iap_purchases' in features_df.columns:
            features_df['purchases_last_month'] = features_df['iap_purchases'].fillna(0)
        else:
            features_df['purchases_last_month'] = 0
        
        if 'iap_value' in features_df.columns:
            features_df['avg_purchase_value'] = features_df['iap_value'].fillna(0)
        else:
            features_df['avg_purchase_value'] = 0
        
        # Subscription status
        if 'subscription_active' in features_df.columns:
            features_df['subscription_status'] = features_df['subscription_active'].fillna(0)
        else:
            features_df['subscription_status'] = 0
        
        # Payment consistency
        features_df['payment_consistency'] = 1  # Default for mobile apps
        
        # Contract type
        features_df['contract_type'] = 'Month-to-month'
        
        # Customer segment
        features_df['customer_segment'] = 'Basic'
        
        return features_df
    
    def extract_telecom_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract telecom specific features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with telecom features
        """
        features_df = self.extract_basic_features(df)
        
        # Usage intensity
        if 'data_usage' in features_df.columns:
            features_df['usage_intensity'] = features_df['data_usage'].fillna(0)
        elif 'call_minutes' in features_df.columns:
            features_df['usage_intensity'] = features_df['call_minutes'].fillna(0)
        else:
            features_df['usage_intensity'] = 0
        
        # Engagement score
        if 'call_minutes' in features_df.columns:
            features_df['engagement_score'] = features_df['call_minutes'].fillna(0)
        elif 'text_messages' in features_df.columns:
            features_df['engagement_score'] = features_df['text_messages'].fillna(0)
        else:
            features_df['engagement_score'] = 0
        
        # Session time (call duration)
        if 'call_minutes' in features_df.columns:
            features_df['session_time'] = features_df['call_minutes'].fillna(0)
        else:
            features_df['session_time'] = 0
        
        # Payment consistency
        if 'payment_history' in features_df.columns:
            features_df['payment_consistency'] = features_df['payment_history'].fillna(1)
        else:
            features_df['payment_consistency'] = 1
        
        # Contract type
        if 'contract_length' in features_df.columns:
            features_df['contract_type'] = features_df['contract_length'].fillna('Month-to-month')
        else:
            features_df['contract_type'] = 'Month-to-month'
        
        # Customer segment
        if 'plan_type' in features_df.columns:
            features_df['customer_segment'] = features_df['plan_type'].fillna('Basic')
        else:
            features_df['customer_segment'] = 'Basic'
        
        return features_df
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features based on project type.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with extracted features
        """
        if self.project_type == "saas":
            return self.extract_saas_features(df)
        elif self.project_type == "ecommerce":
            return self.extract_ecommerce_features(df)
        elif self.project_type == "mobile_app":
            return self.extract_mobile_app_features(df)
        elif self.project_type == "telecom":
            return self.extract_telecom_features(df)
        else:
            return self.extract_basic_features(df)
    
    def engineer_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer derived features from existing ones.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with derived features
        """
        features_df = df.copy()
        
        # Risk indicators
        if 'complaints' in features_df.columns and 'support_tickets' in features_df.columns:
            features_df['risk_score'] = (
                features_df['complaints'].fillna(0) + 
                features_df['support_tickets'].fillna(0)
            )
        
        # Value indicators
        if 'monthly_charges' in features_df.columns and 'tenure_months' in features_df.columns:
            features_df['customer_value'] = (
                features_df['monthly_charges'].fillna(0) * 
                features_df['tenure_months'].fillna(0)
            )
        
        # Engagement trends
        if 'engagement_score' in features_df.columns and 'tenure_months' in features_df.columns:
            features_df['engagement_trend'] = (
                features_df['engagement_score'].fillna(0) / 
                (features_df['tenure_months'].fillna(1) + 1)
            )
        
        # Payment risk
        if 'payment_consistency' in features_df.columns:
            features_df['payment_risk'] = (features_df['payment_consistency'] < 0.8).astype(int)
        
        return features_df
    
    def get_feature_importance_weights(self) -> Dict[str, float]:
        """
        Get feature importance weights for different project types.
        
        Returns:
            Dictionary of feature weights
        """
        weights = {
            'generic': {
                'satisfaction_score': 0.25,
                'complaints': 0.20,
                'monthly_charges': 0.15,
                'tenure_months': 0.15,
                'support_tickets': 0.10,
                'engagement_score': 0.10,
                'payment_consistency': 0.05
            },
            'saas': {
                'engagement_score': 0.30,
                'usage_intensity': 0.25,
                'satisfaction_score': 0.20,
                'feature_usage': 0.15,
                'payment_consistency': 0.10
            },
            'ecommerce': {
                'purchases_last_month': 0.25,
                'avg_purchase_value': 0.20,
                'engagement_score': 0.20,
                'satisfaction_score': 0.15,
                'cart_abandonment_rate': 0.10,
                'payment_consistency': 0.10
            },
            'mobile_app': {
                'engagement_score': 0.35,
                'session_time': 0.25,
                'feature_usage': 0.20,
                'satisfaction_score': 0.20
            },
            'telecom': {
                'usage_intensity': 0.30,
                'satisfaction_score': 0.25,
                'complaints': 0.20,
                'payment_consistency': 0.15,
                'support_tickets': 0.10
            }
        }
        
        return weights.get(self.project_type, weights['generic'])
