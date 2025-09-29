"""
Advice Engine Module for Churn Guard

This module provides a hybrid advice system combining rule-based recommendations
with ML-based learning from project history to provide tailored churn prevention advice.
"""

from .advice_engine import AdviceEngine, ProjectType
from .rule_engine import RuleEngine
from .ml_advisor import MLAdvisor

__all__ = ['AdviceEngine', 'ProjectType', 'RuleEngine', 'MLAdvisor']
