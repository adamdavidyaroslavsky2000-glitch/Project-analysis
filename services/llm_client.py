#!/usr/bin/env python3
"""
LLM Client for OpenAI API integration.
Analyzes project briefs and extracts structured context.
"""

import os
import json
import logging
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import requests

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ContextDraft:
    """Structured context extracted from project brief."""
    domain: str
    kpis: list
    competitor_seeds: list
    schema_hints: dict
    pricing_model: str
    region: str
    risk_factors: list
    target_segments: list
    notes: str

class LLMClient:
    """OpenAI API client for project brief analysis."""
    
    def __init__(self, api_key: Optional[str] = None, config_path: str = "config/config.yaml"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = "https://api.openai.com/v1/chat/completions"
        
        # Load model configuration
        self.model, self.temperature, self.max_tokens, self.timeout = self._load_config(config_path)
    
    def _load_config(self, config_path: str) -> Tuple[str, float, int, int]:
        """Load configuration from YAML file."""
        try:
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            openai_config = config.get('api', {}).get('openai', {})
            return (
                openai_config.get('model', 'gpt-5'),
                openai_config.get('temperature', 0.2),
                openai_config.get('max_tokens', 2000),
                openai_config.get('timeout', 30)
            )
        except Exception as e:
            logger.warning(f"Could not load config from {config_path}: {e}")
            return "gpt-5", 0.2, 2000, 30
        
    def _get_headers(self) -> Dict[str, str]:
        """Get API headers."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
    
    def _create_system_prompt(self) -> str:
        """Create system prompt for project analysis."""
        return """You are a product strategist and data scientist specializing in customer retention and churn prediction. 

Your task is to analyze project briefs and extract structured information for churn prediction model adaptation.

Extract the following information:
1. Domain (SaaS, E-commerce, Mobile App, Fintech, etc.)
2. Key Performance Indicators (KPIs) relevant to churn
3. Competitor seeds for market research
4. Schema hints for feature engineering
5. Pricing model and price band
6. Geographic region
7. Churn risk factors
8. Target customer segments
9. Additional context notes

Return a JSON object with this structure:
{
    "domain": "string",
    "kpis": ["list", "of", "kpis"],
    "competitor_seeds": ["competitor1", "competitor2"],
    "schema_hints": {
        "usage": ["feature1", "feature2"],
        "financial": ["revenue", "cost"],
        "support": ["tickets", "satisfaction"]
    },
    "pricing_model": "subscription|one-time|freemium|tiered",
    "region": "string",
    "risk_factors": ["factor1", "factor2"],
    "target_segments": ["segment1", "segment2"],
    "notes": "additional context"
}"""
    
    def _create_user_prompt(self, brief: str) -> str:
        """Create user prompt with project brief."""
        return f"""Please analyze this project brief and extract the structured information:

{brief}

Focus on:
- Identifying the business domain and model
- Extracting relevant KPIs for churn prediction
- Suggesting competitor names for market research
- Identifying data schema hints for feature engineering
- Determining pricing model and price band
- Identifying churn risk factors
- Understanding target customer segments

Return only the JSON object, no additional text."""
    
    def _mock_analysis(self, brief: str) -> ContextDraft:
        """Mock analysis for development/testing."""
        logger.info("Using mock GPT-5 analysis (no API key provided)")
        
        # Simple keyword-based analysis
        brief_lower = brief.lower()
        
        # Determine domain
        if any(word in brief_lower for word in ['saas', 'software', 'subscription']):
            domain = "SaaS"
        elif any(word in brief_lower for word in ['ecommerce', 'e-commerce', 'retail', 'shop']):
            domain = "E-commerce"
        elif any(word in brief_lower for word in ['mobile', 'app', 'ios', 'android']):
            domain = "Mobile App"
        elif any(word in brief_lower for word in ['fintech', 'finance', 'banking', 'payment']):
            domain = "Fintech"
        else:
            domain = "SaaS"  # Default
        
        # Extract KPIs
        kpis = ["Customer Churn Rate", "Monthly Recurring Revenue", "Customer Lifetime Value"]
        if "nrr" in brief_lower or "net revenue retention" in brief_lower:
            kpis.append("Net Revenue Retention")
        if "logo churn" in brief_lower:
            kpis.append("Logo Churn Rate")
        
        # Competitor seeds
        competitor_seeds = []
        if domain == "SaaS":
            competitor_seeds = ["gainsight", "churnzero", "mixpanel", "amplitude"]
        elif domain == "E-commerce":
            competitor_seeds = ["shopify", "magento", "woocommerce"]
        
        # Schema hints
        schema_hints = {
            "usage": ["logins_last_30d", "feature_adoption_rate", "session_duration"],
            "financial": ["monthly_charges", "total_charges", "revenue_per_user"],
            "support": ["support_tickets", "satisfaction_score", "response_time"]
        }
        
        # Pricing model
        if "subscription" in brief_lower or "monthly" in brief_lower:
            pricing_model = "subscription"
        elif "freemium" in brief_lower:
            pricing_model = "freemium"
        else:
            pricing_model = "subscription"
        
        # Risk factors
        risk_factors = ["Low engagement", "High support tickets", "Short tenure", "Price sensitivity"]
        
        # Target segments
        target_segments = ["Enterprise", "SMB", "Individual"]
        
        return ContextDraft(
            domain=domain,
            kpis=kpis,
            competitor_seeds=competitor_seeds,
            schema_hints=schema_hints,
            pricing_model=pricing_model,
            region="Global",
            risk_factors=risk_factors,
            target_segments=target_segments,
            notes="Mock analysis with GPT-5 - replace with actual API key for real GPT-5 analysis"
        )
    
    def analyze_project_brief(self, brief: str) -> ContextDraft:
        """
        Analyze project brief and extract structured context.
        
        Args:
            brief: Project brief text
            
        Returns:
            ContextDraft: Structured context information
        """
        if not self.api_key:
            return self._mock_analysis(brief)
        
        try:
            # Prepare request
            headers = self._get_headers()
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self._create_system_prompt()},
                    {"role": "user", "content": self._create_user_prompt(brief)}
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens
            }
            
            # Make API call
            logger.info(f"Calling OpenAI API with GPT-5 for project brief analysis")
            response = requests.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            # Parse response
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            
            # Extract JSON from response
            try:
                # Find JSON in response
                start_idx = content.find('{')
                end_idx = content.rfind('}') + 1
                json_str = content[start_idx:end_idx]
                
                context_data = json.loads(json_str)
                
                return ContextDraft(
                    domain=context_data.get("domain", "SaaS"),
                    kpis=context_data.get("kpis", []),
                    competitor_seeds=context_data.get("competitor_seeds", []),
                    schema_hints=context_data.get("schema_hints", {}),
                    pricing_model=context_data.get("pricing_model", "subscription"),
                    region=context_data.get("region", "Global"),
                    risk_factors=context_data.get("risk_factors", []),
                    target_segments=context_data.get("target_segments", []),
                    notes=context_data.get("notes", "")
                )
                
            except (json.JSONDecodeError, KeyError) as e:
                logger.error(f"Failed to parse LLM response: {e}")
                return self._mock_analysis(brief)
                
        except requests.RequestException as e:
            logger.error(f"API request failed: {e}")
            return self._mock_analysis(brief)
        except Exception as e:
            logger.error(f"Unexpected error in LLM analysis: {e}")
            return self._mock_analysis(brief)

def analyze_project_brief(brief: str) -> Dict[str, Any]:
    """
    Convenience function for project brief analysis.
    
    Args:
        brief: Project brief text
        
    Returns:
        Dict: Structured context information
    """
    client = LLMClient()
    context = client.analyze_project_brief(brief)
    
    return {
        "domain": context.domain,
        "kpis": context.kpis,
        "competitor_seeds": context.competitor_seeds,
        "schema_hints": context.schema_hints,
        "pricing_model": context.pricing_model,
        "region": context.region,
        "risk_factors": context.risk_factors,
        "target_segments": context.target_segments,
        "notes": context.notes
    }

if __name__ == "__main__":
    # Test the client
    test_brief = """
    We're a SaaS company building a customer analytics platform for e-commerce businesses.
    Our main competitors are Mixpanel and Amplitude. We use a subscription model with
    pricing from $29/month to $299/month. Our main KPIs are NRR and logo churn.
    We're seeing churn mainly from small businesses who find our product too complex.
    """
    
    result = analyze_project_brief(test_brief)
    print(json.dumps(result, indent=2))
