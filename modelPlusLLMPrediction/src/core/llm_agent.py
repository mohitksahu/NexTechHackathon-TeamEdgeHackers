#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TinyLlama LLM Agent for cybersecurity threat analysis
"""
import os
import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import yaml
from typing import Dict, Any

logger = logging.getLogger(__name__)

class LLMAgent:
    """LLM Agent optimized for TinyLlama 1.1B Chat"""
    
    def __init__(self, config_path: str = "configs/llm_config.yaml"):
        self.config = self._load_config(config_path)
        self.model_name = self.config.get('model_name', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0')
        self.mode = self.config.get('mode', 'local')
        
        self.tokenizer = None
        self.model = None
        self.device = None
        
        if self.mode == 'local':
            self._setup_local_model()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load LLM configuration"""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Failed to load config: {e}")
            return {
                'model_name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
                'mode': 'local',
                'quantization': '4bit',
                'generation': {
                    'max_new_tokens': 256,
                    'temperature': 0.7,
                    'do_sample': True,
                    'top_p': 0.9,
                    'repetition_penalty': 1.1
                }
            }
    
    def _setup_local_model(self):
        """Setup TinyLlama model locally"""
        try:
            logger.info(f"Setting up TinyLlama model: {self.model_name}")
            
            # Device setup
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {self.device}")
            
            # Quantization config for memory efficiency
            quantization_config = None
            if self.config.get('quantization') == '4bit' and self.device == "cuda":
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                logger.info("Using 4-bit quantization for TinyLlama")
            
            # Load tokenizer
            logger.info("Loading TinyLlama tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Ensure pad token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            logger.info("Loading TinyLlama model...")
            model_kwargs = {
                "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
                "trust_remote_code": True
            }
            
            if quantization_config:
                model_kwargs["quantization_config"] = quantization_config
                model_kwargs["device_map"] = "auto"
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            
            if not quantization_config:
                self.model = self.model.to(self.device)
            
            logger.info("✅ TinyLlama model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to setup TinyLlama model: {e}")
            logger.info("Falling back to mock mode")
            self.mode = 'mock'
    
    def format_tinyllama_prompt(self, context: Dict[str, Any]) -> str:
        """Format prompt specifically for TinyLlama Chat"""
        
        system_prompt = """You are a military cybersecurity expert analyzing network security threats. 
Provide clear, actionable security analysis. Be concise and decisive."""
        
        # Extract context information
        event = context.get('event', {})
        ml_analysis = context.get('ml_analysis', {})
        policy_rec = context.get('policy_recommendation', {})
        
        # Build user prompt for TinyLlama
        user_prompt = f"""Analyze this network security event:

EVENT: {event.get('event_id', 'Unknown')}
SOURCE: {event.get('src_ip', 'Unknown')}
TARGET: {event.get('dst_ip', 'Unknown')}
TIME: {event.get('timestamp', 'Unknown')}

ML ANALYSIS:
- Classification: {ml_analysis.get('random_forest', {}).get('label', 'N/A')}
- Confidence: {ml_analysis.get('random_forest', {}).get('confidence', 'N/A')}
- Anomaly: {ml_analysis.get('autoencoder', {}).get('anomaly_score', 'N/A')}

POLICY: {policy_rec.get('action', 'No recommendation')}

Provide:
1. THREAT LEVEL (Critical/High/Medium/Low)
2. ACTION (block/quarantine/monitor/investigate)
3. REASON (brief explanation)
4. PREVENTION (key strategies)"""

        # Create TinyLlama chat messages
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Apply TinyLlama chat template
        if self.tokenizer:
            try:
                return self.tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True
                )
            except:
                # Fallback format for TinyLlama
                return f"<|system|>\n{system_prompt}</s>\n<|user|>\n{user_prompt}</s>\n<|assistant|>\n"
        else:
            # If no tokenizer, use simple format
            return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"
    
    def reason(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """Main reasoning method called by DecisionMaker - wrapper for analyze_threat"""
        return self.analyze_threat(event)
    
    def analyze_threat(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze threat using TinyLlama model"""
        
        if self.mode == 'mock' or not self.model:
            return self._mock_analysis(context)
        
        try:
            # Format prompt for TinyLlama
            formatted_prompt = self.format_tinyllama_prompt(context)
            
            # Tokenize
            inputs = self.tokenizer(
                formatted_prompt, 
                return_tensors="pt", 
                padding=True,
                truncation=True,
                max_length=self.config.get('context_window', 2048)
            )
            
            # Move to device
            if self.device == "cuda":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate response
            generation_config = self.config.get('generation', {})
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=generation_config.get('max_new_tokens', 256),
                    temperature=generation_config.get('temperature', 0.7),
                    do_sample=generation_config.get('do_sample', True),
                    top_p=generation_config.get('top_p', 0.9),
                    repetition_penalty=generation_config.get('repetition_penalty', 1.1),
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=generation_config.get('use_cache', True)
                )
            
            # Decode response
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract TinyLlama assistant response
            if "<|assistant|>" in full_response:
                assistant_response = full_response.split("<|assistant|>")[-1].strip()
            elif "assistant" in full_response:
                assistant_response = full_response.split("assistant")[-1].strip()
            else:
                assistant_response = full_response[len(formatted_prompt):].strip()
            
            # Parse the TinyLlama response
            parsed_response = self._parse_tinyllama_response(assistant_response)
            
            logger.info("✅ TinyLlama analysis completed")
            return parsed_response
            
        except Exception as e:
            logger.error(f"TinyLlama analysis failed: {e}")
            return self._mock_analysis(context)
    
    def _parse_tinyllama_response(self, response: str) -> Dict[str, Any]:
        """Parse structured response from TinyLlama"""
        
        # Default values
        result = {
            "action": "investigate",
            "reasoning": response,
            "confidence": 0.7,
            "threat_level": "medium",
            "prevention_strategies": []
        }
        
        response_lower = response.lower()
        
        # Extract action
        if "block" in response_lower:
            result["action"] = "block"
        elif "quarantine" in response_lower:
            result["action"] = "quarantine"
        elif "escalate" in response_lower:
            result["action"] = "escalate"
        elif "monitor" in response_lower:
            result["action"] = "monitor"
        
        # Extract threat level
        if "critical" in response_lower:
            result["threat_level"] = "critical"
            result["confidence"] = 0.95
        elif "high" in response_lower:
            result["threat_level"] = "high"
            result["confidence"] = 0.85
        elif "low" in response_lower:
            result["threat_level"] = "low"
            result["confidence"] = 0.6
        else:
            result["threat_level"] = "medium"
            result["confidence"] = 0.75
        
        # Extract prevention strategies
        prevention_keywords = [
            "firewall", "intrusion detection", "network segmentation",
            "access control", "monitoring", "threat intelligence", 
            "incident response", "security training", "patch management",
            "authentication", "encryption"
        ]
        
        result["prevention_strategies"] = [
            keyword for keyword in prevention_keywords 
            if keyword in response_lower
        ]
        
        # Add default strategies if none found
        if not result["prevention_strategies"]:
            result["prevention_strategies"] = ["enhanced_monitoring", "security_audit", "access_review"]
        
        return result
    
    def _mock_analysis(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Mock analysis for fallback"""
        logger.info("Using mock TinyLlama analysis")
        
        event = context.get('event', {})
        ml_analysis = context.get('ml_analysis', {})
        
        # Determine action based on ML confidence
        rf_data = ml_analysis.get('random_forest', {})
        rf_confidence = rf_data.get('confidence', 0.5)
        
        if rf_confidence > 0.8:
            action = "block"
            reasoning = "TinyLlama Analysis: High-confidence malicious classification requires immediate blocking"
            threat_level = "high"
        elif rf_confidence > 0.6:
            action = "quarantine"
            reasoning = "TinyLlama Analysis: Medium-confidence threat requires isolation and investigation"
            threat_level = "medium"
        else:
            action = "investigate"
            reasoning = "TinyLlama Analysis: Ambiguous signals require detailed human investigation"
            threat_level = "low"
        
        return {
            "action": action,
            "reasoning": reasoning,
            "confidence": rf_confidence,
            "threat_level": threat_level,
            "prevention_strategies": ["network_segmentation", "enhanced_monitoring", "threat_intelligence"]
        }
