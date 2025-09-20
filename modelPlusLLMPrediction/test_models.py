#!/usr/bin/env python3
"""
Model Testing Script for MIL SHIELD
Test different LLM models easily
"""
import json
import sys
import os
import yaml
import argparse

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from core.preprocessor import Preprocessor
from core.policy_engine import PolicyEngine
from core.llm_agent import LLMAgent
from core.decision_maker import DecisionMaker

def update_config(model_name, quantization="q4_0", context_window=4096):
    """Update the LLM config file with a new model"""
    config_path = "configs/llm_config.yaml"
    
    config = {
        "mode": "local",
        "model_name": model_name,
        "quantization": quantization,
        "local_runtime": "transformers",
        "context_window": context_window
    }
    
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"✅ Updated config to use: {model_name}")

def test_model(model_name, quantization="q4_0"):
    """Test a specific model with sample data"""
    print(f"\n🔬 Testing Model: {model_name}")
    print("=" * 60)
    
    # Update config
    update_config(model_name, quantization)
    
    # Test event that should trigger LLM reasoning
    test_event = {
        "event_id": "test_llm",
        "timestamp": "2025-09-20T12:00:00Z",
        "src_ip": "172.16.1.100",
        "dst_ip": "8.8.8.8",
        "rf": {"label": "suspicious", "confidence": 0.55},
        "ae": {"anomaly_score": 0.35},
        "event_history": [{"event": "port_scan", "count": 3}],
        "meta": {}
    }
    
    try:
        # Initialize components
        preprocessor = Preprocessor()
        policy_engine = PolicyEngine(config_path="configs/thresholds.yaml")
        llm_agent = LLMAgent(config_path="configs/llm_config.yaml")
        decision_maker = DecisionMaker(policy_engine=policy_engine, llm_agent=llm_agent)
        
        print(f"🤖 LLM Mode: {llm_agent.mode}")
        print(f"📊 Model: {llm_agent.model_name}")
        print()
        
        # Process event
        normalized_event = preprocessor.normalize(test_event)
        decision = decision_maker.decide(normalized_event)
        
        print("📋 Test Results:")
        print(f"  Action: {decision['action']}")
        print(f"  Target: {decision['target']}")
        print(f"  Reason: {decision['reason']}")
        print()
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing model: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Test different LLM models for MIL SHIELD")
    parser.add_argument("--model", type=str, help="Specific model to test")
    parser.add_argument("--all", action="store_true", help="Test all available models")
    parser.add_argument("--list", action="store_true", help="List available models")
    
    args = parser.parse_args()
    
    # Available models (in order of recommendation)
    models = {
        "llama3.1": {
            "name": "meta-llama/Meta-Llama-3.1-8B-Instruct",
            "quantization": "q4_0",
            "description": "🌟 Best quality - Official Llama 3.1 (requires HF auth)"
        },
        "zephyr": {
            "name": "HuggingFaceH4/zephyr-7b-beta",
            "quantization": "q4_0", 
            "description": "⭐ Excellent - Instruction-tuned model (no auth)"
        },
        "mistral": {
            "name": "mistralai/Mistral-7B-Instruct-v0.1",
            "quantization": "q4_0",
            "description": "⭐ Very good - Mistral instruction model"
        },
        "dialogpt": {
            "name": "microsoft/DialoGPT-medium",
            "quantization": None,
            "description": "💡 Lightweight - Good for testing (fast)"
        },
        "distilgpt2": {
            "name": "distilgpt2",
            "quantization": None,
            "description": "🚀 Very light - Minimal resource usage"
        }
    }
    
    if args.list:
        print("🤖 Available Models:")
        print("=" * 50)
        for key, model in models.items():
            print(f"{key:12} - {model['description']}")
            print(f"{'':12}   {model['name']}")
            print()
        return
    
    print("🛡️  MIL SHIELD Model Testing")
    print("=" * 50)
    
    if args.model:
        if args.model in models:
            model_info = models[args.model]
            test_model(model_info["name"], model_info["quantization"])
        else:
            print(f"❌ Unknown model: {args.model}")
            print("Use --list to see available models")
    
    elif args.all:
        print("🔄 Testing all models...")
        for key, model_info in models.items():
            success = test_model(model_info["name"], model_info["quantization"])
            if not success:
                print(f"⚠️  Skipping remaining tests due to error")
                break
            print("⏳ Waiting 3 seconds before next test...")
            import time
            time.sleep(3)
    
    else:
        print("🎯 Quick test with DialoGPT (fast model)")
        model_info = models["dialogpt"]
        test_model(model_info["name"], model_info["quantization"])
        print()
        print("💡 Usage:")
        print("  python test_models.py --model llama3.1    # Test Llama 3.1")
        print("  python test_models.py --model zephyr      # Test Zephyr")
        print("  python test_models.py --all               # Test all models")
        print("  python test_models.py --list              # List all models")

if __name__ == "__main__":
    main()