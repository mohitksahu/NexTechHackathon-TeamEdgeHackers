#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean up all LLM models and setup Llama 3.2 3B Instruct
"""
import os
import shutil
import sys
from pathlib import Path

def delete_all_llm_models():
    """Delete all existing LLM model files"""
    print("Cleaning up ALL existing LLM model files...")
    
    # Comprehensive cleanup paths
    cleanup_paths = [
        # Local models directory
        "./models/meta-llama_Meta-Llama-3.1-8B-Instruct",
        "./models/llm/",
        "./models/microsoft--DialoGPT-medium",
        "./models/microsoft--DialoGPT-large", 
        "./models/microsoft--DialoGPT-small",
        
        # HuggingFace cache - all models
        "~/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct",
        "~/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.2-3B-Instruct",
        "~/.cache/huggingface/hub/models--microsoft--DialoGPT-medium",
        "~/.cache/huggingface/hub/models--microsoft--DialoGPT-large",
        "~/.cache/huggingface/hub/models--microsoft--DialoGPT-small",
        "~/.cache/huggingface/transformers/",
        
        # Any other model directories
        "./downloaded_models/",
        "./llm_models/",
    ]
    
    total_freed = 0
    
    for path_str in cleanup_paths:
        path = Path(path_str).expanduser()
        if path.exists():
            try:
                # Calculate size before deletion
                if path.is_dir():
                    size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
                    shutil.rmtree(path)
                else:
                    size = path.stat().st_size
                    path.unlink()
                
                total_freed += size
                print(f"Deleted: {path} ({size / (1024**3):.2f} GB)")
            except Exception as e:
                print(f"Failed to delete {path}: {e}")
        else:
            print(f"Not found: {path}")
    
    # Clean any remaining model files
    try:
        models_dir = Path("./models")
        if models_dir.exists():
            for item in models_dir.iterdir():
                if item.is_dir() and any(x in item.name.lower() for x in ['llama', 'dialog', 'gpt', 'mistral', 'zephyr']):
                    size = sum(f.stat().st_size for f in item.rglob('*') if f.is_file())
                    shutil.rmtree(item)
                    total_freed += size
                    print(f"Deleted additional model: {item} ({size / (1024**3):.2f} GB)")
    except Exception as e:
        print(f"Additional cleanup warning: {e}")
    
    print(f"\nTotal space freed: {total_freed / (1024**3):.2f} GB")

def update_config_for_llama_3_2():
    """Update configuration to use Llama 3.2 3B Instruct"""
    print("Updating configuration for Llama 3.2 3B Instruct...")
    
    # Update LLM config
    config_content = """# LLM Configuration for MIL SHIELD - Llama 3.2 3B Instruct
model_name: meta-llama/Llama-3.2-3B-Instruct
mode: local
local_runtime: transformers
context_window: 2048
quantization: 4bit
device_map: auto
generation:
  max_new_tokens: 256
  temperature: 0.7
  do_sample: true
  top_p: 0.9
  repetition_penalty: 1.1
  pad_token_id: 128001
"""
    
    config_path = Path("configs/llm_config.yaml")
    config_path.parent.mkdir(exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        f.write(config_content)
    
    print(f"Updated config: {config_path}")

def setup_llama_3_2_model():
    """Setup Llama 3.2 3B Instruct model"""
    print("Setting up Llama 3.2 3B Instruct model...")
    
    setup_script = """#!/usr/bin/env python3
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import os

def setup_llama_3_2():
    print("Setting up Llama 3.2 3B Instruct...")
    
    model_name = "meta-llama/Llama-3.2-3B-Instruct"
    
    try:
        # Check CUDA availability
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Setup 4-bit quantization for memory efficiency
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        
        # Load tokenizer
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Ensure pad token is set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model with quantization
        print("Loading model with 4-bit quantization...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        
        print("Llama 3.2 3B loaded successfully!")
        print("Model size: ~3B parameters")
        print("Memory usage: ~2-3GB VRAM (quantized)")
        
        # Test inference with proper chat format
        print("Testing model inference...")
        
        system_prompt = "You are a cybersecurity expert analyzing network threats."
        user_prompt = "Analyze this network event: suspicious traffic from IP 192.168.1.100"
        
        # Format for Llama 3.2 chat
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Apply chat template
        formatted_prompt = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = tokenizer(formatted_prompt, return_tensors="pt", padding=True)
        
        # Move to device if using CUDA
        if device == "cuda":
            inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the assistant's response
        assistant_response = response.split("assistant")[-1] if "assistant" in response else response
        
        print(f"Test response: {assistant_response[:200]}...")
        
        print("Llama 3.2 3B Instruct setup completed successfully!")
        return True
        
    except Exception as e:
        print(f"Setup failed: {e}")
        print("Make sure you have access to the Llama 3.2 model on HuggingFace")
        print("   Run: huggingface-cli login")
        return False

if __name__ == "__main__":
    setup_llama_3_2()
"""
    
    script_path = Path("setup_lightweight_model.py")
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(setup_script)
    
    print(f"Created Llama 3.2 setup script: {script_path}")

def update_llm_agent():
    """Update LLM agent to work with Llama 3.2 3B"""
    print("Updating LLM agent for Llama 3.2...")
    
    # Update the LLM agent file
    llm_agent_updates = """
# Add this to the LLM agent for Llama 3.2 support
def format_llama_3_2_prompt(self, context):
    \"\"\"Format prompt for Llama 3.2 3B Instruct\"\"\"
    
    system_prompt = '''You are a military cybersecurity expert analyzing network threats. 
Provide concise, actionable security recommendations.'''
    
    # Extract key information
    event = context.get('event', {})
    ml_analysis = context.get('ml_analysis', {})
    
    user_prompt = f'''Analyze this network security event:
    
Event ID: {event.get('event_id', 'N/A')}
Source IP: {event.get('src_ip', 'N/A')}
Destination IP: {event.get('dst_ip', 'N/A')}

ML Analysis:
- RF Classification: {ml_analysis.get('random_forest', {}).get('label', 'N/A')}
- RF Confidence: {ml_analysis.get('random_forest', {}).get('confidence', 'N/A')}
- Anomaly Score: {ml_analysis.get('autoencoder', {}).get('anomaly_score', 'N/A')}

Provide:
1. Threat assessment (High/Medium/Low)
2. Recommended action (block/quarantine/monitor/investigate)
3. Brief reasoning
4. Prevention strategies'''

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    return self.tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
"""
    
    # Write update instructions
    update_file = Path("llm_agent_updates.py")
    with open(update_file, 'w', encoding='utf-8') as f:
        f.write(llm_agent_updates)
    
    print(f"Created LLM agent updates: {update_file}")

def main():
    print("Complete LLM Model Cleanup and Llama 3.2 3B Setup")
    print("=" * 60)
    
    # Step 1: Delete all existing models
    delete_all_llm_models()
    
    # Step 2: Update configuration for Llama 3.2
    update_config_for_llama_3_2()
    
    # Step 3: Setup Llama 3.2 3B model
    setup_llama_3_2_model()
    
    # Step 4: Update LLM agent
    update_llm_agent()
    
    print("\nComplete cleanup and Llama 3.2 3B setup completed!")
    print("\nNext steps:")
    print("1. Ensure HF auth: huggingface-cli login")
    print("2. Setup model: python setup_lightweight_model.py")
    print("3. Test system: python test_system.py")
    print("4. Process data: python dataset_processor.py --create-sample")
    
    print("\nNew Llama 3.2 3B Instruct info:")
    print("  - Model: meta-llama/Llama-3.2-3B-Instruct")
    print("  - Size: ~3B parameters (~6GB → ~2GB quantized)")
    print("  - Memory: ~2-3GB VRAM (4-bit quantized)")
    print("  - Speed: Fast inference (~1-2 seconds)")
    print("  - Quality: Excellent instruction following")
    print("  - Context: 2048 tokens")

if __name__ == "__main__":
    main()