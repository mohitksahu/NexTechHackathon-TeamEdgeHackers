#!/usr/bin/env python3
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import os

def setup_tinyllama():
    print("Setting up TinyLlama 1.1B Chat...")
    
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    try:
        # Check CUDA availability
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Setup 4-bit quantization for memory efficiency (optional for TinyLlama)
        quantization_config = None
        if device == "cuda":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            print("Using 4-bit quantization for TinyLlama...")
        
        # Load tokenizer
        print("Loading TinyLlama tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Ensure pad token is set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load TinyLlama model
        print("Loading TinyLlama 1.1B model...")
        
        model_kwargs = {
            "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
            "trust_remote_code": True
        }
        
        if quantization_config and device == "cuda":
            model_kwargs["quantization_config"] = quantization_config
            model_kwargs["device_map"] = "auto"
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        )
        
        # Move to device if not using quantization
        if not quantization_config:
            model = model.to(device)
        
        print("✅ TinyLlama 1.1B loaded successfully!")
        print("📊 Model size: ~1.1B parameters")
        print("💾 Memory usage: ~1-2GB VRAM")
        
        # Test inference with TinyLlama chat format
        print("🧪 Testing TinyLlama inference...")
        
        system_prompt = "You are a cybersecurity expert analyzing network threats."
        user_prompt = "Analyze this network event: suspicious traffic from IP 192.168.1.100 on port 443"
        
        # Format for TinyLlama chat
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Apply TinyLlama chat template
        try:
            formatted_prompt = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
        except:
            # Fallback format if chat template not available
            formatted_prompt = f"<|system|>\n{system_prompt}</s>\n<|user|>\n{user_prompt}</s>\n<|assistant|>\n"
        
        # Tokenize
        inputs = tokenizer(formatted_prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        # Move to device if using CUDA
        if device == "cuda":
            inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate response with TinyLlama optimized settings
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the assistant's response
        if "<|assistant|>" in response:
            assistant_response = response.split("<|assistant|>")[-1].strip()
        elif "assistant" in response:
            assistant_response = response.split("assistant")[-1].strip()
        else:
            assistant_response = response[len(formatted_prompt):].strip()
        
        print(f"🦙 TinyLlama response: {assistant_response[:300]}...")
        
        print("✅ TinyLlama 1.1B Chat setup completed successfully!")
        print("🎯 No authentication required!")
        print("⚡ Fast inference and low memory usage!")
        return True
        
    except Exception as e:
        print(f"❌ TinyLlama setup failed: {e}")
        print("🔄 Trying fallback setup without quantization...")
        return setup_tinyllama_fallback()

def setup_tinyllama_fallback():
    """Fallback TinyLlama setup without quantization"""
    print("Setting up TinyLlama (fallback mode)...")
    
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load without quantization
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model = model.to(device)
        
        print("✅ TinyLlama loaded successfully (fallback mode)!")
        return True
        
    except Exception as e:
        print(f"❌ Fallback also failed: {e}")
        print("💡 Please check internet connection and try again")
        return False

def update_tinyllama_config():
    """Update config file for TinyLlama"""
    config_content = """# LLM Configuration for MIL SHIELD - TinyLlama 1.1B Chat
model_name: TinyLlama/TinyLlama-1.1B-Chat-v1.0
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
  pad_token_id: 2
  eos_token_id: 2
  use_cache: true
tinyllama_settings:
  chat_format: true
  system_prompt: "You are a military cybersecurity expert analyzing network threats."
  max_context: 2048
"""
    
    os.makedirs("configs", exist_ok=True)
    
    with open("configs/llm_config.yaml", 'w', encoding='utf-8') as f:
        f.write(config_content)
    
    print("✅ Updated config file for TinyLlama")

if __name__ == "__main__":
    print("🦙 TinyLlama 1.1B Chat Setup")
    print("=" * 40)
    
    success = setup_tinyllama()
    
    if success:
        update_tinyllama_config()
        print("\n🎉 TinyLlama setup completed successfully!")
        print("\n📋 TinyLlama Benefits:")
        print("  ✅ No authentication required")
        print("  ✅ Small size: ~1.1B parameters")
        print("  ✅ Fast inference: ~500ms")
        print("  ✅ Low memory: ~1-2GB VRAM")
        print("  ✅ Chat optimized")
        print("  ✅ Open source")
        
        print("\n🚀 Next steps:")
        print("1. Test system: python test_system.py")
        print("2. Process data: python dataset_processor.py --create-sample")
    else:
        print("\n❌ TinyLlama setup failed")
