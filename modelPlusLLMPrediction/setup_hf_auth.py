#!/usr/bin/env python3
"""
Hugging Face Authentication Helper
"""
import os
import sys
from huggingface_hub import login

def authenticate_hf():
    """Authenticate with Hugging Face"""
    print("🔐 Hugging Face Authentication Setup")
    print("=" * 50)
    print()
    print("📋 Steps to get your token:")
    print("1. Go to: https://huggingface.co/settings/tokens")
    print("2. Create a new token with 'Read' permissions")
    print("3. Copy the token")
    print()
    print("📋 Steps to get Llama access:")
    print("1. Go to: https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct")
    print("2. Click 'Request access to this model'")
    print("3. Fill out the form (usually approved instantly)")
    print()
    
    # Try to authenticate
    token = input("🔑 Paste your Hugging Face token here: ").strip()
    
    if not token:
        print("❌ No token provided")
        return False
    
    try:
        login(token=token)
        print("✅ Successfully logged in to Hugging Face!")
        
        # Test access to Llama model
        from huggingface_hub import model_info
        try:
            info = model_info("meta-llama/Meta-Llama-3.1-8B-Instruct")
            print("✅ Access to Llama 3.1 confirmed!")
            return True
        except Exception as e:
            print(f"⚠️  Logged in but no access to Llama 3.1 yet: {e}")
            print("   Please request access at the model page and try again")
            return False
            
    except Exception as e:
        print(f"❌ Login failed: {e}")
        return False

if __name__ == "__main__":
    success = authenticate_hf()
    if success:
        print("\n🎉 Ready to use Llama 3.1!")
        print("Run: python test_models.py --model llama3.1")
    else:
        print("\n❌ Authentication failed. Please try again.")