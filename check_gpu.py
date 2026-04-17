#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GPU/CUDA Checker Script
Run this to verify your GPU setup before training
"""

import sys
import subprocess
from pathlib import Path

def print_header(text):
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)

def main():
    print_header("GPU/CUDA DIAGNOSTIC CHECK")

    # 1. Check nvidia-smi
    print("\n1. CHECKING NVIDIA DRIVERS (nvidia-smi)...")
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
        print(result.stdout)
        if result.returncode != 0:
            print("❌ ERROR: nvidia-smi failed")
    except FileNotFoundError:
        print("❌ ERROR: nvidia-smi not found - NVIDIA drivers may not be installed")
    except Exception as e:
        print(f"❌ ERROR: {e}")

    # 2. Check CUDA version
    print("\n2. CHECKING CUDA TOOLKIT...")
    try:
        result = subprocess.run(['nvcc', '--version'], capture_output=True, text=True, timeout=10)
        print(result.stdout)
    except FileNotFoundError:
        print("⚠️  WARNING: nvcc not found in PATH")
        print("   CUDA Toolkit may not be properly installed or added to PATH")
    except Exception as e:
        print(f"❌ ERROR: {e}")

    # 3. Check PyTorch
    print("\n3. CHECKING PYTORCH GPU SUPPORT...")
    try:
        import torch
        print(f"PyTorch Version: {torch.__version__}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"cuDNN Version: {torch.backends.cudnn.version()}")
        print(f"GPU Available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"\n✅ GPU DETECTED:")
            print(f"   Device Name: {torch.cuda.get_device_name(0)}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            print(f"   Device Count: {torch.cuda.device_count()}")
            
            # Test CUDA operations
            print("\n   Testing CUDA operations...")
            x = torch.randn(100, 100).cuda()
            y = torch.randn(100, 100).cuda()
            z = torch.matmul(x, y)
            print(f"   ✅ CUDA operations working (result shape: {z.shape})")
        else:
            print("❌ GPU NOT DETECTED BY PYTORCH")
            print("\n   Possible causes:")
            print("   1. NVIDIA drivers not installed")
            print("   2. CUDA Toolkit not installed")
            print("   3. cuDNN not installed/configured")
            print("   4. PyTorch not built with CUDA support")
            print("\n   Solutions:")
            print("   A. Reinstall PyTorch with correct CUDA version:")
            print("      pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
            print("   B. Check: https://pytorch.org/get-started/locally/")
            
    except ImportError:
        print("❌ PyTorch not installed. Run: pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ ERROR: {e}")

    # 4. Summary
    print_header("DIAGNOSTIC SUMMARY")
    
    try:
        import torch
        if torch.cuda.is_available():
            print("\n✅ YOUR GPU IS PROPERLY CONFIGURED!")
            print("\n   You can proceed with GPU training using:")
            print("   → python train.py")
        else:
            print("\n❌ GPU IS NOT AVAILABLE")
            print("\n   Training will use CPU (much slower)")
            print("   Consider fixing the setup before training large models")
    except:
        print("\n❌ PYTORCH NOT INSTALLED")
        print("\n   Install dependencies first:")
        print("   → pip install -r requirements.txt")

    print()

if __name__ == '__main__':
    main()
