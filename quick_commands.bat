@echo off
REM Quick Commands for Emoji Sentiment Training
REM Copy these commands into PowerShell or Command Prompt

REM =====================================================
REM 1. VERIFY GPU IS WORKING
REM =====================================================
echo Checking GPU...
python check_gpu.py

REM =====================================================
REM 2. INSTALL DEPENDENCIES (FIRST TIME ONLY)
REM =====================================================
echo Installing dependencies...
pip install -r requirements.txt

REM =====================================================
REM 3. RUN TRAINING
REM =====================================================
echo Starting training on GPU...
python train.py

REM =====================================================
REM 4. MONITOR GPU (RUN IN SEPARATE TERMINAL)
REM =====================================================
REM nvidia-smi -l 1

REM =====================================================
REM 5. VERIFY PYTORCH GPU (OPTIONAL)
REM =====================================================
python -c "import torch; print(f'GPU: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo Done!
pause
