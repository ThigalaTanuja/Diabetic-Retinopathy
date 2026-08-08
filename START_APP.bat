@echo off
echo Starting Diabetic Retinopathy Analysis System...
echo ===============================================
echo.
echo Mode: EfficientNet-B4 Only (Simplified)
echo Accuracy: 83%%
echo Speed: ~5 seconds per image
echo.
echo Launching Flask Application...
echo.
python deployment/app_efficientnet_only.py
pause
