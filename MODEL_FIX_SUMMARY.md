# Model Detection Fix Summary

## Problem
- ONNX models producing extremely low confidence scores (0.25-0.35)
- Many holds missed due to aggressive filtering
- Inconsistent performance across YOLOv8n, YOLOv8s, YOLOv8m variants

## Root Cause
**ONNX export issue**: While the PyTorch model produces correct detections (40-42 holds with conf 0.40-0.67), the ONNX exported model outputs with different format:
- Only 9 channels instead of 10 (missing 5th class score)
- Different value ranges and sigmoid application
- Post-processing logic didn't match the actual output format

## Solution
Switched from ONNX to **PyTorch inference** as primary backend:
1. Updated `hold_detector.py` to support both `.pt` (PyTorch) and `.onnx` formats
2. Made PyTorch the default model format
3. Removed incorrect ONNX post-processing assumptions
4. Added fallback to ONNX for future Jetson TensorRT support

## Results
### Before (ONNX):
- 0-6 detections per image
- Confidence scores 0.05-0.10 (too low)
- Many false negatives

### After (PyTorch):
- **40-42 detections per image** (proper coverage)
- **Confidence scores 0.40-0.67 max** (reasonable)
- All hold types correctly identified
- Fast inference (~26ms per image)

## Files Modified
- `scripts/hold_detector.py` - Added PyTorch support
- `test_detection.py` - Updated to use PyTorch model
- `app.py` - Changed default to PyTorch, simplified model selection
- `scripts/onnx_postprocess_fixed.py` - Updated post-processing (for ONNX fallback)

## Future Work
For Jetson deployment, consider:
1. **TensorRT export** from PyTorch (better than ONNX)
   ```bash
   python scripts/export_onnx_proper.py  # First export to ONNX
   # Then convert ONNX → TensorRT on Jetson
   ```
2. Keep PyTorch option as fallback if TensorRT conversion fails

## Performance
- **Mac CPU**: ~26ms per 416×416 image
- **Jetson (expected)**: ~15-20ms with TensorRT; ~40-50ms with ONNX
