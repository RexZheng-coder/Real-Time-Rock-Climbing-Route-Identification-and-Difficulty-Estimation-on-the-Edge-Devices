#!/bin/bash
# GCP 重新训练脚本 - YOLOv8s (无水平翻转)
# 在 GCP VM 上运行此脚本

VM_NAME="rcri-training-vm"
VM_ZONE="us-west4-b"

echo "=================================================="
echo "🚀 RCRI YOLOv8s 重新训练 (无水平翻转)"
echo "=================================================="
echo ""
echo "这将重新训练模型，移除水平翻转增强"
echo "预计耗时: 25-30 分钟"
echo ""

# 连接到 VM 并运行训练
gcloud compute ssh "$VM_NAME" --zone="$VM_ZONE" -- \
  "cd ~ && \
   source venv/bin/activate && \
   nohup python -c \"\
from ultralytics import YOLO

print('🚀 开始 YOLOv8s 重新训练 (无水平翻转)')
print('配置: config/data.yaml')
print('模型: weights/pretrained/yolov8s.pt')

model = YOLO('weights/pretrained/yolov8s.pt')

# 关键：禁用水平翻转
results = model.train(
    data='config/data.yaml',
    epochs=50,
    imgsz=416,
    batch=32,
    patience=10,
    device=0,
    save=True,
    project='runs/detect',
    name='train_yolov8s_no_flip',
    verbose=True,

    # 数据增强：只保留旋转，移除翻转
    degrees=15,
    translate=0.1,
    scale=0.5,
    flipud=0.0,      # ❌ 禁用竖直翻转
    fliplr=0.0,      # ❌ 禁用水平翻转 (关键！)
)

print('✅ YOLOv8s 训练完成!')
print(f'最优模型: runs/detect/train_yolov8s_no_flip/weights/best.pt')

# 导出 ONNX
print('📦 导出 ONNX 模型...')
model = YOLO('runs/detect/train_yolov8s_no_flip/weights/best.pt')
onnx_path = model.export(format='onnx', imgsz=416, opset=12, simplify=True)
print(f'✅ ONNX 导出完成: {onnx_path}')
\" > training_yolov8s_no_flip.log 2>&1 &"

echo "✅ 训练已在后台启动"
echo ""
echo "📝 监控日志:"
echo "   gcloud compute ssh $VM_NAME --zone=$VM_ZONE -- tail -f ~/training_yolov8s_no_flip.log"
echo ""
echo "🔍 查看最终结果:"
echo "   gcloud compute ssh $VM_NAME --zone=$VM_ZONE -- ls -lah ~/runs/detect/train_yolov8s_no_flip/weights/"
echo ""
echo "预计完成时间: ~25-30 分钟"
echo ""
