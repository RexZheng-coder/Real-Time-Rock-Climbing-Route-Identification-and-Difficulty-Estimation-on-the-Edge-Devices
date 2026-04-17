#!/bin/bash
# Quick training status check - run locally to monitor GCP training

VM_NAME="rcri-training-vm"
VM_ZONE="us-west4-b"

gcloud compute ssh "$VM_NAME" --zone="$VM_ZONE" -- \
  "echo '🎯 RCRI Training Status'; \
   echo '======================'; \
   echo ''; \
   echo '⏰ Check Time:' \$(date); \
   echo ''; \
   \
   if ps aux | grep -q 'python scripts/train.py'; then \
     EPOCHS=\$([ -f ~/runs/detect/train/results.csv ] && tail -1 < ~/runs/detect/train/results.csv | cut -d',' -f1 || echo '0'); \
     echo '✅ Status: RUNNING'; \
     echo \"   Epoch: \${EPOCHS:-?}/50\"; \
     echo ''; \
     echo '📊 Latest Metrics:'; \
     if [ -f ~/runs/detect/train/results.csv ]; then \
       tail -1 ~/runs/detect/train/results.csv | awk -F',' '{print \"   box_loss: \"  \$2 \"\\n   cls_loss: \"  \$3 \"\\n   dfl_loss: \"  \$4}'; \
     fi; \
   else \
     echo '⏳ Status: NOT RUNNING'; \
     if [ -f ~/runs/detect/train/results.csv ]; then \
       EPOCHS=\$(wc -l < ~/runs/detect/train/results.csv); \
       echo \"   Last Epoch: \$((EPOCHS-1))/50\"; \
       echo '   Check log for completion status'; \
     fi; \
   fi; \
   \
   echo ''; \
   echo '📁 Output Weights:'; \
   ls -lh ~/runs/detect/train/weights/*.pt 2>/dev/null | awk '{print \"   \" \$9 \" (\" \$5 \")\"}' || echo '   (not yet created)'; \
   echo ''; \
   echo '💾 System:'; \
   nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | awk '{print \"   GPU: \" \$1 \" / \" \$2 \" MB\"}'; \
   free -h | grep Mem | awk '{print \"   RAM: \" \$3 \" / \" \$2 \" available\"}'" 2>&1
