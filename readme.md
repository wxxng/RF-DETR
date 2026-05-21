## Segmented Depth visualization
```
python scripts/realtime_seg_depth.py \
  --checkpoint /home/rllab3/Desktop/codebase/sam3/outputs/rfdetr_seg_robot_v1/checkpoint_best_total.pth \
  --model seg-nano \
  --fps 30
```

  
## Fine tuning command 
```
conda activate rfdetr
cd /home/rllab3/Desktop/codebase/rf-detr

python train_rfdetr_seg.py \
  --dataset-dir /home/rllab3/Desktop/codebase/sam3/datasets/Roboflow_input/roboflow_multiclass_0521 \
  --output-dir outputs/rfdetr_seg_multiclass_0521 \
  --model-size nano \
  --epochs 50 \
  --batch-size 4 \
  --grad-accum-steps 4 \
  --resolution 312 \
  --device cuda
```