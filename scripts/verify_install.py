"""Sanity check: confirm torch sees the GPU and rfdetr imports cleanly."""
import torch

print(f"torch          : {torch.__version__}")
print(f"cuda available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"cuda version   : {torch.version.cuda}")
    print(f"device         : {torch.cuda.get_device_name(0)}")

from rfdetr import RFDETRSegMedium  # noqa: E402

print("rfdetr import  : OK")
print(f"first 5 COCO   : {RFDETRSegMedium().class_names[:5]}")
