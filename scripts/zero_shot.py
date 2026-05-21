"""Zero-shot RF-DETR segmentation on a single image.

Usage:
    python scripts/zero_shot.py data/inputs/test.jpg
    python scripts/zero_shot.py data/inputs/test.jpg --threshold 0.3 --model seg-medium
"""
import argparse
from pathlib import Path

import supervision as sv
from PIL import Image
from rfdetr.util.coco_classes import COCO_CLASSES

MODEL_REGISTRY = {
    "seg-nano":   "RFDETRSegNano",
    "seg-small":  "RFDETRSegSmall",
    "seg-medium": "RFDETRSegMedium",
    "seg-large":  "RFDETRSegLarge",
    "medium":     "RFDETRMedium",   # detection-only, faster
}

PALETTE = sv.ColorPalette.from_hex([
    "#ffff00", "#ff9b00", "#ff8080", "#ff66b2", "#ff66ff", "#b266ff",
    "#9999ff", "#3399ff", "#66ffff", "#33ff99", "#66ff66", "#99ff00",
])


def load_model(name: str):
    import rfdetr
    cls = getattr(rfdetr, MODEL_REGISTRY[name])
    model = cls()
    model.optimize_for_inference()
    return model


def annotate(image: Image.Image, detections: sv.Detections) -> Image.Image:
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=image.size)
    has_mask = detections.mask is not None

    out = image.copy()
    if has_mask:
        out = sv.MaskAnnotator(color=PALETTE).annotate(out, detections)
        out = sv.PolygonAnnotator(color=sv.Color.WHITE).annotate(out, detections)
    else:
        out = sv.BoxAnnotator(color=PALETTE).annotate(out, detections)

    labels = [f"{COCO_CLASSES[cid]} {p:.2f}"
             for cid, p in zip(detections.class_id, detections.confidence)]
    out = sv.LabelAnnotator(
        color=PALETTE,
        text_color=sv.Color.BLACK,
        text_scale=text_scale,
        text_position=sv.Position.CENTER_OF_MASS if has_mask else sv.Position.TOP_LEFT,
    ).annotate(out, detections, labels)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path, help="path to input image")
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--model", choices=MODEL_REGISTRY.keys(), default="seg-medium")
    ap.add_argument("--out", type=Path, default=None,
                    help="output path (default: data/outputs/<stem>_annotated.jpg)")
    args = ap.parse_args()

    if not args.image.exists():
        raise SystemExit(f"image not found: {args.image}")

    out_path = args.out or Path("data/outputs") / f"{args.image.stem}_annotated.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.model} ...")
    model = load_model(args.model)

    image = Image.open(args.image)
    print(f"running inference (threshold={args.threshold}) ...")
    detections = model.predict(image, threshold=args.threshold)

    print(f"got {len(detections)} detection(s)")
    for cid, conf in zip(detections.class_id, detections.confidence):
        print(f"  - {COCO_CLASSES[cid]:<20s} {conf:.3f}")

    annotate(image, detections).save(out_path)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
