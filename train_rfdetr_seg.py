"""
Train RF-DETR segmentation on the prepared red-apple dataset.

Example:
  /home/rllab3/miniconda3/envs/sam3/bin/python scripts/train_rfdetr_seg.py \
    --dataset-dir datasets/red_apple_rfdetr_seg_notebook \
    --output-dir outputs/rfdetr_seg_red_apple \
    --epochs 20 \
    --batch-size 4 \
    --grad-accum-steps 4
"""

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Train RF-DETR segmentation.")
    parser.add_argument(
        "--dataset-dir",
        default="datasets/red_apple_rfdetr_seg_notebook",
        help="Dataset root with train/valid/test split folders.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/rfdetr_seg_red_apple",
        help="Directory where checkpoints and logs are written.",
    )
    parser.add_argument(
        "--model-size",
        choices=("nano", "small", "medium"),
        default="nano",
        help="RF-DETR segmentation model size.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        default="4",
        help="Micro-batch size per step, or 'auto'.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=312,
        help="Training resolution. Keep a multiple of the model block size.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Dataloader workers.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Training device, for example cuda, cuda:0, cpu, mps.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Optional checkpoint path to resume training from.",
    )
    parser.add_argument(
        "--save-dataset-grids",
        action="store_true",
        help="Save augmented dataset preview grids into output_dir/dataset_grids.",
    )
    return parser.parse_args()


def build_model(model_size: str):
    from rfdetr import RFDETRSegMedium, RFDETRSegNano, RFDETRSegSmall

    models = {
        "nano": RFDETRSegNano,
        "small": RFDETRSegSmall,
        "medium": RFDETRSegMedium,
    }
    return models[model_size]()


def normalize_batch_size(value: str):
    if value == "auto":
        return "auto"
    return int(value)


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    train_json = dataset_dir / "train" / "_annotations.coco.json"
    valid_json = dataset_dir / "valid" / "_annotations.coco.json"
    test_json = dataset_dir / "test" / "_annotations.coco.json"
    if not train_json.is_file() or not valid_json.is_file() or not test_json.is_file():
        raise FileNotFoundError(
            "Dataset is missing RF-DETR split annotations. Expected "
            "train/valid/test/_annotations.coco.json under dataset-dir."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    batch_size = normalize_batch_size(args.batch_size)
    model = build_model(args.model_size)

    print(f"Dataset: {dataset_dir}")
    print(f"Output: {output_dir}")
    print(f"Model: RFDETRSeg{args.model_size.capitalize()}")
    print(
        "Train args: "
        f"epochs={args.epochs}, batch_size={batch_size}, "
        f"grad_accum_steps={args.grad_accum_steps}, resolution={args.resolution}, "
        f"device={args.device}"
    )
    if args.resume:
        print(f"Resume checkpoint: {args.resume}")

    model.train(
        dataset_dir=str(dataset_dir),
        output_dir=str(output_dir),
        epochs=args.epochs,
        batch_size=batch_size,
        grad_accum_steps=args.grad_accum_steps,
        resolution=args.resolution,
        num_workers=args.num_workers,
        device=args.device,
        resume=args.resume,
        save_dataset_grids=args.save_dataset_grids,
    )

    print("Training finished.")
    print(f"Best checkpoint: {output_dir / 'checkpoint_best_total.pth'}")


if __name__ == "__main__":
    main()
