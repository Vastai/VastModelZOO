"""Evaluate an official SCNet checkpoint on ImageNet validation images."""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from official_export import MODEL_WEIGHTS, load_model


CLASSIFICATION_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CLASSIFICATION_DIR / "common/eval"))
from imagenet_info import imagenet_info  # noqa: E402

CLASS_TO_INDEX = {wnid: index for index, wnid in enumerate(sorted(imagenet_info))}


class ImageNetValidation(datasets.ImageFolder):
    def find_classes(self, directory):
        classes, _ = super().find_classes(directory)
        unknown = sorted(set(classes) - CLASS_TO_INDEX.keys())
        if unknown:
            names = ", ".join(unknown)
            raise ValueError(f"Unknown ImageNet class directories: {names}")
        # Keep ImageNet-1K model output indices when evaluating a subset.
        return classes, {wnid: CLASS_TO_INDEX[wnid] for wnid in classes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", choices=MODEL_WEIGHTS, required=True)
    parser.add_argument("--weights_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--resize",
        choices=("short-edge", "square"),
        default="short-edge",
        help="Resize the shorter edge to 256, or resize to 256x256.",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use --batch_size > 0 and --workers >= 0.")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    use_cuda = device.type == "cuda"
    if use_cuda and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    resize = 256 if args.resize == "short-edge" else (256, 256)
    transform = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    dataset = ImageNetValidation(args.data_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=use_cuda,
    )
    model = load_model(args.model_name, args.weights_dir).to(device)

    print(
        f"{args.model_name} | {device} | resize={args.resize} | "
        f"{len(dataset)} images",
        flush=True,
    )
    correct1 = correct5 = total = 0
    with torch.inference_mode():
        for images, labels in tqdm(loader, unit="batch", desc=args.model_name):
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            matches = model(images).topk(5, dim=1).indices.eq(labels[:, None])
            correct1 += matches[:, 0].sum().item()
            correct5 += matches.any(dim=1).sum().item()
            total += labels.numel()

    print(f"Top-1: {100 * correct1 / total:.3f}% ({correct1}/{total})")
    print(f"Top-5: {100 * correct5 / total:.3f}% ({correct5}/{total})")


if __name__ == "__main__":
    main()
