"""Export an official SCNet ImageNet checkpoint to TorchScript."""

import argparse
from pathlib import Path

import torch

from scnet import scnet50, scnet50_v1d, scnet101


MODEL_WEIGHTS = {
    "scnet50": (scnet50, "scnet50-dc6a7e87.pth"),
}


def load_model(model_name, weights_dir):
    factory, filename = MODEL_WEIGHTS[model_name]
    state_dict = torch.load(weights_dir / filename, map_location="cpu", weights_only=True)
    model = factory()
    model.load_state_dict(state_dict)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", choices=MODEL_WEIGHTS, required=True)
    parser.add_argument("--weights_dir", type=Path, required=True)
    parser.add_argument("--save_dir", type=Path, default=Path("export"))
    args = parser.parse_args()

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = load_model(args.model_name, args.weights_dir)
    example = torch.randn(1, 3, 224, 224)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.save_dir / f"{args.model_name}.torchscript"

    with torch.no_grad():
        traced = torch.jit.trace(model, example)
        torch.testing.assert_close(traced(example), model(example))
        traced.save(str(output_path))

    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
