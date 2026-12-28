from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import torch

from sdr2hdr.files import paths_overlap, staged_file
from sdr2hdr.model import EnhancementUNet


def export_torchscript(model: EnhancementUNet, output_path: Path) -> None:
    if not callable(getattr(getattr(torch, "jit", None), "script", None)):
        raise RuntimeError("TorchScript export requires torch.jit.script. Install sdr2hdr[train] with torch>=2.6,<2.16.")
    # Export TorchScript from a CPU copy so the serialized graph stays portable
    # across CUDA, MPS, and CPU runtimes.
    cpu_model = EnhancementUNet()
    cpu_state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    cpu_model.load_state_dict(cpu_state_dict)
    cpu_model.eval()
    scripted = torch.jit.script(cpu_model)
    with staged_file(output_path) as path:
        torch.jit.save(scripted, str(path))
        # Check the serialized graph on a non-square odd input before publication.
        with torch.inference_mode():
            sample = torch.zeros(1, 3, 65, 91)
            restored = torch.jit.load(str(path), map_location="cpu").eval()
            torch.testing.assert_close(restored(sample), cpu_model(sample))


def export_onnx(model: EnhancementUNet, output_path: Path, device: torch.device) -> None:
    dummy = torch.randn(1, 3, 256, 256, device=device, dtype=torch.float32)
    # Preserve dynamic spatial axes and a single-file opset-17 export on
    # PyTorch versions that changed the default exporter.
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    with staged_file(output_path) as path:
        torch.onnx.export(
            model, dummy, str(path), input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
            opset_version=17, **options,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export enhancement model checkpoint to TorchScript and/or ONNX.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--format", choices=["torchscript", "onnx", "both"], default="torchscript")
    args = parser.parse_args()

    device = torch.device(args.device)
    output_path = Path(args.output)
    targets = [output_path.with_suffix(ext) for ext in (".pt", ".onnx")] if args.format == "both" else [output_path]
    if any(paths_overlap(path, Path(args.checkpoint)) for path in targets):
        parser.error("The export would replace the input checkpoint.")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model = EnhancementUNet().to(device)
    model.load_state_dict(state_dict)
    model.eval()
    if args.format == "torchscript":
        export_torchscript(model, output_path)
    elif args.format == "onnx":
        export_onnx(model, output_path, device)
    else:
        # An unavailable ONNX exporter must not replace a working .pt file.
        # Prepare both payloads before publishing either file.
        with staged_file(targets[0]) as script_path, staged_file(targets[1]) as onnx_path:
            export_torchscript(model, script_path)
            export_onnx(model, onnx_path, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
