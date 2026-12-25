"""Score the models the README compares on the same photos: clean ones, and scratched ones that test whether the worn
training photos also help with damage they didn't include.

scores.csv has one row per photo, condition and model. Running this downloads the photos it lists, scores them again and
rewrites the file, so `git diff` shows whether the numbers still hold.

The photos are every third of the 300 landscapes and 300 everyday photos that colab.ipynb and kaggle.ipynb test on, minus
the black and white ones.

Needs the DDColor repo on PYTHONPATH and plain DDColor's weights. The first code cell of kaggle.ipynb gets both.
Usage: python score.py ddcolor_tiny.bin
"""
import csv
import io
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import numpy as np
import onnxruntime
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from finetune import DEVICE, build_model, colorfulness, grey_rgb, lab_to_rgb, rgb_to_lab

HERE = Path(__file__).resolve().parent
SCORES = HERE / "scores.csv"
SOURCES = {
    "landscapes": "https://www.kaggle.com/api/v1/datasets/download/arnaud58/landscape-pictures/",
    "everyday": "http://images.cocodataset.org/val2017/",
}
TESTS = {
    "clean": ["Original U-Net", "DDColor-tiny", "Unsepia"],
    "scratched": ["DDColor-tiny", "Unsepia before worn photos", "Unsepia"],
}


def scratch(grey, rng):
    """Damage a grey photo with values from 0 to 1. Unlike wear() in finetune.py, this has scratches, dust, dark corners and
    JPEG blocks."""
    size, amount = len(grey), rng.uniform(0.4, 1)
    small = int(size * (1 - 0.65 * amount))
    x = cv2.resize(cv2.resize(grey, (small, small), interpolation=cv2.INTER_AREA), (size, size), interpolation=cv2.INTER_CUBIC)
    v, u = np.mgrid[-1 : 1 : size * 1j, -1 : 1 : size * 1j]
    x = x * (1 - 0.35 * amount * (u**2 + v**2) / 2)
    x = x + 0.06 * amount * rng.normal(size=x.shape) * np.sqrt(x.clip(0.02, 1))
    black, white = amount * rng.uniform(0.05, 0.3), 1 - amount * rng.uniform(0.05, 0.35)
    x = (black + (white - black) * x.clip(0, 1)).astype(np.float32)
    for _ in range(int(14 * amount)):
        start = rng.integers(0, size, 2)
        end = start + rng.integers(-160, 160, 2)
        cv2.line(x, start.tolist(), end.tolist(), rng.choice([0.1, 0.95]), 1, cv2.LINE_AA)
    for _ in range(int(120 * amount)):
        cv2.circle(x, rng.integers(0, size, 2).tolist(), int(rng.integers(1, 3)), rng.uniform(0.7, 1), -1, cv2.LINE_AA)
    jpeg = cv2.imencode(".jpg", (x * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(90 - 50 * amount)])[1]
    return cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


def show(version, path):
    return subprocess.check_output(["git", "show", f"{version}:{path}"], cwd=HERE)


def unet():  # its code and weights are only in the v1 tag
    code = {}
    exec(show("v1", "app/model.py"), code)
    model = code["ResNetColorizer"]()
    model.load_state_dict(torch.load(io.BytesIO(show("v1", "outputs/models/model.pth")), map_location="cpu", weights_only=True))
    model.eval().to(DEVICE)
    return lambda grey: model(rgb_to_lab(grey)[:, :1] / 100) * 128


def site(worker, weights):
    boost = float(re.search(rb"VIVID = ([\d.]+)", worker)[1])
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False  # otherwise each model holds on to about 3 GB
    model = onnxruntime.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    return lambda grey: torch.from_numpy(model.run(None, {"input": grey.cpu().numpy()})[0]).to(DEVICE) * boost


@torch.no_grad()
def main():
    photos = dict.fromkeys((row["set"], row["photo"]) for row in csv.DictReader(SCORES.open()))
    web = HERE.parent / "web"
    models = {
        "Original U-Net": unet(),
        "DDColor-tiny": build_model(sys.argv[1]).eval(),
        "Unsepia before worn photos": site(show("3081b9d", "web/worker.js"), show("3081b9d", "web/model.onnx")),
        "Unsepia": site((web / "worker.js").read_bytes(), (web / "model.onnx").read_bytes()),
    }
    rows = []
    for i, (folder, name) in enumerate(photos, 1):
        photo = Image.open(urlopen(SOURCES[folder] + quote(name))).convert("RGB").resize((512, 512), Image.LANCZOS)
        real = transforms.PILToTensor()(photo)[None].to(DEVICE) / 255
        lab = rgb_to_lab(real)
        grey = grey_rgb(lab[:, :1])
        damaged = scratch(grey[0, 0].cpu().numpy(), np.random.default_rng(list(name.encode())))
        inputs = {"clean": grey, "scratched": torch.from_numpy(damaged).to(DEVICE).expand_as(grey).contiguous()}
        for condition, model in ((c, m) for c in TESTS for m in TESTS[c]):
            ab = models[model](inputs[condition])
            fake = lab_to_rgb(torch.cat([lab[:, :1], ab], 1))
            rows.append({
                "set": folder, "photo": name, "condition": condition, "model": model,
                "colorfulness": round(colorfulness(fake[0] * 255), 2),
                "colorfulness_real": round(colorfulness(real[0] * 255), 2),
                "wrong_color": round(((ab - lab[:, 1:]).norm(dim=1) > 30).float().mean().item(), 4),
                "psnr": round(-10 * torch.log10(F.mse_loss(fake, real)).item(), 2),
            })
        print(f"{i}/{len(photos)} {folder}/{name}", flush=True)

    with SCORES.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    for folder, condition in ((f, c) for f in SOURCES for c in TESTS):
        print(f"\n{f'{folder}, {condition}':27}  colorfulness  wrong color  PSNR")
        for model in TESTS[condition]:
            group = [row for row in rows if (row["set"], row["condition"], row["model"]) == (folder, condition, model)]
            mean = {k: sum(row[k] for row in group) / len(group) for k in ("colorfulness", "colorfulness_real", "wrong_color", "psnr")}
            print(f"{model:27}  {mean['colorfulness'] / mean['colorfulness_real']:12.0%}  {mean['wrong_color']:11.1%}  {mean['psnr']:.1f}")


if __name__ == "__main__":
    main()
