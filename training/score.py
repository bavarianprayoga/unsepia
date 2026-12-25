"""Score the original U-Net, plain DDColor and the site's model on the same photos: the table in the README.

scores.csv has one row per photo and model. Running this downloads the photos it lists, scores them again and rewrites
the file, so `git diff` shows whether the numbers still hold.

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


def unet():  # its code and weights are only in the v1 tag
    def show(path):
        return subprocess.check_output(["git", "show", f"v1:{path}"], cwd=HERE)

    code = {}
    exec(show("app/model.py"), code)
    model = code["ResNetColorizer"]()
    model.load_state_dict(torch.load(io.BytesIO(show("outputs/models/model.pth")), map_location="cpu", weights_only=True))
    model.eval().to(DEVICE)
    return lambda grey: model(rgb_to_lab(grey)[:, :1] / 100) * 128


def site():
    web = HERE.parent / "web"
    boost = float(re.search(r"VIVID = ([\d.]+)", (web / "worker.js").read_text())[1])
    model = onnxruntime.InferenceSession(web / "model.onnx", providers=["CPUExecutionProvider"])
    return lambda grey: torch.from_numpy(model.run(None, {"input": grey.cpu().numpy()})[0]).to(DEVICE) * boost


@torch.no_grad()
def main():
    photos = dict.fromkeys((row["set"], row["photo"]) for row in csv.DictReader(SCORES.open()))
    models = {"Original U-Net": unet(), "DDColor-tiny": build_model(sys.argv[1]).eval(), "Unsepia": site()}
    rows = []
    for i, (folder, name) in enumerate(photos, 1):
        photo = Image.open(urlopen(SOURCES[folder] + quote(name))).convert("RGB").resize((512, 512), Image.LANCZOS)
        real = transforms.PILToTensor()(photo)[None].to(DEVICE) / 255
        lab = rgb_to_lab(real)
        for model, predict in models.items():
            ab = predict(grey_rgb(lab[:, :1]))
            fake = lab_to_rgb(torch.cat([lab[:, :1], ab], 1))
            rows.append({
                "set": folder, "photo": name, "model": model,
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

    for folder in SOURCES:
        print(f"\n{folder:16}  colorfulness  wrong color  PSNR")
        for model in models:
            group = [row for row in rows if (row["set"], row["model"]) == (folder, model)]
            mean = {k: sum(row[k] for row in group) / len(group) for k in ("colorfulness", "colorfulness_real", "wrong_color", "psnr")}
            print(f"{model:16}  {mean['colorfulness'] / mean['colorfulness_real']:12.0%}  {mean['wrong_color']:11.1%}  {mean['psnr']:.1f}")


if __name__ == "__main__":
    main()
