"""Fine-tune DDColor-tiny into a landscape specialist that still handles everyday photos.

Plain DDColor makes landscapes 18% less colorful than the real photos and gets about 11% of their pixels clearly wrong
(40 test photos). It learned from ImageNet with targets boosted 20% and a loss that rewards vivid output. This run uses
the true colors of real landscapes instead, with the losses that prevent sepia: perceptual and adversarial.

--worn ages part of the training photos, so that faded, blurry and grainy scans get proper colors too. Without it the
model washes badly worn photos in orange or green.

Needs the DDColor repo on PYTHONPATH. See colab.ipynb for the full recipe.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.archs.discriminator_arch import DynamicUNetDiscriminator
from ddcolor import DDColor
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = dict(device_type=DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda")
MIN_CHROMA = 4  # crops greyer than this are black and white photos, which would teach the model that grey is right


# --- color: sRGB in [0, 1] <-> CIE Lab (D65), differentiable, shape (B, 3, H, W) ---

RGB2XYZ = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
WHITE = torch.tensor([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb):
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum("ij,bjhw->bihw", RGB2XYZ.to(rgb), linear) / WHITE.to(rgb).view(1, 3, 1, 1)
    f = torch.where(xyz > 216 / 24389, xyz.clamp(min=216 / 24389) ** (1 / 3), xyz * 841 / 108 + 4 / 29)
    return torch.cat([116 * f[:, 1:2] - 16, 500 * (f[:, :1] - f[:, 1:2]), 200 * (f[:, 1:2] - f[:, 2:])], 1)


def lab_to_rgb(lab):
    fy = (lab[:, :1] + 16) / 116
    f = torch.cat([fy + lab[:, 1:2] / 500, fy, fy - lab[:, 2:] / 200], 1)
    xyz = torch.where(f > 6 / 29, f**3, (f - 4 / 29) * 108 / 841) * WHITE.to(lab).view(1, 3, 1, 1)
    linear = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(RGB2XYZ).to(lab), xyz).clamp(0, 1)
    return torch.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


def grey_rgb(L):
    return lab_to_rgb(torch.cat([L, torch.zeros_like(L), torch.zeros_like(L)], 1))


# --- data ---


class Photos(Dataset):
    def __init__(self, folders, size):
        self.paths = sorted(p for f in folders for p in Path(f).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        self.crop = transforms.Compose(
            [transforms.RandomResizedCrop(size, scale=(0.35, 1.0)), transforms.RandomHorizontalFlip(), transforms.PILToTensor()]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        while True:
            photo = Image.open(self.paths[i])
            photo.draft("RGB", (512, 512))  # decode big JPEGs at reduced size: Colab has only 2 CPU cores
            crop = self.crop(photo.convert("RGB"))
            if rgb_to_lab(crop[None] / 255)[:, 1:].norm(dim=1).mean() > MIN_CHROMA:
                return crop
            i = random.randrange(len(self))


def blur(x, sigma):  # Gaussian, with its own sigma for every photo in the batch
    kernel = torch.exp(-torch.arange(-4, 5, device=x.device) ** 2 / (2 * sigma.view(-1, 1) ** 2))
    kernel = (kernel / kernel.sum(1, keepdim=True)).view(-1, 1, 1, 9)
    x = F.pad(x.transpose(0, 1), (4, 4, 4, 4), mode="reflect")
    return F.conv2d(F.conv2d(x, kernel, groups=len(kernel)), kernel.transpose(2, 3), groups=len(kernel)).transpose(0, 1)


def wear(grey, rng=None):
    """Age grey photos like old prints and scans: soft focus, grain, stains and fading, each by a random amount."""
    n, _, h, w = grey.shape
    amount = lambda low, high: low + (high - low) * torch.rand(n, 1, 1, 1, device=grey.device, generator=rng)
    noise = lambda *size: torch.randn(n, 1, *size, device=grey.device, generator=rng)
    grain = blur(noise(h, w), amount(0.4, 1.0))
    x = blur(grey[:, :1], amount(0.2, 1.5)) ** torch.exp(amount(-0.4, 0.4))
    x = x + amount(0, 0.07) * grain / grain.std(dim=(2, 3), keepdim=True)
    x = x + amount(0, 0.06) * F.interpolate(noise(4, 4), size=(h, w), mode="bicubic")
    black, white = amount(0, 0.25), amount(0.7, 1)
    return (black + (white - black) * x).clamp(0, 1).expand(-1, 3, -1, -1)


# --- model and losses ---


def build_model(weights):
    model = DDColor(encoder_name="convnext-t", input_size=(256, 256), num_output_channels=2, last_norm="Spectral",
                    num_queries=100, num_scales=3, dec_layers=9)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("params", state))
    return model.to(DEVICE)


class PerceptualLoss(nn.Module):
    LAYERS = {0: 1 / 16, 7: 1 / 8, 14: 1 / 4, 24: 1 / 2, 34: 1.0}  # conv1_1 ... conv5_1

    def __init__(self):
        super().__init__()
        self.vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT).features[:35].eval().requires_grad_(False)
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def features(self, x):
        x = self.normalize(x)
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.LAYERS:
                yield self.LAYERS[i], x.clone()  # the next ReLU works in place

    def forward(self, fake, real):
        with torch.no_grad():
            real = list(self.features(real))
        return sum(w * F.l1_loss(f, r) for (w, f), (_, r) in zip(self.features(fake), real))


# --- evaluation ---


def colorfulness(rgb):  # Hasler & Suesstrunk 2003, on 0-255 values
    r, g, b = rgb.unbind(0)
    rg, yb = r - g, (r + g) / 2 - b
    return (torch.hypot(rg.std(), yb.std()) + 0.3 * torch.hypot(rg.mean(), yb.mean())).item()


@torch.no_grad()
def evaluate(model, folder, limit, sheet=None, worn=False):
    model.eval()
    rng = torch.Generator(DEVICE).manual_seed(0)  # the same wear every time
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(0).shuffle(paths)
    rows, tiles = [], []
    for path in paths:
        real = transforms.PILToTensor()(Image.open(path).convert("RGB").resize((512, 512), Image.LANCZOS))[None].to(DEVICE) / 255
        lab = rgb_to_lab(real)
        if lab[:, 1:].norm(dim=1).mean() <= MIN_CHROMA:
            continue
        grey = wear(grey_rgb(lab[:, :1]), rng) if worn else grey_rgb(lab[:, :1])
        with torch.autocast(**AMP):
            ab = model(grey)
        fake = lab_to_rgb(torch.cat([lab[:, :1], ab.float()], 1))
        rows.append({
            "psnr": -10 * torch.log10(F.mse_loss(fake, real)).item(),
            "colorfulness": colorfulness(fake[0] * 255),
            "colorfulness_real": colorfulness(real[0] * 255),
            "wrong_color": ((ab - lab[:, 1:]).norm(dim=1) > 30).float().mean().item(),  # pixels with a clearly different color
        })
        if len(tiles) < 8:
            shown = lab_to_rgb(torch.cat([rgb_to_lab(grey)[:, :1], ab.float()], 1))
            tiles.append(torch.cat([grey[0], shown[0], real[0]], 2).cpu())
        if len(rows) == limit:
            break
    if sheet:
        transforms.ToPILImage()(torch.cat(tiles, 1)).resize((768, 256 * len(tiles))).save(sheet)
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    result["photos"] = len(rows)
    return result


# --- training ---


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="folders of training photos")
    p.add_argument("--val", nargs="+", type=Path, required=True, help="folders of held-out photos, each scored on its own")
    p.add_argument("--weights", required=True, help="DDColor-tiny pytorch_model.bin, or a finetuned.pt to continue from")
    p.add_argument("--out", type=Path, required=True, help="checkpoints and results; rerun with the same folder to resume")
    p.add_argument("--worn", type=float, default=0, help="share of training photos to age, 0 to 1")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=500, help="steps that train only the discriminator, which starts from scratch")
    p.add_argument("--save-every", type=int, default=2000, help="each checkpoint is about 1 GB")
    p.add_argument("--val-photos", type=int, default=300)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    G = build_model(args.weights)
    ema = build_model(args.weights).requires_grad_(False)  # averaged weights: steadier than any single GAN step
    D = DynamicUNetDiscriminator(nf=64).to(DEVICE)
    perceptual = PerceptualLoss().to(DEVICE)
    opt_g = torch.optim.AdamW(G.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.9, 0.99))
    scale_g, scale_d = (torch.amp.GradScaler(DEVICE, enabled=AMP["enabled"]) for _ in range(2))
    saved = {"G": G, "ema": ema, "D": D, "opt_g": opt_g, "opt_d": opt_d, "scale_g": scale_g, "scale_d": scale_d}

    metrics_file, last = args.out / "metrics.json", args.out / "last.pt"

    def score(step):
        metrics[str(step)] = {v.name + tag: evaluate(ema, v, args.val_photos, args.out / f"{v.name}{tag}-{step}.png", worn=bool(tag))
                              for v in args.val for tag in ("", "-worn")}
        metrics_file.write_text(json.dumps(metrics, indent=2))
        print(f"scores at step {step}:", json.dumps(metrics[str(step)], indent=2), flush=True)

    if last.exists():
        ckpt = torch.load(last, map_location=DEVICE, weights_only=True)
        for name, part in saved.items():
            part.load_state_dict(ckpt[name])
        step, metrics = ckpt["step"], json.loads(metrics_file.read_text())
        print(f"resuming from step {step}")
    else:
        step, metrics = 0, {}
        score(0)

    photos = Photos(args.data, args.size)
    print(f"{len(photos)} training photos on {DEVICE}")
    loader = DataLoader(photos, args.batch, shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=DEVICE == "cuda")
    batches = iter(())
    bce = F.binary_cross_entropy_with_logits
    started, first = time.time(), step

    while step < args.steps:
        try:
            real = next(batches)
        except StopIteration:
            batches = iter(loader)
            real = next(batches)
        real = real.to(DEVICE, non_blocking=True) / 255
        lab = rgb_to_lab(real)
        L, ab = lab[:, :1], lab[:, 1:]
        train_g = step >= args.warmup
        grey = grey_rgb(L)
        grey = torch.where(torch.rand(len(L), 1, 1, 1, device=DEVICE) < args.worn, wear(grey), grey)

        G.train(train_g)
        with torch.set_grad_enabled(train_g):
            with torch.autocast(**AMP):
                fake_ab = G(grey).float()
            fake = lab_to_rgb(torch.cat([L, fake_ab], 1))

        if train_g:
            D.requires_grad_(False)
            with torch.autocast(**AMP):
                verdict = D(fake)
                loss_p = perceptual(fake, real)
            loss_l1, loss_adv = F.l1_loss(fake_ab, ab), bce(verdict.float(), torch.ones_like(verdict, dtype=torch.float32))
            opt_g.zero_grad()
            scale_g.scale(0.1 * loss_l1 + 5 * loss_p.float() + loss_adv).backward()
            scale_g.step(opt_g)
            scale_g.update()
            D.requires_grad_(True)
            with torch.no_grad():
                for avg, now in zip(ema.parameters(), G.parameters()):
                    avg.lerp_(now, 0.001)
                for avg, now in zip(ema.buffers(), G.buffers()):
                    avg.copy_(now)

        with torch.autocast(**AMP):
            on_real, on_fake = D(real), D(fake.detach())
        loss_d = bce(on_real.float(), torch.ones_like(on_real, dtype=torch.float32)) + bce(on_fake.float(), torch.zeros_like(on_fake, dtype=torch.float32))
        opt_d.zero_grad()
        scale_d.scale(loss_d).backward()
        scale_d.step(opt_d)
        scale_d.update()
        step += 1

        if step % 50 == 0 or step == args.steps:
            speed = (step - first) / (time.time() - started)
            g = f"l1 {loss_l1:.2f}  perceptual {loss_p:.3f}  adv {loss_adv:.2f}  " if train_g else ""
            print(f"step {step}/{args.steps}  {g}D {loss_d:.2f}  {speed:.2f} steps/s  {(args.steps - step) / speed / 60:.0f} min left", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            tmp = last.with_suffix(".tmp")  # a disconnect mid-write must not destroy the previous checkpoint
            torch.save({"step": step, **{name: part.state_dict() for name, part in saved.items()}}, tmp)
            tmp.replace(last)
            torch.save(ema.state_dict(), args.out / "finetuned.pt")  # usable even if the session ends early
            score(step)


if __name__ == "__main__":
    main()
