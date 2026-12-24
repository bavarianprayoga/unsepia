# Unsepia

Turns black and white photos into color ones, entirely in your browser. There is no server, and your photo never leaves your device.

**Try it: https://bavarianprayoga.dev/unsepia/**

| Before | After |
|---|---|
| ![The Tetons and the Snake River in black and white](web/samples/tetons.jpg) | ![The same photo, colorized](web/samples/tetons-color.jpg) |
| ![The Flatiron Building in black and white](web/samples/flatiron.jpg) | ![The same photo, colorized](web/samples/flatiron-color.jpg) |

## Run it

The site is plain HTML, CSS and JavaScript in `web/`, with no build step:

```
python3 -m http.server -d web
```

Then open http://localhost:8000. The first photo downloads the model (56 MB), and the browser keeps it after that. A photo takes about 15 to 20 seconds on a single CPU core. Browsers with WebGPU use the graphics card instead.

## How it works

1. The photo is split into lightness and color (CIE Lab). Only the lightness goes to the model, at 512×512.
2. [DDColor-tiny](https://github.com/piddnad/DDColor) predicts the two color channels.
3. The predicted color is scaled up and laid over the photo's own full-resolution lightness, so no detail is lost.

`web/model.onnx` stores its weights as 8-bit integers but calculates in 32-bit floats. That keeps the download small and works on GPUs without 16-bit shader support.

## Why it was rebuilt

This started as a deep learning course project: a ResNet-18 U-Net trained on 4,300 landscapes. Its results came out sepia. It was trained with an L1 loss, and when a leaf could be green, yellow or red, the safest answer under L1 is the brown in between. It had also never seen anything but landscapes.

| | ResNet-18 U-Net | DDColor-tiny |
|---|---|---|
| Colorfulness compared with the real photo, 12 everyday photos | 52% | 81% |
| PSNR, same photos | 21.6 dB | 23.4 dB |
| Colorfulness compared with the real photo, 4 landscapes | 69% | 127% |
| PSNR, same landscapes | 23.1 dB | 23.5 dB |

This is a small test: the first 12 images of COCO val2017 and 4 landscapes from the original project. The original app, notebook and weights are kept under the [`v1` tag](https://github.com/bavarianprayoga/unsepia/tree/v1).

## Fine-tuning

DDColor sometimes invents colors, such as a red sea in a blurry photo. It was trained on targets boosted by 20% with a loss that rewards vivid output. `training/finetune.py` continues training without either, on everyday photos and landscapes.

Open `training/colab.ipynb` in Google Colab with a T4 GPU and run the cells. It scores the model before and after, then exports a new `model.onnx` for the site.

## Limits

The colors are a guess. The model can't know whether a jacket was red or blue, and blurry or nearly empty photos go wrong most often.

## Credits

- [DDColor](https://github.com/piddnad/DDColor) by Kang et al., ICCV 2023, Apache-2.0
- [mberkay0/image-colorization](https://github.com/mberkay0/image-colorization), the inspiration for the original project
- Example photos by Ansel Adams, Marjory Collins, Detroit Publishing Co. and Harris & Ewing, all in the public domain
- [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), SIL Open Font License
