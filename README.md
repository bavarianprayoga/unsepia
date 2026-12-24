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
| **Landscapes:** colorfulness compared with the real photos | 49% | 82% |
| Pixels with a clearly wrong color | 13.2% | 10.9% |
| PSNR | 22.6 dB | 23.3 dB |
| **Everyday photos:** colorfulness compared with the real photos | 49% | 95% |
| Pixels with a clearly wrong color | 15.8% | 10.6% |
| PSNR | 21.5 dB | 22.7 dB |

Scored on 40 random photos from the original project's landscape dataset and 40 from COCO val2017. The U-Net has an advantage on the landscapes, because it was trained on most of that dataset. The original app, notebook and weights are kept under the [`v1` tag](https://github.com/bavarianprayoga/unsepia/tree/v1).

## Fine-tuning

Landscapes are where DDColor has the most room to improve: seas come out muted, green forests turn teal, and the colors are 18% weaker than in the real photos. `training/finetune.py` turns it into a landscape specialist. It trains on 90,000 landscapes from [LHQ](https://github.com/universome/alis), plus 40,000 everyday photos so the model doesn't forget the rest.

Open `training/colab.ipynb` in Google Colab with a T4 GPU and run the cells. It scores landscapes and everyday photos separately before and during training, then exports a new `model.onnx` for the site. The site still uses the original DDColor weights.

## Limits

The colors are a guess. The model can't know whether a jacket was red or blue, and blurry or nearly empty photos go wrong most often.

## Credits

- [DDColor](https://github.com/piddnad/DDColor) by Kang et al., ICCV 2023, Apache-2.0
- [mberkay0/image-colorization](https://github.com/mberkay0/image-colorization), the inspiration for the original project
- Example photos by Ansel Adams, Marjory Collins, Detroit Publishing Co. and Harris & Ewing, all in the public domain
- [Plus Jakarta Sans](https://github.com/tokotype/PlusJakartaSans), SIL Open Font License
