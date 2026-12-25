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
2. A [DDColor-tiny](https://github.com/piddnad/DDColor) model, fine-tuned for this project, predicts the two color channels. The page strengthens them by 10%.
3. The predicted color is scaled up and laid over the photo's own full-resolution lightness, so no detail is lost.

`web/model.onnx` stores its weights as 8-bit integers but calculates in 32-bit floats. That keeps the download small and works on GPUs without 16-bit shader support.

## Why it was rebuilt

This started as a deep learning course project: a ResNet-18 U-Net trained on 4,300 landscapes. Its results came out sepia. It was trained with an L1 loss, and when a leaf could be green, yellow or red, the safest answer under L1 is the brown in between. It had also never seen anything but landscapes.

| | Original U-Net | DDColor-tiny | Unsepia |
|---|---|---|---|
| **Landscapes:** colorfulness compared with the real photos | 53% | 86% | **87%** |
| Pixels with a clearly wrong color | 9.7% | 8.0% | **6.7%** |
| PSNR | 23.1 dB | 23.4 dB | **24.1 dB** |
| **Everyday photos:** colorfulness compared with the real photos | 52% | **94%** | 91% |
| Pixels with a clearly wrong color | 18.1% | 11.0% | **9.3%** |
| PSNR | 21.8 dB | 23.2 dB | **23.9 dB** |

Scored on 95 photos from the original project's landscape dataset and 95 from COCO val2017. Neither dataset was used for the fine-tuning, but LHQ wasn't checked for copies of the same landscapes. The U-Net has an advantage on the landscapes, because it was trained on most of that dataset. `training/score.py` repeats the comparison, and `training/scores.csv` has the scores of every photo.

The original app, notebook and weights are kept under the [`v1` tag](https://github.com/bavarianprayoga/unsepia/tree/v1).

## Fine-tuning

Plain DDColor makes typical mistakes on landscapes: green forests turn teal, distant mountains turn green and skies pick up purple tints. `training/finetune.py` trains it further on 90,000 landscapes from [LHQ](https://github.com/universome/alis), plus 40,000 everyday photos from COCO so it doesn't forget the rest. It uses the photos' true colors, with perceptual and adversarial losses to avoid the sepia problem.

Old scans are rarely clean, and plain DDColor washes badly worn ones in orange or yellow. So 30% of the training photos were blurred, faded, stained and covered in grain first. On 573 test photos aged the same way, the share of clearly wrong pixels (before the 10% boost below) fell from 26.3% to 10.0% on landscapes and from 20.8% to 9.2% on everyday photos. The gain is smaller for damage the training didn't include. On the 190 photos from the table, aged with scratches, dust and dark corners as well, 11.7% of pixels were clearly wrong (boost included), against 16.2% for plain DDColor and 12.5% for an earlier version trained on clean photos only. That last gap is small enough to be chance. `training/score.py` runs this test too.

The fine-tuned model is more accurate but paler: 78% colorfulness on landscapes. Strengthening its colors by 10% brings it level with plain DDColor and keeps it ahead.

To repeat it, open `training/kaggle.ipynb` on Kaggle with two T4 GPUs and choose Save & Run All. It takes about 3 hours and trains two versions, with 30% and 60% worn photos. The site uses the 30% one, which did better on clean photos. The saved copy shows the scores and pictures from this run, for the same 573 test photos. `training/colab.ipynb` holds the earlier version for Google Colab, with the scores and pictures from its run.

## Limits

The colors are a guess. The model can't know whether a jacket was red or blue, and blurry or nearly empty photos go wrong most often.

## Credits

- [DDColor](https://github.com/piddnad/DDColor) by Kang et al., ICCV 2023, Apache-2.0
- [mberkay0/image-colorization](https://github.com/mberkay0/image-colorization), the inspiration for the original project
- Example photos by Ansel Adams, Marjory Collins, Detroit Publishing Co. and Harris & Ewing, all in the public domain
- [Plus Jakarta Sans](https://github.com/tokotype/PlusJakartaSans), SIL Open Font License
