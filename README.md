# PixelOpt

[![tests](https://github.com/XSHRADER/PixelOpt/actions/workflows/tests.yml/badge.svg)](https://github.com/XSHRADER/PixelOpt/actions/workflows/tests.yml)

Compresses an image to a file size you choose. It tries several resolutions,
formats (JPEG, WebP, PNG) and quality settings, measures each result with SSIM,
and keeps the best one that fits. It can also denoise or enhance the image
first. There is a Streamlit app and a command line tool.

## Running it

```bash
python launch.py
```

This creates `.venv`, installs the requirements, runs a short self-test and
opens the app. On Windows you can double-click `launch_app.bat`; on macOS or
Linux use `./launch.sh`. To start it by hand:

```bash
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Command line:

```bash
pip install -e .

pixelopt photo.jpg --target 200                           # at most 200 KB
pixelopt photo.jpg --min-ssim 0.98                        # smallest file with SSIM >= 0.98
pixelopt *.jpg --target 150 --out-dir web/ --format webp
pixelopt noisy.jpg --target 80 --enhance auto
```

`pixelopt --help` lists the other options.

## The app

| page | what it does |
|---|---|
| Optimize | compress to a size or to a minimum quality, and compare before and after at up to 4:1 |
| Form photo | exact pixel dimensions and a size range, for upload forms |
| Batch | the same settings for many files, with a ZIP and a CSV report |
| Objects | list what is in a photo, remove one thing, and fill the gap |

The Optimize page can also show where the compression damage is, and plot
quality against file size.

## How it works

1. **Resolution.** Scaling by `r` leaves `bpp / r²` bits for each pixel, so the
   starting scale is `sqrt(bpp / 0.55)`, at most 1. The steps on either side and
   full resolution are tried as well.
2. **Quality.** File size grows roughly exponentially with the quality setting,
   so it interpolates on log size between two test encodes. That takes about
   three encodes per candidate.
3. **Choice.** Candidates are ranked by SSIM, not by how much of the size limit
   they use. On a detailed image the two rankings differ by 9% SSIM.

If the original already fits, it is kept and only its metadata (EXIF, GPS) is
removed. Enhancement runs before compression, so two figures are reported:
*fidelity* is what the encoder lost, and *drift* is what the enhancement
changed. [ARCHITECTURE.md](ARCHITECTURE.md) has the details.

## Results

The 24 photos of the [Kodak set](https://r0k.us/graphics/kodak/) (768×512) at
four target sizes. *Reachable* counts the photos that could fill the target; the
others reached maximum quality below it.

| target | at or under | reachable | median size | median error | SSIM median (worst) | PSNR median |
|---|---|---|---|---|---|---|
| 25 KB | 24/24 | 24 | 24.7 KB | 1.3% | 0.903 (0.719) | 33.4 |
| 50 KB | 24/24 | 24 | 49.1 KB | 1.8% | 0.947 (0.867) | 37.3 |
| 100 KB | 24/24 | 21 | 97.2 KB | 2.3% | 0.981 (0.963) | 42.6 |
| 200 KB | 24/24 | 1 | 135.8 KB | – | 0.989 (0.985) | 45.5 |

All 96 outputs were at or under the target. The 70 reachable ones were a median
of 1.9% below it, and 10.4% at worst. To repeat this, download the photos and run
`python benchmark.py --images <folder> --targets 25 50 100 200`. Without
`--images` it uses four generated test images.

### Denoising first

SSIM against the clean image, when a noisy one is denoised before compression:

| noise (sigma) | 40 KB | 80 KB | 160 KB |
|---|---|---|---|
| 8 | +6.2% | +20.5% | +32.2% |
| 16 | +30.9% | +80.1% | +132.3% |
| 28 | +110.8% | +282.4% | +383.5% |

Noise takes many bytes to store, so removing it leaves more for the picture. The
*Auto* setting estimates the noise and leaves clean images alone.

### Compared with the first version

The first version used a CatBoost model to predict the resize factor and the
quality, then searched every resize step anyway and kept the largest file under
the limit. The prediction never changed the result, so it was replaced by the
method above.

| case | before | after |
|---|---|---|
| high detail, 100 KB | SSIM 0.524 | 0.585 |
| high detail, 200 KB | SSIM 0.612 | 0.705 |
| high detail, 500 KB | SSIM 0.902 | 0.967 |
| encodes per run (mean) | 69 | 20.4 |

## Form photos

Application forms often ask for something like a 200 × 230 JPEG between 20 and
50 KB. The crop follows a detected face, or the most detailed area. Some sites
count a KB as 1000 bytes and others as 1024, so the limits are set to pass
both. If an image is too simple to reach the minimum size, it is padded with
JPEG comment bytes, and the app says how many. The presets are common sizes, not
official requirements.

## Objects page

Florence-2 names what is in the photo, SAM 2.1 outlines the selected object, and
the gap is filled twice: with OpenCV inpainting, and with SDXL or SD 1.5. A
vision model in Ollama can suggest what was behind the object. Everything runs
locally.

It needs extra packages and about 10 GB of models. The generated fill needs an
NVIDIA GPU; it was tested on an 8 GB RTX 4060 laptop, where SDXL takes 21 s.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-vision.txt
```

The generated fill is a guess at what was there. `benchmark_vision.py` hides
regions whose pixels are known and scores both fills. The generated one scored
higher on four of eight. On one it painted a rocket into empty sky, because the
description mentioned a rocket.

## Limitations

- SSIM is computed on brightness only, so colour damage is not measured.
- 0.55 bits per pixel is one constant for every kind of image.
- Large images are slow: about 17 s for 12 MP in size mode, and 30 to 60 s in
  quality mode.
- AVIF and JPEG XL are not supported.

## Tests

```bash
python -m unittest discover -s tests
```

CI also starts the app once. The Objects models are too large for CI, so the
tests cover the code around them.

## License

[MIT](LICENSE)
