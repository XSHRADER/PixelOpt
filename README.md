# PixelOpt — search-based image enhancement and compression

[![tests](https://github.com/XSHRADER/PixelOpt/actions/workflows/tests.yml/badge.svg)](https://github.com/XSHRADER/PixelOpt/actions/workflows/tests.yml)

Fit an image into a byte budget at the highest measured quality. PixelOpt
chooses an output resolution, an encoder (JPEG, WebP or lossless PNG) and a
quality setting, optionally cleans the image up first, and verifies every
choice with SSIM rather than assuming it.

## Enhancement, and why it belongs before the encoder

**Denoising pays for itself.** Noise is incompressible high-frequency data —
the most expensive thing an encoder can be asked to store. Measured against a
clean ground truth that neither pipeline ever saw, denoising before compression
improved SSIM in **9 of 9 tested conditions**:

| noise (sigma) | 40 KB budget | 80 KB | 160 KB |
|---|---|---|---|
| 8 | +6.2% | +20.5% | +32.2% |
| 16 | +30.9% | +80.1% | +132.3% |
| 28 | +110.8% | +282.4% | +383.5% |

The effect gets *stronger* at larger budgets, which is backwards until you see
why: a generous budget lets the encoder faithfully reproduce the noise, while a
tight one discards it as a side effect. Compression was accidentally denoising
at low bitrates, and doing it deliberately is strictly better. End to end on a
noisy photo at 80 KB, fidelity went **0.692 → 0.983**.

**Auto mode measures rather than guesses.** Immerkaer noise estimation picks
the filter strength, and does nothing at all below a threshold. It deliberately
never touches contrast, white balance or saturation — those change how a
photograph is meant to look, which is the photographer's call, not the tool's.

Sharpening is the counterpart: it *adds* high-frequency detail the encoder then
has to store. Worth it after a downscale, which softens edges, but not free.

### The metric had to split first

The old design measured quality as SSIM against the image the compressor was
handed. Enhancement deliberately changes that image, so sharing one reference
would have made the metric punish the enhancement and the search fight it.

```
original ──enhance──> reference ──compress──> output
             │                        │
             │                        └── fidelity: SSIM(reference, output)
             │                            what the ENCODER lost
             └── drift: SSIM(original, reference)
                 what the ENHANCEMENT changed
```

Drift is not an error — a large drift on a noisy photo is the denoiser doing
its job — but it is also what overprocessing looks like, so both are reported.

## How it decides

**Resolution comes from arithmetic, not a guess.** After downscaling by `r` the
image has `r² · N` pixels, so an encoder given a fixed byte budget works at
`bpp / r²`. Solving for the rate we actually want gives `r = sqrt(bpp / 0.55)`,
capped at 1.0. Below roughly 0.35 bpp a block-transform codec spends its whole
budget on artefacts and downscaling first preserves more real detail than the
lost resolution costs; above roughly 0.5 bpp full resolution always wins.

**Quality is solved, not searched.** Encoded size is monotonic in the quality
setting and roughly exponential in it, so interpolating between two bracketing
probes on log-size converges in about three encodes per candidate.

**The winner is measured.** The seed resolution, its two neighbours and full
resolution are each encoded in both formats, and SSIM picks the survivor.
"Largest file under the budget" is not the same thing as "best-looking file
under the budget" — on a high-detail image those two answers differ by 9% SSIM
at the same byte count.

Full resolution is always tried even when the bpp rule says to shrink: the rule
assumes the image needs 0.55 bpp, but an easily compressed one needs far less
and often fits the budget untouched.

## Measured results

### On real photographs

The 24 photos of the [Kodak test set](https://r0k.us/graphics/kodak/) (768×512),
each compressed to four target sizes. "Reachable" counts the photos that could
fill the target at all; the rest hit maximum quality first.

| target | at or under | reachable | median size | median error | SSIM median (worst) | PSNR median |
|---|---|---|---|---|---|---|
| 25 KB | 24/24 | 24 | 24.7 KB | 1.3% | 0.903 (0.719) | 33.4 |
| 50 KB | 24/24 | 24 | 49.1 KB | 1.8% | 0.947 (0.867) | 37.3 |
| 100 KB | 24/24 | 21 | 97.2 KB | 2.3% | 0.981 (0.963) | 42.6 |
| 200 KB | 24/24 | 1 | 135.8 KB | – | 0.989 (0.985) | 45.5 |

**All 96 runs landed at or under target.** On the 70 reachable ones the output
was a median 1.9% below the target (mean 2.6%, worst 10.4%). The 200 KB row
mostly shows the quality ceiling, not targeting. Across all 96 runs the median
was 25 encoder calls. The photos are not in this repository; download them and run
`python benchmark.py --images <folder> --targets 25 50 100 200`.

### On generated stress images

`python benchmark.py` runs four 1200×1200 test images across five target sizes.

| image | target | actual | error | SSIM | PSNR | vs PNG | encodes |
|---|---|---|---|---|---|---|---|
| high detail | 25 KB | 24.5 KB | −1.9% | 0.446 | 21.4 | 159.3x | 25 |
| high detail | 50 KB | 48.6 KB | −2.9% | 0.476 | 21.6 | 80.4x | 34 |
| high detail | 100 KB | 98.9 KB | −1.1% | 0.585 | 22.0 | 39.5x | 21 |
| high detail | 200 KB | 198.1 KB | −1.0% | 0.705 | 23.1 | 19.7x | 25 |
| high detail | 500 KB | 495.0 KB | −1.0% | 0.967 | 32.0 | 7.9x | 23 |
| near-flat | 25 KB | 23.0 KB | −8.0% | 0.990 | 50.3 | 34.8x | 26 |

**All 20 runs landed at or under target**, with a median error of 1.5% (mean
2.6%) on the six reachable ones above. Median SSIM 0.995, median 22 encoder
calls per run.

The "vs PNG" column compares against a lossless PNG of the same image, not
against raw RGB bytes. That distinction matters: measuring against raw RGB is
what let an earlier version of this table advertise 46x. Only 10 of the 20 runs
beat PNG at all — on synthetic gradients and glyph-like art, a lossless encoder
is simply the better tool, and the benchmark now says so instead of hiding it
behind an inflated baseline.

Fourteen of the twenty runs are omitted above because their target was
**unreachable**: at full resolution and maximum quality the encoder simply
cannot produce more bytes. The gradient (22.0 KB) and edges/text (10.0 KB)
images come out as lossless PNG at every target. A near-flat image tops out at 23.9 KB, so asking for
500 KB cannot produce 500 KB. Those runs return the maximum-fidelity encoding
available and the benchmark reports them separately rather than counting them
as error. Undershooting there is a property of the image, not a miss.

These images deliberately cover cases that stress a compressor differently, so
their absolute SSIM/PSNR figures are only meaningful relative to one another. The low SSIM on the high-detail image is expected — dense
high-frequency noise is what a lossy codec discards first.

### What changed, and what it bought

The previous version predicted resize and quality with a CatBoost regressor,
then swept the entire resize grid and kept whichever encoding used the most
bytes under the budget.

Two problems. The model could not change the output: the search explored every
grid point regardless of the prediction and ranked the results by a criterion
that never referenced it, so three different predictions produced byte-identical
files. And "most bytes under budget" is not a quality criterion.

Replacing it with the bpp rule, log-size interpolation and SSIM ranking, on the
same test images and targets:

| case | before | after | change |
|---|---|---|---|
| high detail @ 100 KB | 0.524 | 0.585 | +11.6% SSIM |
| high detail @ 200 KB | 0.612 | 0.705 | +15.2% SSIM |
| high detail @ 500 KB | 0.902 | 0.967 | +7.2% SSIM |
| edges/text @ 100 KB | 0.988 @ 99.6 KB | 1.000 @ 10.0 KB | lossless, 10× smaller |
| near-flat @ 100 KB | 0.990 @ 91.7 KB | 0.990 @ 23.9 KB | same, 3.8× smaller |
| encoder calls per run (mean) | 69 | 20.4 | 3.4× fewer |

The dependency footprint went with it: CatBoost, scikit-learn, joblib, pandas
and matplotlib are all gone, along with a 3 MB committed model file.

## Features

- Denoises, sharpens, white-balances, levels and adjusts contrast before
  encoding, with an auto mode driven by a noise measurement.
- Reports fidelity and drift separately, so enhancement and compression are
  never conflated.
- Picks output resolution from the bits-per-pixel budget in closed form.
- Solves encoder quality by interpolation on log file size.
- Encodes JPEG (progressive and optimized), WebP and lossless PNG, keeping
  whichever scores highest at the same budget. On glyph-like art PNG returns
  2.8 KB at SSIM 1.0 where the lossy path produced 23.5 KB.
- Plots quality against budget and marks the knee, so a size can be chosen
  from evidence instead of guessed.
- Ranks candidates by measured SSIM instead of file size.
- Honours EXIF orientation, so portrait photos are not returned sideways.
- Composites transparency onto white instead of silently dropping the alpha.
- Reports SSIM, PSNR and MSE against the original at full resolution.
- Hands the download button the exact bytes that were measured.
- Form photo mode: exact dimensions, a size range that holds under both
  kilobyte readings, and a crop that follows a face or the detail.
- Batch mode in the app, with failures isolated and a ZIP plus CSV report.
- A full-resolution damage heatmap and damaged-area measurement.
- An Objects page that names what is in a photo, outlines the thing you pick and
  removes it, with a classical fill beside a locally generated prediction of
  what was behind it.
- A Streamlit workbench — controls beside the result, on a mid-gray theme so
  the surround does not change how compressed images look — plus a batch CLI
  and a reproducible benchmark.

## Quality target mode

The size search answers "how good can this be in N KB". Quality target mode
answers the other question: *the smallest file that still has SSIM ≥ 0.98*.
Pick **Quality target** under Goal in the app, or pass `--min-ssim` to the CLI.

```bash
pixelopt photo.jpg --min-ssim 0.98
```

For each encoder the search walks resolutions downward from full size, and at
each one looks for the lowest quality setting that meets the target,
interpolating on the scores rather than sweeping. Every probe is scored on
128-pixel tiles taken at full resolution, and the winner is checked again on
the whole image with the same metric the result reports. Lossless PNG always
meets any target, so under Auto a result always exists; with a restricted
encoder an unreachable target is reported rather than hidden.

Scoring on a downscaled copy was tried first and abandoned. Shrinking both
images smooths the compression damage away before SSIM can see it, so
downscaled candidates passed the cheap check and failed the real one. On a
12 MP image that cost 50 full-size corrections and 240 seconds; full-resolution
tiles need one check. Large images are still the slow case — about 30–60 s at
12 MP, against roughly 17 s in size mode — mostly spent encoding WebP at full
resolution.

## Keeping originals that already fit

Re-encoding a JPEG that is already under budget loses detail a second time
(generation loss) to save bytes nobody asked to save. So when nothing needs to
change the pixels and the upload already fits, PixelOpt returns the upload
itself — rewritten losslessly to remove EXIF, GPS location, XMP and comments,
with the compressed image data copied byte for byte and the colour profile
kept.

Two checks keep that safe. The stripped file is decoded and compared with the
reference pixel for pixel, and anything that does not match exactly is
refused — which also catches a phone photo whose EXIF orientation flag rotates
it, since stripping the flag would turn it sideways; that file is re-encoded
upright as before. And transparent or animated files are never passed
through. In quality target mode the original competes on size: it is exact,
so it wins whenever it is also the smallest file that meets the target, or
when no re-encode reaches the target at all. `--always-reencode` turns this
off.

## Form photo mode

Upload forms ask for things a general compressor never handles: *a JPEG of
exactly 200 × 230 pixels, between 20 and 50 KB*. Form photo mode meets that.

- **Exact dimensions.** The crop anchors on a detected face, or on the most
  detailed region, rather than blindly taking the centre. "Fit on white" keeps
  everything, which is safer for signatures.
- **A size range, not just a ceiling.** Portals disagree on whether a KB is
  1000 or 1024 bytes, which is a common reason for a rejected upload. The limits
  are applied so the file passes under *both* readings: the maximum in 1000-byte
  KB, the minimum in 1024-byte KB.
- **Honest padding.** An image too simple to reach the minimum even at quality
  100 is padded with JPEG comment bytes. The pixels are untouched, and the app
  reports exactly how many bytes were added.
- **Portal-safe output.** Baseline (not progressive) JPEG, optional grayscale,
  and the DPI written into the file.

Presets cover an application photo, signature, passport 35 × 45 mm, a 2 × 2 in
square and a profile thumbnail. They are common sizes, not any organisation's
official specification.

## Batch mode

Upload many images, apply one set of settings — a target size or a form
preset — and download a ZIP plus `report.csv`. A corrupt file is recorded and
the rest carry on. `photo.png` and `photo.jpg` get distinct output names, not
one silently overwriting the other. The ZIP holds exactly the bytes the report
describes.

## Damage heatmap

A single SSIM number cannot say *where* quality was lost: the same 0.97 can be
damage spread thinly everywhere or a ruined face on an otherwise clean frame.
SSIM is the mean of a local similarity map, so PixelOpt keeps the map. The
viewer overlays it (brighter = more loss), outlines the worst region, and
reports the **damaged area**: the share of the frame whose local SSIM fell below
0.9, roughly where damage becomes visible at 1:1.

The map is measured at full resolution. Downscaling first averages the
artefacts away before SSIM can see them: on a faded scan the damaged share read
86% at full resolution, 52% after a barely visible downscale, and 0.4% at
400k pixels, all for the same file.

## Objects page

Upload a photo and PixelOpt names what is in it, outlines the thing you pick,
and fills the gap it leaves in two ways. Everything runs on your own computer;
nothing is sent anywhere.

| step | model | what it does |
|---|---|---|
| name | Florence-2 | describes the scene and lists objects by name; also finds a name you type |
| outline | SAM 2.1 | turns the chosen object's box into an exact mask |
| suggest | a vision model served by Ollama, if you run one | proposes what the object is attached to or hiding |
| fill, classical | OpenCV (Telea) | carries the surrounding colours inwards |
| fill, generated | SDXL inpainting, or SD 1.5 | paints what the description says is there |

**The generated fill is a prediction, not a recovery.** Remove a tree's leaves
and it paints a bare tree joined to the real trunk, but the camera never saw
those branches, and asking again gives a different, equally plausible set. The
page says so next to every generated result.

Only the hole changes. A diffusion model repaints its whole canvas slightly,
so its answer is composited back through the mask, and the tests check that
every pixel outside it is identical to the input.

### What it costs, measured

On an 8 GB RTX 4060 laptop GPU:

| step | time | peak GPU memory |
|---|---|---|
| name the scene (Florence-2) | 3.4 s caption, under 1 s per detection | 1.8 GB |
| outline (SAM 2.1) | 1.0 s | 1.3 GB |
| suggest (qwen2.5vl:7b through Ollama) | 10-30 s, mostly loading the model | about 6 GB, released after each answer |
| generated fill, SDXL | 21 s, 38 s the first time | 5.4 GB |
| generated fill, SD 1.5 | 6 s, 10 s the first time | 2.5 GB |
| classical fill | 0.6 s | none |

The models do not fit on the card together, so only one large model is on the
GPU at a time: Florence-2 and SAM 2.1 move to main memory before a fill model
runs, and Ollama is asked to unload after each answer.

### How good is it, measured

A removal on a real photo cannot be scored, because nobody knows what was
behind the object. `python benchmark_vision.py` runs the test the other way
round: it hides a region whose true pixels are known, fills it both ways, and
scores each fill against the truth, inside the hole only.

| image | hole | classical PSNR / SSIM | generated PSNR / SSIM |
|---|---|---|---|
| astronaut | 3.3% | 16.04 / 0.396 | 16.26 / 0.460 |
| astronaut | 2.1% | 20.88 / 0.831 | **30.60** / 0.863 |
| coffee | 2.2% | 15.86 / 0.472 | 15.37 / 0.466 |
| coffee | 1.4% | 18.13 / 0.607 | 21.13 / 0.775 |
| chelsea | 2.3% | 23.29 / 0.413 | 21.35 / 0.332 |
| chelsea | 1.4% | 21.44 / 0.439 | 19.64 / 0.339 |
| rocket | 2.3% | 26.33 / 0.835 | 29.93 / 0.927 |
| rocket | 1.4% | **42.43** / 0.982 | 9.72 / 0.429 |

The generated fill wins four holes and loses four. Two things explain that,
and both are worth knowing before trusting either number:

- **It invents.** The last row is a patch of empty sky. The description
  mentioned a rocket, so the model painted one there; the classical fill
  painted sky and was nearly perfect. A generative model fills a hole with
  what the words say, whether or not it was there.
- **Pixel metrics reward blur.** PSNR and SSIM measure closeness on average,
  and a smooth smear is closer on average than a sharp, plausible, different
  texture. On the cat's fur the classical fill scores higher and looks worse.
  This is the perception-distortion trade-off; no learned perceptual metric is
  included, so judge fur and foliage by eye.

### Setting it up

The page needs libraries the rest of PixelOpt does not, so they are a separate
install. Install the GPU build of PyTorch first, or pip fetches the CPU one:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-vision.txt
```

The first use downloads about 10 GB of model weights. Without these libraries
the page shows the commands above and the rest of the app is unaffected.
Without a CUDA GPU, naming and outlining run on the CPU and only the classical
fill is offered. Without Ollama, you type the description yourself.

## Project layout

- `pixelopt/adaptive_compressor.py` — the search and the encoding pipeline.
- `pixelopt/enhance.py` — enhancement operations and noise measurement.
- `pixelopt/pipeline.py` — enhance-then-compress, and the two-reference split.
- `pixelopt/forms.py` — form photo mode: framing, both KB readings, padding.
- `pixelopt/analysis.py` — the damage map, its summary and the heatmap.
- `pixelopt/batch.py` — running a job over many files, ZIP and CSV export.
- `pixelopt/image_features.py` — loading, content statistics, quality metrics.
- `pixelopt/cli.py` — command-line entry point.
- `pixelopt/vision/` — the Objects page's engine: naming, outlines, the two
  fills, the local-model client, model loading and scoring.
- `app.py` — Streamlit entry point: theme, styling, top navigation.
- `app_pages/` — the Optimize, Form photo, Batch and Objects pages.
- `app_shared.py` — cached Streamlit helpers shared by the pages.
- `ui_components.py` — page header, intro cards, workbench layout, count-up
  metrics, range meter and the slide / flicker / heatmap comparison viewer
  (Components v2).
- `benchmark.py` — reproducible measurements behind the compression table.
- `benchmark_vision.py` — the hide-and-restore measurement of the two fills.
- `tests/` — unit tests for the engine and the launcher, and a smoke test that
  every page renders.

[ARCHITECTURE.md](ARCHITECTURE.md) covers how the search works and why, and
what to know before changing it.

## Command line

```bash
pip install -e .

pixelopt photo.jpg --target 200
pixelopt *.jpg --target 150 --out-dir web/ --format webp
pixelopt scan.png --target 300 --enhance scan
pixelopt noisy.jpg --target 80 --enhance auto
```

Enhancement presets are `none`, `photo`, `scan`, `screenshot`, `vivid`, plus
`auto`. Individual flags (`--denoise`, `--sharpen`, `--contrast`,
`--saturation`, `--white-balance`, `--auto-level`) layer on top of a preset.

Without installing, `python -m pixelopt` works the same way from a clone.

```text
target 60 KB

texture.png       1970.3K ->    57.0K  WEBP     900x900   SSIM 0.582   34.5x smaller
glyphs.png           7.6K ->    37.7K  WEBP     900x900   SSIM 0.994   LARGER than input
blobs.png         1240.9K ->    59.9K  JPEG     900x900   SSIM 0.976   20.7x smaller
```

Output never exceeds the target, but re-encoding a file that already fits can
make it bigger — a lossless PNG of flat or glyph-like art beats any lossy
encoder — so the CLI says so rather than reporting "0.2x smaller". Existing
files are skipped unless you pass `--overwrite`, and a failure on one input does
not abort the batch.

## Quick start

1. Open a terminal in the project folder.

2. Launch it — one command does everything:

   ```bash
   python launch.py
   ```

   On Windows you can double-click `launch_app.bat`; on macOS or Linux run
   `./launch.sh`. The launcher checks Python, creates or reuses `.venv`,
   installs dependencies only when `requirements.txt` changes, runs an engine
   self-test, picks a free port, waits until the app answers its health check,
   opens your browser, and restarts PixelOpt if it crashes. Running it again
   while PixelOpt is up just reopens the existing instance.

   | option | what it does |
   |---|---|
   | `--check` | run every test suite before launching |
   | `--once --no-browser` | launch, confirm it is healthy, shut down — a smoke test |
   | `--port 8600` | preferred port; the next free one is used if it is busy |
   | `--reinstall` | reinstall dependencies even if unchanged |
   | `--install-autostart` | start PixelOpt when you log in (Windows, Linux) |
   | `--remove-autostart` | undo that |

   Logs go to `logs/`. If anything fails, the launcher stops at that stage and
   prints the reason and the last lines of the log.

   Or run manually:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501
   ```

3. Open the browser at `http://127.0.0.1:8501`. The top navigation switches
   between **Optimize**, **Form photo** and **Batch**.

4. Upload an image, choose the target output size in KB, and pick a format
   and enhancement preset (or leave both on Auto).

5. Compare the result against the reference with the divider, **zooming to 1:1
   or past it** — at fit-to-screen a 200 KB and a 500 KB encode of the same
   photo look identical, so a comparison that cannot zoom proves nothing.

6. Optionally measure the budget curve to see where the knee is, then
   download.

There is no training step and no model file — the app runs straight from a
clone.

## Execution flow

```text
User uploads image
       ↓
app.py  (EXIF-corrected load, transparency warning)
       ↓
AdaptiveImageCompressor.compress()
       ↓
seed_resize()  — resolution from the bits-per-pixel budget
       ↓
_best_quality()  — quality by interpolation on log-size, per candidate
       ↓
SSIM ranking across resolutions and formats
       ↓
SSIM / PSNR / MSE measured on the winner at full resolution
       ↓
Resized and compressed outputs shown and downloadable
```

## Typical usage

- Upload a photo or product image.
- Choose a target size such as 200 KB.
- The compressor selects resolution, format and quality, and reports what the
  chosen settings actually cost in SSIM, PSNR and MSE.
- Download the resized file or the final compressed version.

## Future extensions

- AVIF and JPEG XL support.
- Chroma-aware quality metrics — SSIM is currently computed on luma only, so
  chroma artefacts are invisible to the ranking.
- Per-image tuning of the 0.55 bpp constant, which is a corpus-wide average.
- Responsive image sets with a generated `srcset` snippet.
- Face-aware budget allocation in the general search (form mode already
  crops around faces).
- A faster denoiser for very large images: non-local means costs ~0.85s at
  0.8 MP and scales with pixel count.
