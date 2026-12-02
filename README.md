# Ink Drawing

Turns a car photo into a black-and-white pen-and-ink drawing: a bold silhouette, thin pen lines, solid blacks, hand-style hatching, and an optional off-white paper finish. It exports both a PNG and a vector SVG.

The pipeline is procedural, with no image generation. Off-the-shelf models find and measure the car:
- [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) finds the car, people, and parts like headlights, grilles and badges.
- [SAM](https://huggingface.co/facebook/sam-vit-base) cuts out the car and anything you paint.
- [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) gives depth, which drives line weight and shading.

The pen work itself is plain OpenCV and NumPy.

## Examples

![Nova](docs/nova.jpg)
![Nova, side](docs/nova-side.jpg)
![Cadillac fin](docs/cadillac-fin.jpg)

**Whole-photo mode** (interiors, engine bays):

![Engine bay](docs/engine-bay.jpg)

**Clean vs Sketchy hatching:**

![Clean vs Sketchy](docs/styles.jpg)

## Install

**Mac (Apple Silicon):** double-click `Install.command`, then `Ink Drawing.command`.
**Windows (64-bit):** double-click `Install.bat`, then `Ink Drawing.bat`. On first run, SmartScreen may ask: More info → Run anyway.

The installer installs [uv](https://github.com/astral-sh/uv) if needed, creates a local `.venv`, and downloads the models (about 1.3 GB). Then double-click `Ink Drawing.command` and the tool opens in your browser. [README.txt](README.txt) has plain-English steps.

To install by hand instead:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py --open        # Windows: .venv\Scripts\python.exe app.py --open
```

## Use

- Drop in a photo. The first drawing takes about 25 s, and every slider change after that takes about 1 s.
- **Brush on the photo:**
  - **Red** erases.
  - **Green** keeps another object. It snaps to the whole object, so one stroke across a scooter is enough.
- **Style:**
  - **Clean** draws long, even hatching in large clusters, right-hand biased.
  - **Sketchy** draws short, scratchy stroke clusters.
- **Hide background:** draws the car only, plus anything you paint green.
- **Paper look:** a warm paper finish. You can also drop in a scan of your own paper under Pro options.
- **Fast:** for slower computers. Each new photo is analysed about 2–2.7× faster (on an i9-9900K CPU, 15–21 s instead of 36–44 s) with slightly less fine detail and no badge lettering. It's on by default on Windows PCs without an NVIDIA GPU. With an NVIDIA GPU the tool runs on the GPU automatically. Intel and AMD graphics aren't used: on typical laptop graphics they were slower than the CPU (see HANDOFF.md).
- **Pro options:** light direction, shading depth, hatch spacing and angle, outline weight, and mode (car only, car plus background, or the whole photo for interiors and engine bays).

From the command line:

```bash
python ink.py photo.jpg --paper --style clean -o out.png   # writes out.png and out.svg
python ink.py photo.jpg --paper --fast                     # faster analysis for slow computers
```

## How it works

See [HANDOFF.md](HANDOFF.md) for the full design notes, the tuning history and the TODO list.
