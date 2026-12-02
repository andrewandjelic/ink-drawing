# Photo → Ink Line Drawing (vehicles): Handoff

## Goal

Turn a photo of a vehicle into a black-and-white pen-and-ink style drawing. Reference styles: Cole Lamberts (@just_a_car_addict), Alex Hagelis (@futurethrilled), Paul Heaston (@paulheaston).

The target look:
- **Line weight:** a thick outer silhouette, thin interior lines (panel gaps, trim).
- **Solid blacks** for shadows, tires, wheel wells, window interiors, and the cast shadow under the car.
- **Hatching** for midtones only. Surfaces facing the light stay white paper.
- **Not overdetailed:** reflections, badges, most chrome trim, and textures are dropped. Keep only what identifies the vehicle (silhouette, headlights, grille pattern, wheels, character lines).

The end state is a tool with a **detail slider**, ideally producing **vector (SVG) output**.

## Current state (prototype, works)

`ink.py` is a procedural pipeline (no generative AI) that has been tested on one photo: a white 1963 Cadillac Coupe de Ville on gravel. Output is decent. See `cadillac_med.png` and `stack.png`, which shows low, medium, and high detail.

Inputs, expected in the working dir:
- `src.png`: the photo.
- `mask.png`: the car mask from rembg (`isnet-general-use` model, `only_mask=True`).

Pipeline:
1. **Mask cleanup.** Threshold the mask, close it, keep the largest component, fill holes, open, then Gaussian-smooth and re-threshold. There are two **hardcoded rectangles for this photo only** that delete a water bottle on the roof and a brick behind the fin. These must be replaced (see TODO).
2. **Ground shadow.** For each column, take a 70px band below the car's lowest masked pixel and keep the dark pixels (blurred luminance < 0.30). The result is a solid black shadow mass.
3. **Interior lines.** Bilateral filter, then XDoG-style DoG thresholding, restricted to an eroded mask. Short connected components are dropped.
4. **Solid blacks.** Blurred luminance < 0.26 inside the mask, opened, with small blobs dropped.
5. **Hatching.** Blurred luminance < 0.42 inside the mask (excluding blacks) gets 45° lines on an 11px period.
6. **Silhouette.** External contour of the mask, `approxPolyDP` at 2.5, drawn 7px thick.
7. **Compose and crop.** Ink is black on white, cropped to the car plus 60px.

The detail slider (`detail` from 0 to 1) currently drives:
- DoG sigma (1.6 down to 1.0).
- DoG threshold (-0.012 up to -0.004).
- Minimum stroke size (260px down to 40px).

Dependencies: opencv-python, numpy, scipy, rembg (+ onnxruntime).

## Known issues

- **Wobbly silhouette** around the front bumper. The mask is soft there, and the thick outline copies every bump.
- **Shading is brightness-based,** so it works on this white car but will hatch reflections on dark or shiny paint. This is the core limitation.
- **Uniform interior line weight.** There's no depth information yet.
- **Hatching** runs at one angle everywhere and looks mechanical.
- **Raster only.** No SVG yet.
- **Hardcoded per-photo mask fixes.**

## Done (2026-12-01)

- **TODO 1:** `python ink.py photo.png [--erase erase.png] [--box x0,y0,x1,y1] [--detail 0.5] [--light 135] [--elev 40] [--zscale 0.1] [--debug] [-o out.png]`. The hardcoded rectangles now live in `src_erase.png` (white = not car). SAM was skipped; add it if eraser files get tedious.
- **TODO 2:** Depth Anything V2 Small (transformers) is in.
  - **Thick pen:** a DoG line gets the thick pen where the normalized depth range in a 9px window is > 0.04.
  - **Shading:** N·L from depth normals. Below 0.05 (or luminance < 0.26) is solid black, below 0.45 is hatched, the rest is paper.
  - **`--zscale`:** sets depth relief. Depth is relative, so this is a calibration knob. 0.1 suits the Cadillac and 0.2 already over-hatches. Recheck it on other cars.
- **Env:** `../.venv` is built on the system Python with `--system-site-packages` for torch/transformers, and rembg + onnxruntime are installed in it.
- `src_ink.png` is the new detail-0.5 output.

## Done (2026-12-01, round 2: 10-photo test set in `tests/`)

- **Subject pick:** Grounding DINO (`IDEA-Research/grounding-dino-base`) picks the top car/truck box, then SAM (`facebook/sam-vit-base`) segments it from a box-only prompt. rembg is gone.
  - OWLv2 was tried and dropped: its boxes cut cars short or picked the neighbour.
  - Expanding the SAM box or adding point prompts bleeds into neighbours.
- **Crop and upscale:** the car is cropped and upscaled to 2400px on the long side (`WORK`), and all pixel constants assume that size. This gave the big jump in grille and headlight detail.
- **Modes:**
  - `car`: the default.
  - `full`: chosen automatically when no car is found or the car box covers more than 60% of the frame (interiors, engine bays).
  - `--bg`: the car plus the scene in thin lines (photo 9's skyline).
- **Exposure:** auto-levels on the subject.
- **Solid blacks, two scales:**
  - Fine: luminance < 0.22.
  - Coarse: < 0.17, only where the local texture is smooth, so paint fills solid while grilles stay open.
- **Ground shadow:** must be darker than 0.6× the ground just beyond it, which stops the shaded lot in photo 3 turning black. Band height is 4% of the car's width.
- **Default detail is now 0.7.**
- **Re-run the test set:** `tests/NN.png` are the inputs; `contact_sheet.jpg` shows photo next to ink.
- **Still weak:**
  - Reflections on glossy dark paint (10).
  - Black cars read as patchy black and white, not one solid mass (5, 6).
  - The night car in 9 is mostly black.
  - Full-frame mode on 7 and 8 is high-contrast and busy.

## Done (2026-12-01, round 3: feedback on the test set)

- **Multiple subjects:** besides the main car, any other car or person is kept if it is at least 15% of the main box's area and no more than 70% inside it, so a car parked behind the main one is skipped. That keeps the Pontiac in 3 and the friend and red car in 10, while dropping the Mustang behind the Nova in 5. Cars and people are detected in separate Grounding DINO passes, because a mixed prompt drops weaker cars. Where subjects overlap, the nearer one (by median depth) owns the overlap, and each subject gets its own silhouette.
- **Tone tiers:** black, then crosshatch, then hatch, then paper.
  - Light subjects: black < 0.15, crosshatch < 0.22. Hatching comes from N·L.
  - Dark subjects (paint < 0.4): cut-offs ride on the paint tone: black at +0.06, crosshatch at +0.14, hatch at +0.25. On dark cars, a median filter removes speckle and pinholes get filled.
- **Masks:** a 15px open plus σ8 smoothing removes the tail fringe in 2 and the rough outlines.
- **Dark scenes:** the midtone lift only runs when both the frame and the subject are dark, aiming for a subject median of 0.28 (gamma ≥ 0.55). Background blacks use the unlifted image, so the night sky stays black. Full-frame mode gets +0.15 detail.
- **Ground shadow:** specks under 1500px are dropped.
- **Open issues:**
  - The friend's face in 10 has few features.
  - The road in 9 splits into big black and white areas.
  - The bottom edge of 4 has a few dark bits.

## Done (2026-12-01, round 4)

- **Mask cleanup (`keep_big`):** keeps every piece at least 10% the size of the biggest, so a subject split by a person in front (the red car in 10) keeps both halves.
- **Ground shadow:** σ10 blur, a 25px close and σ6 edge smoothing, so the edges are no longer jagged.
- **`hatch_pattern`:** the angle follows the surface normal (3 bins), and lines get wobble, varying pen pressure and about 12% pen lifts. The crosshatch pass uses perpendicular angles.
- **White-line carving:** bright ridges from a CLAHE-boosted image are cut out of textured blacks and crosshatch, which brings back the grille bars in shadow (5, 6, 9).
- **`long_lines`:** a second line pass at 0.4× the threshold keeps only long, thin strokes (at least 12% of the image's long side) for faint body lines (4).
- **Localized detail:** Grounding DINO finds `PARTS` (headlight, grille, taillight, wheel) inside the crop, and lines in those boxes are drawn at detail +0.3.
- **Full-frame mode:** also hatches brightness midtones below 0.4, for skin and fabric (7).
- **Later:** hand masking belongs in the UI (TODO 5), as a brush for adding or removing areas of the subject.

## Done: UI (TODO 5)

- **Start it:** double-click `Ink Drawing.command`, or run `../.venv/bin/python app.py --open`. It's a Gradio app at http://localhost:7860.
- **`ink.py` split:**
  - `analyze()` does the slow model work (detection, SAM, depth). It takes about 25 s and the app caches the last 3 photos.
  - `draw()` is the fast part, about 1 s. It runs on every slider release.
- **Brush on the photo:** red removes from the drawing, green adds to the main subject. Edits are applied to the raw SAM masks before cleanup (`subject_masks`).
- **Basic view:** Detail and Darkness sliders.
- **Pro toggle:** What to draw (mode), light direction and height, shading depth, hatch spacing, outline weight.
- **New render knobs:** `darkness` shifts the black/crosshatch cut-offs, plus `spacing` and `outline`.
- **Venv:** Gradio 6.33 is installed. `huggingface-hub` is pinned below 2.0, because Gradio pulls in 2.x and that breaks transformers.
- **Packaging for another Mac:** `Install.command` installs uv if missing, creates a self-contained `.venv` (Python 3.12) from the pinned `requirements.txt`, and pre-downloads the models with `ink.warmup()`. `Ink Drawing.command` prefers `./.venv` and falls back to `../.venv` (this dev setup).
  - Tested in a clean copy: the venv is isolated and its output matches the dev output exactly.
  - Apple Silicon only.
  - `line-art/Ink Drawing.zip` is the 13 KB bundle for sharing. README.txt covers the Gatekeeper "Open Anyway" step.
- **Look:** black-and-white Gradio theme; Pirata One (blackletter) for headings and labels, Inter for body text, loaded from Google Fonts.

## Done: Hide background + shaded parts

- **Hide background switch** (`draw(hide_bg=True)` on an `analyze(mode='bg')` result): draws only the car. Green strokes become `keep` areas, snapped to the object with SAM (`snap_keep`: stroke bbox prompt, limited to 30px around the stroke). Kept areas get tone and lines, a half-width outline, and no cast shadow. Red still wipes ink in every mode. The snap is cached per stroke set.
- **Shaded parts:** inside detected part boxes (wheel, grille, headlight, taillight), areas with mu < 0.25 are never treated as smooth paint. They're toned on 0.75×CLAHE and skip the dark-car speckle fill. This fixed the solid-black rear tire on 11.png (the Defender), and grilles and wheels in shade improved on 5, 10 and 2.

## Done: organic hatching + paper (TODO 3, partly)

- **`hatch_strokes`** replaces the pattern hatching. Strokes come in clusters (5–9 per cluster) on a jittered grid with a step of about 0.75 × cell, where cell is about 6.3 × spacing.
  - Each cluster runs parallel to the edge of the shadow band it sits in (the gradient of a blurred region mask), with about 10° of jitter.
  - Strokes are tapered and anti-aliased (drawn at 4× subpixel, thresholded at 90) and bow slightly.
  - Clusters thin out and shorten within about half a cell of the band edge.
  - Crosshatch areas get a second layer at 75–95°.
  - Seeded, so the strokes don't move when sliders change.
- **`paper()` finishing pass:**
  - Paper is (246, 243, 236) plus grain from a real scan. `paper_grain.png` is the high-passed version of Andrew's blackpaper.webp, mirror-tiled and upscaled 2×.
  - Ink is about #2a2826 (soft charcoal), with faint grain showing through and marker streaks inside wide blacks. Low-frequency blotching is kept small (0.7) because it looked mottled in big blacks.
  - Edges are bled and re-thresholded against the grain.
  - Turned on by the UI's "Paper look" switch (default on) or the CLI's `--paper`.
- **`paper_grain.png` must ship with the app.** It's in the zip.

## Done: pen lines + SVG (TODO 4)

- **Every mark is now a variable-width shape.**
  - `trace_strokes`: skeletonize (scikit-image), cut at junctions, walk each piece into an ordered polyline.
  - `smooth_stroke`: Douglas-Peucker followed by Chaikin smoothing.
  - `stroke_shape` + `pen_width`: a pressure swell (10–22%, wavelength 60–160px) and a taper to 30% over 12px at open ends.
- **`pen_lines` weights:**
  - Normal lines 2.1px; lines on depth jumps 3.8px.
  - Inside detected parts: 1.9px, min_len 3 and eps 0.6, so lettering and grille bars survive.
  - A small dot at each junction re-joins the strokes cut there.
- **Silhouettes:** closed smoothed pen strokes (width = outline). Kept areas get half the width.
- **Hatching:** strokes are clipped geometrically to the shaded area plus 3px and emitted as shapes.
- **Blacks and cast shadow:** stay filled areas, with white-line carving.
- **Rasterizing:** `fill_shapes` (4× subpixel AA, threshold 90).
- **`to_svg`:** one filled path per stroke, the blacks as one even-odd path, the red-brush wipe as an SVG `<mask>`. Colors follow the paper/plain look; the paper grain isn't in the SVG.
  - Typical file: 0.5–1.3 MB, about 3k paths.
- **Where the SVG comes out:** the UI's Download box offers PNG + SVG; the CLI writes `<out>.svg` next to the PNG.
- **New dependency:** scikit-image 0.26 (added to requirements.txt).

## Done: Clean vs Sketchy styles

- **Style switch:** the UI's Style radio, or `render(style=...)` / `--style`.
  - **`clean`** (default) uses `hatch_clean`, modelled on the reference: long, straight, even lines (1.7px, tapered ends).
    - **Clusters:** the hatch area is split into about 260px clusters (nearest jittered seed). Each cluster's angle is `hatch_angle` (default 55 = '/', the right-handed stroke) ± about 6°.
    - **Mirroring:** a cluster mirrors to '\\' when its angle is within 30° of its shadow band's direction, so strokes cross bands instead of streaking along them.
    - **Ragged fade:** each line stops at its own random tone threshold on a blurred darkness field (0.5·hat + 0.85·xh + 1·black).
    - **Seams:** per-line ±8px jitter on the cluster lookup makes the seams between clusters ragged.
    - **Crosshatch:** about 80° off, only where darkness > 0.62–0.92.
  - **`sketchy`** uses `hatch_strokes`, the short tapered stroke clusters from before.
- **Hatch angle:** Pro slider in the UI, `--hatch-angle` on the CLI.
- **Both styles** use the pen lines, the paper finish and the SVG export.

## Done: full-sheet paper

- **Full-sheet overlay:** `paper(out, sheet=RGB)` lays the drawing over a whole paper photo, scaled to cover and centre-cropped, not tiled. The ink is multiplied into the sheet.
- **Where the sheet comes from:** the UI's Pro "Paper photo" upload, the CLI's `--sheet`, or `paper.jpg`/`paper.png` dropped next to `ink.py`.
- **Fallback grain:** now used at native resolution. The old 2× upscale was what made it look soft.
- **Still needed:** a real light paper scan at 3000px or more. Andrew's blackpaper.webp is 560×780 and black, so it can only supply grain.
- **Ideas from Andrew's friend (for compositing in Illustrator):**
  - SVG with named layers (outline, lines, hatching, blacks, paper).
  - A transparent-background PNG.

## Done: Windows version

- **`Install.bat` / `Ink Drawing.bat`:** Windows twins of the .command files. They use CRLF line endings, and `.gitattributes` keeps them that way.
- **Installer steps:** installs uv with the PowerShell script, then builds `.venv\Scripts\python.exe` from the same requirements.txt.
- **NVIDIA GPUs:** if `nvidia-smi` exists, the installer reinstalls `torch==2.12.1+cu126`, or `+cu130` when the driver reports CUDA 13 or newer (RTX 50-series needs it). It uses `--extra-index-url` pytorch.org with `--index-strategy unsafe-best-match`; without that, uv takes numpy from the pytorch index and fails.
  - Both CUDA builds were dry-run resolved for win_amd64 py3.12: 65 packages, with CUDA bundled in the torch wheel.
- **Code:**
  - `ink.DEV` is 'cuda' when available (Mac stays on CPU), and all three models move to it.
  - Models are now cached between photos, which takes about 15 s off each new photo.
  - `ink.imread`/`imwrite` use `np.fromfile` + `imdecode`, so non-ASCII Windows paths work.
- **Untested on real Windows hardware.** Andrew will test on his PC.

## Windows: tested (2026-12-02)

Machine: Windows 10 Pro 22H2, i9-9900K, 32 GB RAM, **RTX 2080 SUPER (8 GB)**, driver 610.88 (reports CUDA 13.3). Folder on F:, HF cache already redirected to F: via `HF_HOME`.

- **Install.bat:** finished in 110 s with "All done" and "running on NVIDIA GPU (NVIDIA GeForce RTX 2080 SUPER)". Picked cu130 (after the fix below).
- **torch:** `2.12.1+cu130 True NVIDIA GeForce RTX 2080 SUPER`.
- **CLI timings (`ink.py <photo> --paper`, wall clock):** nova 22 s, motorcycle 24 s, cadillac-pair 20 s. Breakdown: imports 4 s, model load 11 s (8 s with `HF_HUB_OFFLINE=1`), then:

  | photo | analyze (GPU) | draw (CPU) |
  |---|---|---|
  | nova | 2.9 s (4.9 s first call) | 2.3 s |
  | motorcycle | 3.9–4.1 s | 4.1 s |
  | cadillac-pair | 2.4–2.6 s | 1.3 s |

  So analysis is roughly 10× faster than the Mac CPU's 25–40 s; the CLI's wall time is now dominated by start-up.
- **Output vs Mac:** motorcycle and Nova match the `_expected` images. On the motorcycle, both mirrors, the cargo bag and the frame/wheel gaps survive. The Cadillac pair is close; the crop is a few px narrower and the far car's ground shadow is lighter, which is ordinary GPU/CPU numeric drift.
- **UI:** loads at :7860. The first photo takes about 30 s (models load on first use). Detail slider, red erase, green add plus Redraw, PNG and SVG downloads (both valid), Sketchy, Paper look off and Hide background all work, with no server errors. A slider redraw takes **about 3 s server-side** (`make()` profiled: all CPU in `render()`, no single hotspot) and roughly 5–9 s end to end in the browser, against about 1 s on the Mac. This is the i9-9900K being slower single-threaded than Apple Silicon plus Gradio moving the full-size photo and a 3 MB PNG. It is not a Windows or GPU bug.
- **Non-ASCII paths:** `...\Temp\Café Ñandú\növa é.jpg` read and wrote the PNG and SVG fine.
- **Not exercised:** double-clicking `Ink Drawing.bat` itself (app.py was run directly, which is what it calls), and the cu126 branch.

Changed:
- **`Install.bat` CUDA parsing:** newer NVIDIA drivers (610.x) print `CUDA UMD Version: 13.3` instead of `CUDA Version: 13.x`. The old regex missed it and silently fell back to cu126. The pattern is now `CUDA (UMD )?Version:\s*(\d+)` (group 2), which handles both formats. Tested through cmd's `for /f`; the file is still CRLF. Nothing Mac-side changed.

- **Symlink warning:** on Windows without Developer Mode, huggingface_hub printed a long "symlinks not supported" warning per model during install. `Install.bat` now sets `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.

## Done: Fast mode, and why Intel/AMD GPUs aren't used (2026-12-02)

The goal was to help low-powered Windows machines, including PCs with Intel or AMD graphics. Measured on the i9-9900K PC above:

- **Where the time goes on CPU:** analysis takes 34–44 s per photo, and Grounding DINO is most of it. It runs 6–7 passes per photo (car, motorcycle, person on the full photo; parts and two badge prompts on the crop; plus mirrors for bikes) at about 6 s each. Depth (0.7 s) and SAM (3 s) are minor. The drawing step (1–4 s per slider change) is CPU OpenCV/NumPy, which no GPU backend helps.
- **Intel/AMD GPU options at torch 2.12.1:**
  - **torch-directml:** dead. The last release was Sept 2024, pinned to torch 2.4.1.
  - **AMD ROCm on Windows:** only torch 2.9.1, and only RX 7000/9000 and some Ryzen AI chips. Wrong pin, and not low-power hardware.
  - **Intel XPU (`torch==2.12.1+xpu`):** resolves for win_amd64 (85 packages), but only supports Arc and Core Ultra graphics. Untestable here: this PC has a UHD 630.
  - **ONNX Runtime + DirectML** would cover any DX12 GPU. Grounding DINO doesn't export with either torch exporter: the legacy one fails on `aten::isin` and then `aten::cummax`; the dynamo one fails in decompositions. The only community export is `onnx-community/grounding-dino-tiny-ONNX`, with a fixed 800×800 input; its fp16 version fails on DML.
- **Benchmark, one DINO pass (Nova):**

  | backend | time |
  |---|---|
  | torch CPU, base | 6.0 s |
  | torch CPU, tiny | 4.7 s |
  | ORT CPU, tiny 800² | 4.8 s |
  | ORT DirectML on RTX 2080 | 0.2 s |
  | **ORT DirectML on Intel UHD 630** | **6.7 s, slower than CPU** |

  So on the weak iGPUs low-power users actually have, the GPU route loses. It only wins on stronger GPUs, which is a full ONNX rewrite of DINO, SAM and depth with the less accurate tiny detector, for a minority of users. Not done.
- **Shipped instead: Fast mode** (`ink.analyze(..., fast=True)`, `--fast`, a "Fast" checkbox in the UI). DINO sees the photo at 512 px instead of 800 (`FAST_SIZE`), and the two badge passes are skipped; they found nothing on any test photo even in full mode, and small lettering is mostly missed at 512 anyway. Tested alternatives: 640 px (1.4× faster) and 512 px with badges (1.9×).

  CPU analysis, full → fast:

  | photo | full | fast | speed-up |
  |---|---|---|---|
  | nova | 40.6 s | 14.8 s | 2.7× |
  | motorcycle | 43.6 s | 21.0 s | 2.1× |
  | cadillac-pair | 35.8 s | 15.3 s | 2.3× |

  Fast drawings are near-identical to full on all three photos. The motorcycle keeps both mirrors and the bag; the cars keep grille and wheel detail.
- **Defaults:** the UI ticks Fast only when `ink.DEV == 'cpu'` and `sys.platform == 'win32'`. Mac and NVIDIA defaults are unchanged, and full-mode output is byte-identical to before. The analysis cache key includes `fast`.
- **Found while testing, not fixed:** intermittent `PermissionError` / "broken PNG file" on Gradio's own `...\Temp\gradio\<hash>\background.png` in `image_editor.preprocess`. Seen 2 times in about 4 events in one UI session and 0 in about 7 in another. The editor re-uploads the photo per event to a content-hashed path; on Windows a rewrite can collide with an event reading it. The status shows "Error"; pressing Redraw works. It's in Gradio, before ink code runs.

## TODO, in priority order

1. **Generalize the script.**
   - Take the photo path as a CLI arg and run rembg inside the script.
   - Remove the hardcoded rectangles. Replace them with a simple user hint: either SAM with a click point / bounding box, or a manual eraser mask file.
2. **Add a depth model.** Depth Anything V2 Small is a good candidate, via `transformers` or ONNX. Use it for:
   - **Line weight:** edges that coincide with depth discontinuities get the thick pen, and edges on a continuous surface get the thin one.
   - **Shading:** estimate normals from the depth gradient, pick a light direction (a parameter), then compute N·L. High values stay white, mid values get hatching, low values plus the existing dark-pixel blacks become solid black. This replaces the brightness-based hatching and kills the reflection problem.
3. **Per-surface hatch direction.** Orient the hatching per region, using the normal direction or the dominant gradient orientation. Allow crosshatching in the darkest midtones.
4. **Vector output.**
   - Skeletonize the line raster and trace centerlines into polylines. Use centerline tracing, not Potrace outline tracing.
   - Simplify with Douglas-Peucker, which can also feed the detail slider.
   - Emit SVG strokes with per-stroke width. Black fills come from the contours of the black masks.
   - Look at vpype for line processing and LingDong's linedraw for hatching ideas.
5. **UI.** Something simple (Gradio or a local web page) with sliders for detail, light angle, black threshold, hatch density, and silhouette weight.
6. **Optional generative stylize pass.** Feed the clean lineart into ControlNet (lineart + depth, high strength) for img2img at low denoise, with a pen-and-ink prompt or LoRA. The model adds the blacks and hatching while the geometry stays locked. Compare against the procedural output.

## Notes

- The prototype ran in a sandbox that couldn't reach Hugging Face, which is why the depth model wasn't tried. On a normal machine, this isn't an issue.
- Test on more than the Cadillac. A dark or glossy car is the real test for the shading approach, and a 3/4 rear view and a truck would round it out.
