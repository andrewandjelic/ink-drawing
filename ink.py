"""Photo -> pen-and-ink vehicle drawing.

  python ink.py photo.png [--box x0,y0,x1,y1] [--erase erase.png] [--full | --bg] [--detail 0.7] [-o out.png]

Subjects: Grounding DINO finds the main car/truck plus any other car or person that is big and
not hidden behind it (or use --box for exactly one subject); SAM cuts each one out.
Modes:
  default  subjects only, cropped and upscaled, thick silhouettes + ground shadow
  --bg     subjects, plus the rest of the frame in thin lines (street scenes, skylines)
  --full   no subject: whole frame (interiors, engine bays). Picked automatically when
           no car is found or the car box fills most of the frame.
--erase: same-size image, white = never subject.
"""
import argparse
import functools
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also works on Windows paths with non-ASCII characters (e.g. a user
    folder named 'José'), which plain cv2.imread can't open there."""
    data = np.fromfile(str(path), np.uint8)
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix or '.png', img)
    if ok:
        buf.tofile(str(path))
    return ok


# NVIDIA GPU if there is one (Windows/Linux with the CUDA build of torch), else CPU.
# ponytail: Apple's MPS is left off; untested with these models, CPU is fast enough on a Mac.
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def _to(inp):
    """Processor output -> model device (only the tensors; size lists stay put)."""
    return {k: v.to(DEV) if hasattr(v, 'to') else v for k, v in inp.items()}


WORK = 2400  # long side of the working crop; all pixel constants are tuned at this size
PARTS = 'a headlight. a grille. a taillight. a wheel.'  # get extra detail (localized detail clusters)
# Fast mode (slow computers): Grounding DINO sees the photo at 512 px instead of 800 and the badge
# passes are skipped (small lettering is mostly missed at 512 anyway). About 2.3x faster analysis on
# CPU; on the test photos the drawings were near-identical.
FAST_SIZE = 512


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b):
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


@functools.lru_cache(None)
def _gdino():
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid = 'IDEA-Research/grounding-dino-base'
    return AutoProcessor.from_pretrained(mid), AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(DEV)


def detect(img, text, thr=0.3, fast=False):
    """[(score, [x0, y0, x1, y1])] for a Grounding DINO text prompt."""
    proc, model = _gdino()
    kw = {'size': {'shortest_edge': FAST_SIZE, 'longest_edge': FAST_SIZE * 1333 // 800}} if fast else {}
    inp = proc(images=img, text=text, return_tensors='pt', **kw)
    inp = _to(inp)
    with torch.no_grad():
        out = model(**inp)
    r = proc.post_process_grounded_object_detection(out, inp['input_ids'], threshold=thr, text_threshold=0.25,
                                                    target_sizes=[img.size[::-1]])[0]
    return [(s, [float(v) for v in b]) for s, b in zip(r['scores'].tolist(), r['boxes'].cpu())]


def find_subjects(img, fast=False):
    """[main car box, extra boxes...] or [] if no car. Extras: cars/people >= 15% of the main
    car's box area and mostly not inside it (so a car parked behind the main one is skipped)."""
    cars = detect(img, 'a car. a truck.', fast=fast)  # one class per pass: mixed prompts drop weaker cars
    bikes = detect(img, 'a motorcycle.', fast=fast)
    if bikes and max(bikes)[0] >= (max(cars)[0] if cars else 0) + 0.25:  # cars also score ~0.6 as 'motorcycle'
        find_subjects.thin = True  # main subject is a bike: keep its see-through gaps open
        cars = bikes
    else:
        find_subjects.thin = False
    if not cars:
        return []
    main = max(cars)[1]
    out = [main]
    for _, b in sorted(cars + detect(img, 'a person.', fast=fast), reverse=True):
        if _area(b) < 0.15 * _area(main) or _inter(b, main) > 0.7 * _area(b):
            continue
        if any(_inter(b, o) > 0.5 * (_area(b) + _area(o) - _inter(b, o)) for o in out):  # IoU > 0.5: duplicate
            continue
        out.append(b)
    return out


@functools.lru_cache(None)
def _sam():
    from transformers import SamModel, SamProcessor
    return SamProcessor.from_pretrained('facebook/sam-vit-base'), SamModel.from_pretrained('facebook/sam-vit-base').to(DEV)


def sam_masks(img, boxes):
    proc, sam = _sam()
    inp = proc(img, input_boxes=[boxes], return_tensors='pt')
    with torch.no_grad():
        out = sam(**_to(inp), multimask_output=False)
    m = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'], inp['reshaped_input_sizes'])[0]
    return [m[i, 0].numpy().astype(np.uint8) for i in range(len(boxes))]


def keep_big(m, frac=0.1):
    """Drop crumbs but keep every piece >= frac of the biggest (a car split by a person in front)."""
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    s = ndi.sum(m, lab, range(1, n + 1))
    return np.isin(lab, np.nonzero(s >= frac * s.max())[0] + 1).astype(np.uint8)


def clean_mask(m, thin=False):
    """thin: open-frame subjects (motorcycles): see-through gaps between bars, frame and
    wheels stay open, and thin parts (mirrors, levers, spokes) aren't snipped off."""
    k = max(3, int(m.shape[1] * (0.004 if thin else 0.01))) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    if not m.any():
        return m
    m = keep_big(m)
    filled = ndi.binary_fill_holes(m)
    if thin:  # only fill pinholes; big holes are real gaps you can see through
        holes = filled & ~m.astype(bool)
        filled = m.astype(bool) | (holes & ~drop_small(holes.astype(np.uint8), 0.002 * m.sum()).astype(bool))
    m = filled.astype(np.uint8)
    o = 5 if thin else 15
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((o, o), np.uint8))  # snips antennas/fringes
    m = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3 if thin else 8) > 0.5).astype(np.uint8)  # smooth outline
    return keep_big(m)


@functools.lru_cache(None)
def _depth_pipe():
    from transformers import pipeline
    return pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf', device=DEV)


def depth_map(img):
    """Relative inverse depth (bigger = closer), at img resolution."""
    from transformers import pipeline
    pipe = _depth_pipe()
    d = pipe(img)['predicted_depth'].squeeze().cpu().numpy().astype(np.float32)
    return cv2.resize(d, img.size, interpolation=cv2.INTER_CUBIC)


def warmup():
    """Download every model once (the installer calls this) so the first photo isn't slow."""
    from transformers import SamModel, SamProcessor, pipeline
    _gdino()
    SamProcessor.from_pretrained('facebook/sam-vit-base'); SamModel.from_pretrained('facebook/sam-vit-base')
    pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf')
    print('models ready, running on', 'NVIDIA GPU (' + torch.cuda.get_device_name(0) + ')' if DEV == 'cuda' else 'CPU')


def find_badges(img):
    """Small lettering on the car (DEFENDER plate, script badges): boxes for the 'badge' and
    'text' prompts that agree or are confident, and are small. Drawn straight from the photo."""
    W, H = img.size
    out = []
    for t in ('a badge.', 'text.'):
        for sc, b in detect(img, t, 0.25):
            if _area(b) < 0.004 * W * H and (b[2] - b[0]) > 2 * (b[3] - b[1]):  # small and wide
                if not any(_inter(b, o) > 0.5 * min(_area(b), _area(o)) for o in out):
                    out.append(b)
    return out


def analyze(src, box=None, mode='auto', fast=False):
    """Slow model work, done once per photo: detect, crop/upscale, cut out, depth. fast: see FAST_SIZE.
    -> dict(crop, raw masks (unedited, main first), mode, parts, geom, depth)"""
    H, W = src.shape[:2]
    img = Image.fromarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))
    boxes = []
    if mode != 'full':
        boxes = [box] if box else find_subjects(img, fast)
        if not boxes or (mode == 'auto' and _area(boxes[0]) > 0.6 * H * W):
            mode = 'full'
        elif mode == 'auto':
            mode = 'car'
    if mode in ('full', 'bg'):
        x0, y0, x1, y1 = 0, 0, W, H
    else:  # crop to the subjects + margin so SAM and the line pass see them big
        u = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        bw, bh = u[2] - u[0], u[3] - u[1]
        x0, y0 = max(0, int(u[0] - 0.06 * bw)), max(0, int(u[1] - 0.06 * bh))
        x1, y1 = min(W, int(u[2] + 0.06 * bw)), min(H, int(u[3] + 0.25 * bh))  # extra room below for shadow
    crop = src[y0:y1, x0:x1]
    s = WORK / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    cimg = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    a = dict(crop=crop, raw=None, mode=mode, parts=[], geom=(x0, y0, x1, y1), depth=depth_map(cimg),
             thin=bool(getattr(find_subjects, 'thin', False)) and not box)
    if mode != 'full':
        bs = [[(b[0] - x0) * s, (b[1] - y0) * s, (b[2] - x0) * s, (b[3] - y0) * s] for b in boxes]
        a['raw'] = sam_masks(cimg, bs)
        if a['thin']:  # bikes: SAM's whole-object mask drops small add-ons; cut those out separately
            m0 = a['raw'][0].astype(bool)
            mb = bs[0]
            extra = [b for _, b in detect(cimg, 'a mirror. a bag. a fender. a headlight.', 0.25, fast)
                     if _inter(b, mb) > 0.6 * _area(b) and _area(b) < 0.1 * _area(mb)]
            if extra:
                for em in sam_masks(cimg, extra):
                    near = cv2.dilate(m0.astype(np.uint8), np.ones((201, 201), np.uint8)) > 0  # mirrors sit on thin stalks
                    em = em.astype(bool)
                    if (em & near).any() and em.sum() < 0.05 * m0.sum():  # close by, and not a background blob
                        m0 |= em
                        # join it to the bike along the shortest gap (the stalk) so cleanup keeps it
                        ys, xs = np.nonzero(em); cy, cx = ys.mean(), xs.mean()
                        by, bx = np.nonzero(m0 & ~em)
                        j = np.argmin((by - cy) ** 2 + (bx - cx) ** 2)
                        tmp = m0.astype(np.uint8)
                        cv2.line(tmp, (int(cx), int(cy)), (int(bx[j]), int(by[j])), 1, 7)
                        m0 = tmp.astype(bool)
                a['raw'][0] = m0.astype(np.uint8)
        a['parts'] = [b for _, b in detect(cimg, PARTS, 0.25, fast)]
        a['badges'] = [] if fast else find_badges(cimg)
    return a


def to_crop(a, e):
    """Bool mask in original photo coords -> working-crop coords."""
    x0, y0, x1, y1 = a['geom']
    hw = a['crop'].shape[:2]
    # smooth upscale (nearest-neighbour made brush edges into stair-steps that cut jagged bites)
    m = cv2.resize(e[y0:y1, x0:x1].astype(np.float32), hw[::-1], interpolation=cv2.INTER_LINEAR)
    s = max(1.0, hw[1] / max(1, x1 - x0))
    return cv2.GaussianBlur(m, (0, 0), 0.6 * s) > 0.5


def snap_keep(a, add):
    """Green paint (original coords) -> the whole objects under it (crop coords).
    Each painted piece is handled by its shape:
    - a line-like stroke (much longer than wide): SAM gets single-point prompts spaced along it,
      so a stroke across two scooters picks up both, parts it missed come with their object,
      and small gaps between picked pieces under the stroke are bridged (thin dark joints).
    - a broad dab: SAM gets the dab's bounding box and the tightest confident answer is used,
      i.e. the object inside the dab rather than object + the ground around it.
    A candidate is kept only if it is mostly under the paint's neighbourhood and isn't huge."""
    from skimage.morphology import skeletonize
    proc, sam = _sam()
    g = to_crop(a, add).astype(np.uint8)
    if not g.any():
        return None
    H, W = g.shape
    img = Image.fromarray(cv2.cvtColor(a['crop'], cv2.COLOR_BGR2RGB))
    lab, n = ndi.label(cv2.dilate(g, np.ones((25, 25), np.uint8)))  # nearby dabs = one piece
    sk = skeletonize(g > 0)
    pts, boxes, line_mask = [], [], np.zeros((H, W), np.uint8)
    rng = np.random.default_rng(0)
    for i, sl in enumerate(ndi.find_objects(lab)):
        comp = (lab == i + 1) & (g > 0)
        area = comp.sum()
        if area < 300:
            continue
        thick = 2 * cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5).max()
        if area / max(1.0, thick) ** 2 < 3:  # broad dab: barely longer than it is thick
            ys, xs = np.nonzero(comp)
            boxes.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
            continue
        line_mask |= comp.astype(np.uint8)
        cand = np.argwhere(sk & comp)
        mine = []
        for j in rng.permutation(len(cand)):  # points at least ~45px apart along the stroke
            y, x = cand[j]
            if all((y - py) ** 2 + (x - px) ** 2 > 45 ** 2 for px, py in mine):
                mine.append((float(x), float(y)))
            if len(mine) >= 64:
                break
        pts += mine
    near = cv2.dilate(g, np.ones((41, 41), np.uint8)) > 0
    keep = np.zeros((H, W), bool)

    def ok(m):
        area = m.sum()
        return 0 < area <= 0.2 * H * W and (m & near).sum() / area >= 0.35

    if pts:  # one batched call: each point is its own prompt
        inp = proc(img, input_points=[[[p] for p in pts]], input_labels=[[[1] for _ in pts]], return_tensors='pt')
        with torch.no_grad():
            out = sam(**_to(inp), multimask_output=True)
        ms = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'], inp['reshaped_input_sizes'])[0].numpy()
        scores = out.iou_scores[0].cpu().numpy()
        for j in range(len(pts)):
            best, bscore = None, -1
            for m, sc in zip(ms[j], scores[j]):
                if ok(m):
                    v = sc + 0.1 * (m.sum() / (H * W)) ** 0.5  # slight preference for the whole object
                    if v > bscore:
                        best, bscore = m, v
            if best is not None:
                keep |= best
    if boxes:
        inp = proc(img, input_boxes=[boxes], return_tensors='pt')
        with torch.no_grad():
            out = sam(**_to(inp), multimask_output=True)
        ms = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'], inp['reshaped_input_sizes'])[0].numpy()
        scores = out.iou_scores[0].cpu().numpy()
        for j in range(len(boxes)):
            cands = [(m.sum(), m) for m, sc in zip(ms[j], scores[j]) if ok(m) and sc >= scores[j].max() - 0.1]
            if cands:
                keep |= min(cands, key=lambda c: c[0])[1]  # tightest confident: the object, not the ground
    if not keep.any():
        return g > 0
    k = keep.astype(np.uint8)
    if line_mask.any():  # bridge gaps (thin dark joints SAM skips) only under line strokes
        bridged = cv2.morphologyEx(k, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
        k |= bridged & cv2.dilate(line_mask, np.ones((31, 31), np.uint8))
    k = cv2.morphologyEx(k, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    k = (cv2.GaussianBlur(k.astype(np.float32), (0, 0), 3) > 0.5).astype(np.uint8)  # smooth, keep thin parts
    return drop_small(k, 800) > 0


def subject_masks(a, erase=None, add=None):
    """Raw masks + the user's edits -> clean masks. erase/add: bool arrays in ORIGINAL photo
    coords (white brush = remove from subject, add brush = paint into the main subject)."""
    if a['raw'] is None:
        return None
    masks = [m.copy() for m in a['raw']]
    if add is not None and add.any():
        masks[0][to_crop(a, add)] = 1
    if erase is not None and erase.any():
        e = to_crop(a, erase)
        for m in masks:
            m[e] = 0
    masks = [clean_mask(m, i == 0 and a.get('thin', False)) for i, m in enumerate(masks)]
    return [m for m in masks if m.any()] or None


def drop_small(b, min_size, structure=None):
    lab, n = ndi.label(b, structure=structure)
    keep = np.zeros(n + 1, bool); keep[1:] = ndi.sum(b, lab, range(1, n + 1)) >= min_size
    return keep[lab].astype(np.uint8)


def dog(g, detail, scale=1.0):
    s = (1.4 - 0.6 * detail) * scale
    return cv2.GaussianBlur(g, (0, 0), s) - 0.98 * cv2.GaussianBlur(g, (0, 0), s * 1.6)


def xdog(g, detail, region, scale=1.0):
    lines = ((dog(g, detail, scale) < -0.010 + 0.007 * detail) & (region > 0)).astype(np.uint8)
    return drop_small(lines, int((160 - 140 * detail) * scale), np.ones((3, 3)))


def long_lines(g, detail, region, min_len):
    """Faint strokes that are long and thin: body/character lines a normal pass misses."""
    faint = ((dog(g, detail) < 0.4 * (-0.010 + 0.007 * detail)) & (region > 0)).astype(np.uint8)
    lab, n = ndi.label(faint, np.ones((3, 3)))
    if n == 0:
        return faint
    area = ndi.sum(faint, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndi.find_objects(lab)):
        diag = np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        keep[i + 1] = diag >= min_len and area[i] <= 5 * diag
    return keep[lab].astype(np.uint8)


def ground_shadow(gray, m, exclude=None):
    """Cast shadow on the ground. The ground line is the lower convex envelope of the car's
    bottom edge, i.e. the line through the tyre contact points, so between the wheels the
    shadow sits on the ground instead of hanging from the body as a floating arch. Dark pixels
    from the body's bottom edge down to just below that line become the shadow."""
    H, W = m.shape
    ys, xs = np.nonzero(m)
    band = int(0.04 * (xs.max() - xs.min()))
    cols = np.where(m.any(0))[0]
    bottom = np.full(W, -1)
    bottom[cols] = H - 1 - np.argmax(m[::-1, cols], axis=0)
    # lower envelope (largest y) of the bottom profile = ground line through the tyre contacts
    hull = cv2.convexHull(np.stack([cols, bottom[cols]], 1).astype(np.int32)).reshape(-1, 2)
    ground = np.full(W, -1.0)
    for i in range(len(hull)):
        (x0, y0), (x1, y1) = hull[i], hull[(i + 1) % len(hull)]
        if x0 == x1:
            continue
        xa, xb = sorted((int(x0), int(x1)))
        xr = np.arange(xa, xb + 1)
        ground[xr] = np.maximum(ground[xr], y0 + (y1 - y0) * (xr - x0) / (x1 - x0))
    ground = np.where(bottom >= 0, np.maximum(ground, bottom), -1)
    blur = cv2.GaussianBlur(gray, (0, 0), 10)
    yy = np.arange(H)[:, None]
    near = (bottom >= 0) & (yy > bottom) & (yy <= ground + band)
    far = (bottom >= 0) & (yy > ground + band) & (yy <= ground + 3 * band)
    ref = np.median(blur[far]) if far.any() else 0.5
    shadow = (near & (blur < min(0.30, 0.6 * ref))).astype(np.uint8)
    if exclude is not None:  # red brush: not shadow material (puddles, stray objects); edges smoothed below
        shadow &= (~exclude.astype(bool)).astype(np.uint8)
    shadow = cv2.morphologyEx(shadow, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    shadow = cv2.morphologyEx(shadow, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    shadow = (cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 10) > 0.5).astype(np.uint8)  # smooth edge
    shadow &= (m == 0).astype(np.uint8)
    return drop_small(shadow, 1500)


# ---------- pen strokes: every mark becomes a variable-width shape (raster + SVG) ----------

def trace_strokes(mask, min_len=8, junctions=None):
    """Line pixels -> ordered centerline strokes [(N, 2) float arrays of x, y].
    Skeletonize, cut at junctions (a pen lifts there), then walk each piece end to end.
    junctions: optional list that receives the (x, y) cut points so callers can re-join them."""
    from skimage.morphology import skeletonize
    sk = skeletonize(mask > 0).astype(np.uint8)
    nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk
    cut = (nb >= 3) & (sk > 0)
    if junctions is not None:
        junctions += list(zip(*np.nonzero(cut)[::-1]))
    sk[cut] = 0
    lab, n = ndi.label(sk, np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        ys, xs = np.nonzero(lab[sl] == i + 1)
        if len(ys) < min_len:
            continue
        pts = set(zip((ys + sl[0].start).tolist(), (xs + sl[1].start).tolist()))
        nbrs = lambda p: [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                          if (dy or dx) and (p[0] + dy, p[1] + dx) in pts]
        start = next((p for p in pts if len(nbrs(p)) == 1), next(iter(pts)))  # endpoint, or any point of a loop
        path, seen, cur = [start], {start}, start
        while True:
            nxt = [q for q in nbrs(cur) if q not in seen]
            if not nxt:
                break
            cur = min(nxt, key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))  # prefer 4-neighbours
            seen.add(cur); path.append(cur)
        if len(path) >= min_len:
            out.append(np.array([(x, y) for y, x in path], np.float32))
    return out


def smooth_stroke(pts, closed=False, eps=1.0, iters=2):
    """Douglas-Peucker to drop pixel stair-steps, then Chaikin corner cutting -> a clean curve."""
    p = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps, closed).reshape(-1, 2).astype(np.float32)
    if len(p) < 3:
        return p
    for _ in range(iters):
        q = np.roll(p, -1, 0) if closed else p[1:]
        p0 = p if closed else p[:-1]
        a, b = 0.75 * p0 + 0.25 * q, 0.25 * p0 + 0.75 * q
        mid = np.stack([a, b], 1).reshape(-1, 2)
        p = mid if closed else np.vstack([p[:1], mid, p[-1:]])
    return p


def stroke_shape(pts, widths, closed=False, step=2.0):
    """Centerline + width function -> polygon rings (outline of the inked stroke).
    widths(s, L) -> array of widths at arc lengths s. Open strokes: one ring; closed: outer +
    inner ring (fill with even-odd)."""
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    if L < 2:
        return []
    t = np.linspace(0, L, max(3, int(L / step)))
    c = np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)
    d = np.gradient(c, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) / (np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-6)
    w = (np.asarray(widths(t, L), np.float32) / 2)[:, None]
    left, right = c + nrm * w, c - nrm * w
    return [left, right[::-1]] if closed else [np.vstack([left, right[::-1]])]


def pen_width(base, rng, taper=12.0, closed=False):
    """Width along a stroke: slow pen-pressure swell, tapering to ~30% at open ends."""
    lam, ph, amp = rng.uniform(60, 160), rng.uniform(0, 2 * np.pi), rng.uniform(0.1, 0.22)

    def f(s, L):
        w = base * (1 + amp * np.sin(2 * np.pi * s / lam + ph))
        if not closed:
            w = w * np.clip(0.3 + 0.7 * np.minimum(s, L - s) / taper, 0.3, 1)
        return w
    return f


def fill_shapes(H, W, shapes):
    """Rasterize stroke shapes anti-aliased at 4x subpixel; threshold keeps soft tapers."""
    canvas = np.zeros((H, W), np.uint8)
    for rings in shapes:
        cv2.fillPoly(canvas, [np.round(r * 4).astype(np.int32) for r in rings], 255, cv2.LINE_AA, shift=2)
    return (canvas > 90).astype(np.uint8)


def pen_lines(mask, rng, base, heavy=None, heavy_base=None, min_len=8, eps=1.0):
    """Traced line pixels -> smooth variable-width pen strokes. Strokes that mostly sit on
    `heavy` (depth edges) get the heavy pen. A dot at each junction re-joins the cut strokes
    (grilles are all junctions). Small min_len/eps keep fine detail (lettering, grille bars)."""
    shapes, junc = [], []
    for p in trace_strokes(mask, min_len, junc):
        b = base
        if heavy is not None:
            xi, yi = p[:, 0].astype(int), p[:, 1].astype(int)
            if heavy[yi, xi].mean() > 0.5:
                b = heavy_base
        shapes += [stroke_shape(smooth_stroke(p, eps=eps), pen_width(b, rng))]
    ang = np.linspace(0, 2 * np.pi, 9)[:-1]
    for x, y in junc:
        r = base * 0.55
        shapes.append([np.stack([x + r * np.cos(ang), y + r * np.sin(ang)], 1).astype(np.float32)])
    return [sh for sh in shapes if sh]


def hatch_clean(hat, xh, black, subj, spacing=11, angle=55.0, seed=0):
    """'Clean' hatching, after the reference art: long, straight, evenly spaced lines that keep
    one direction across a whole area. The area is split into large clusters (~260px) whose
    angles differ by only a few degrees from `angle` (55 = '/', the natural right-hand stroke),
    so neighbouring clusters read as one hand with slight drift. Each line runs in from the dark
    side and stops at its own random tone level, so edges toward the light are ragged flicks
    instead of a hard border. Crosshatch (about 80 degrees off) only in the darkest band."""
    from scipy.spatial import cKDTree
    H, W = hat.shape
    rng = np.random.default_rng(seed)
    region = ((hat | xh) > 0).astype(np.uint8)
    if not region.any():
        return []
    dark = cv2.GaussianBlur(0.5 * hat.astype(np.float32) + 0.85 * xh + 1.0 * black, (0, 0), 1.3 * spacing)
    allowed = (cv2.dilate(region, np.ones((9, 9), np.uint8)) & subj) > 0
    xh_ok = (cv2.dilate(xh.astype(np.uint8), np.ones((7, 7), np.uint8)) & subj) > 0
    # clusters: nearest jittered seed, computed on a 1/4-size grid
    cell = 260
    seeds = np.array([(x + rng.uniform(0, cell), y + rng.uniform(0, cell))
                      for y in range(-cell // 2, H, cell) for x in range(-cell // 2, W, cell)])
    gy, gx = np.mgrid[0:H:4, 0:W:4]
    lab = cKDTree(seeds).query(np.stack([gx.ravel(), gy.ravel()], 1))[1].reshape(gx.shape)
    # band direction per cluster: strokes should cross a shadow band, not run along it
    rb = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 25)
    bgx, bgy = cv2.Sobel(rb, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(rb, cv2.CV_32F, 0, 1, ksize=5)
    shapes = []

    def taper(s_, L_):
        return 1.7 * np.clip(0.35 + 0.65 * np.minimum(s_, L_ - s_) / 8, 0.35, 1)

    def layer(ok, theta_of, thr_lo, thr_span):
        for c in np.unique(lab[ok[::4, ::4]]):
            th = np.radians(theta_of(c))
            u = np.array([np.cos(th), -np.sin(th)]); p = np.array([np.sin(th), np.cos(th)])
            ys, xs = np.nonzero(lab == c)
            cx, cy = xs.mean() * 4, ys.mean() * 4
            R = cell * 0.85
            n = int(2 * R / spacing)
            offs = (np.arange(n) - n / 2) * spacing + rng.normal(0, 0.08 * spacing, n) + rng.uniform(0, spacing)
            t = np.arange(-R, R, 1.5)
            X = cx + p[0] * offs[:, None] + u[0] * t[None, :]
            Y = cy + p[1] * offs[:, None] + u[1] * t[None, :]
            jx, jy = rng.normal(0, 8, (n, 1)), rng.normal(0, 8, (n, 1))  # ragged cluster seams
            inside = (X >= 0) & (X < W - 1) & (Y >= 0) & (Y < H - 1)
            xi, yi = np.clip(X, 0, W - 1).astype(int), np.clip(Y, 0, H - 1).astype(int)
            li = lab[np.clip((Y + jy) / 4, 0, lab.shape[0] - 1).astype(int), np.clip((X + jx) / 4, 0, lab.shape[1] - 1).astype(int)]
            thr = thr_lo + thr_span * rng.random((n, 1))  # each line stops at its own tone level
            v = inside & (li == c) & ok[yi, xi] & (dark[yi, xi] > thr)
            for k in range(n):
                row = np.concatenate([[False], v[k], [False]]).astype(np.int8)
                d = np.diff(row)
                for a0, a1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                    if a1 - a0 >= 5:
                        sh = stroke_shape(np.stack([X[k, a0:a1], Y[k, a0:a1]], 1).astype(np.float32), taper)
                        if sh:
                            shapes.append(sh)

    drift = {}
    def ang(c):
        if c not in drift:
            a_ = angle + rng.normal(0, 6)
            sel = (lab == c) & (region[::4, ::4] > 0)
            if sel.any():
                ys_, xs_ = np.nonzero(sel)
                gx_, gy_ = bgx[ys_ * 4, xs_ * 4].sum(), bgy[ys_ * 4, xs_ * 4].sum()  # gradient points across the band
                if np.hypot(gx_, gy_) > 1e-3:
                    band = (np.degrees(np.arctan2(-gy_, gx_)) + 90) % 180  # band runs perpendicular to it
                    if min(abs(a_ % 180 - band), 180 - abs(a_ % 180 - band)) < 30:
                        a_ = 180 - a_  # mirror: '/' <-> '\\', both natural right-hand pulls
            drift[c] = a_
        return drift[c]
    layer(allowed, ang, 0.18, 0.4)
    layer(xh_ok, lambda c: ang(c) - 80 + rng.normal(0, 4), 0.62, 0.3)
    return shapes


def hatch_strokes(hat, xh, zx, zy, spacing=11, seed=0):
    """Hand-style hatching built from individual pen strokes instead of a repeating pattern.
    Strokes come in clusters of near-parallel lines; each cluster runs along the shaded band it
    sits in (parallel to the band's edge, like an artist following a shadow) with its own small
    turn. Strokes taper at both ends, vary a little in length and bow, and clusters thin out
    toward the light edge of a shaded area. xh (darker) areas get a second, crossing layer.
    Seeded, so sliders don't reshuffle strokes. Returns stroke shapes (see stroke_shape).
    zx/zy: unused for now (surface slope)."""
    H, W = hat.shape
    rng = np.random.default_rng(seed)
    region = ((hat | xh) > 0).astype(np.uint8)
    if not region.any():
        return []
    shapes = []
    grow = cv2.dilate(region, np.ones((7, 7), np.uint8))  # strokes may overshoot the shade a little
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)  # depth into the shaded area
    sp = max(5.0, spacing * 0.9)  # gap between strokes in a cluster
    cell = int(sp * 7)  # one cluster per cell
    rb = cv2.GaussianBlur(region.astype(np.float32), (0, 0), cell * 0.8)  # band shape
    gx, gy = cv2.Sobel(rb, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(rb, cv2.CV_32F, 0, 1, ksize=5)
    gmag = np.hypot(gx, gy)
    gref = np.percentile(gmag[region > 0], 60) + 1e-6

    def layer(mask, turn, kmax=10):
        step = int(cell * 0.75)  # clusters overlap a little: no bare gaps between them
        for cy in range(0, H, step):
            for cx in range(0, W, step):
                x = int(cx + rng.uniform(0, step)); y = int(cy + rng.uniform(0, step))
                if x >= W or y >= H or not mask[y, x]:
                    continue
                d = min(1.0, dist[y, x] / (0.5 * cell))  # 0 at the edge of the shade -> sparse, short
                if rng.random() > 0.6 + 0.4 * d:
                    continue
                # parallel to the shade band's edge; deep inside big areas, a loose diagonal
                ang = np.arctan2(gy[y, x], gx[y, x]) + np.pi / 2 if gmag[y, x] > 0.3 * gref \
                    else np.radians(-40)
                ang += turn + rng.normal(0, 0.18)
                ux, uy = np.cos(ang), np.sin(ang); px, py = -uy, ux
                L = cell * 1.5 * (0.6 + 0.5 * d)
                k = int(rng.integers(max(3, kmax - 5), kmax))
                for j in range(k):
                    off = (j - (k - 1) / 2) * sp * rng.uniform(0.9, 1.1)
                    l = L * rng.uniform(0.85, 1.15)
                    sx = x + px * off + ux * rng.normal(0, 0.06 * l)
                    sy = y + py * off + uy * rng.normal(0, 0.06 * l)
                    bow = rng.normal(0, 0.025 * l)  # slight curve
                    n = 9
                    t = np.linspace(-0.5, 0.5, n)
                    xs = sx + ux * t * l + px * bow * (1 - 4 * t * t)
                    ys = sy + uy * t * l + py * bow * (1 - 4 * t * t)
                    w = rng.uniform(2.0, 3.2)  # pen pressure; tapers toward both ends
                    # keep the run of points around the middle that stays in the shade (slight overshoot ok)
                    xi = np.clip(xs.astype(int), 0, W - 1); yi = np.clip(ys.astype(int), 0, H - 1)
                    ok = grow[yi, xi] > 0
                    m = n // 2
                    if not ok[m]:
                        continue
                    lo = m
                    while lo > 0 and ok[lo - 1]:
                        lo -= 1
                    hi = m
                    while hi < n - 1 and ok[hi + 1]:
                        hi += 1
                    if hi - lo < 2:
                        continue
                    sh = stroke_shape(np.stack([xs[lo:hi + 1], ys[lo:hi + 1]], 1).astype(np.float32),
                                      lambda s_, L_, w=w: w * (0.35 + 0.65 * np.sin(np.pi * s_ / max(L_, 1e-6))))
                    if sh:
                        shapes.append(sh)

    layer(region > 0, 0.0)
    layer(xh > 0, np.radians(rng.uniform(75, 95)), kmax=7)  # crosshatch only where darker, lighter touch
    return shapes


def render(src, masks, depth, mode='car', detail=0.7, light=135.0, elev=40.0, zscale=0.1, parts=(),
           darkness=0.0, spacing=11, outline=6, wipe=None, keep=None, svg=None, style='clean',
           hatch_angle=55.0, badges=(), debug=None):
    """darkness: -0.1..0.1 shifts the black/crosshatch cut-offs; spacing: hatch period px;
    outline: silhouette width px; keep: extra areas drawn like the subject but with no
    cast shadow and a thinner outline (the rock the car is parked on)."""
    H, W = src.shape[:2]
    if masks:  # nearest subject owns overlaps (a person standing in front of a car)
        masks = sorted(masks, key=lambda mk: -np.median(depth[mk > 0]))
        vis, taken = [], np.zeros((H, W), np.uint8)
        for mk in masks:
            vis.append(mk & (1 - taken)); taken |= mk
        subj = taken
    else:
        vis, subj = [], np.ones((H, W), np.uint8)
    if keep is not None and masks:  # green objects win where they overlap the car (scooter in front of a tyre)
        kb = keep.astype(bool)
        vis = [(v & ~kb).astype(np.uint8) for v in vis]
        subj = (subj & ~kb).astype(np.uint8)
    cars = subj
    if keep is not None and masks:
        subj = subj | keep.astype(np.uint8)
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lo, hi = np.percentile(gray[subj > 0], [1, 99.5])  # auto-levels on the subjects
    gray = np.clip((gray - lo) / max(hi - lo, 0.2), 0, 1)
    gray0 = gray
    smed = np.median(gray[subj > 0])
    if np.median(gray) < 0.25 and smed < 0.25:  # night / dark garage (not a white car at dusk):
        gray = gray ** np.float32(max(0.55, np.log(0.28) / np.log(max(smed, 0.02))))  # gentle midtone lift

    ys, xs = np.nonzero(subj)
    dlo, dhi = np.percentile(depth[subj > 0], [1, 99])
    dn = np.clip((depth - dlo) / (dhi - dlo + 1e-6), 0, 1).astype(np.float32)
    # height field in px: subject's depth range = zscale * its width (calibration knob, depth is relative)
    z = cv2.GaussianBlur(dn, (0, 0), 4) * np.float32(zscale * (xs.max() - xs.min()))
    zx, zy = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=5) / 128, cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=5) / 128

    g = cv2.bilateralFilter((gray * 255).astype(np.uint8), 7, 30, 7).astype(np.float32) / 255
    inner = cv2.erode(subj, np.ones((5, 5), np.uint8)) if masks else subj
    lines = xdog(g, detail, inner)
    pm = np.zeros((H, W), np.uint8)
    if len(parts):  # headlights, grille, wheels: finer pen
        for b in parts:
            pm[int(b[1]):int(b[3]), int(b[0]):int(b[2])] = 1
        pm &= inner
        lines = np.where(pm > 0, xdog(g, min(1.0, detail + 0.3), pm), lines).astype(np.uint8)
    lines |= long_lines(g, detail, inner, 0.12 * max(H, W))
    k = np.ones((9, 9), np.uint8)
    dl = cv2.GaussianBlur(dn, (0, 0), 1)
    jump = ((cv2.dilate(dl, k) - cv2.erode(dl, k)) > 0.04).astype(np.uint8)  # occlusion edge
    thick = cv2.dilate(lines & jump, np.ones((3, 3), np.uint8))

    n = np.dstack([-zx, -zy, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    a, e = np.radians(light), np.radians(elev)
    shade = n @ np.array([np.cos(a) * np.cos(e), -np.sin(a) * np.cos(e), np.sin(e)], np.float32)

    # Tone -> black / crosshatch / hatch / paper. Smooth areas (paint) use a coarse blur so they
    # come out as clean masses; textured areas (grilles, wheels, lettering) a fine blur so bars
    # survive. Each subject's paint tone is measured: on a dark car (a black car in sun reads
    # mid-grey) the cut-offs ride above its paint, so it still reads black with paper highlights.
    mu = cv2.GaussianBlur(gray, (0, 0), 8)
    smooth = np.sqrt(np.maximum(cv2.GaussianBlur(gray * gray, (0, 0), 8) - mu * mu, 0)) < 0.07
    fsig = 2.5 - 1.5 * detail
    gc = cv2.createCLAHE(3.0, (16, 16)).apply((gray * 255).astype(np.uint8)).astype(np.float32) / 255
    # Shaded parts (a tire under the body): in deep shade tread has so little contrast it looks
    # "smooth" like paint, and on a dark car it would be filled solid. Inside detected parts,
    # dark areas are never paint and are judged on local contrast so tread and rims survive.
    # ponytail: 0.25 cut-off eyeballed on 11.png
    shaded_part = (pm > 0) & (mu < 0.25)
    smooth &= ~shaded_part
    shaded_tex = ~smooth & (mu < 0.25)
    tone = np.where(smooth, mu, cv2.GaussianBlur(np.where(shaded_tex, 0.75 * gc, gray), (0, 0), fsig))
    c_blk = np.full((H, W), 0.15, np.float32)  # light subjects / full frame
    c_x = np.full((H, W), 0.22, np.float32)
    # light car: hatching from shade alone (brightness would hatch reflections); full frame: also
    # brightness midtones (skin, fabric, engine parts have no paint reflections to worry about)
    c_h = np.full((H, W), 0.0 if masks else 0.4, np.float32)
    darkobj = np.zeros((H, W), bool)
    for v in vis:
        sel = smooth & (v > 0)
        paint = np.median(mu[sel]) if sel.any() else 0.5
        if debug:
            print(f'  subject paint tone {paint:.2f}')
        if paint < 0.4:
            o = v > 0
            c_blk[o], c_x[o], c_h[o] = paint + 0.06, paint + 0.14, paint + 0.25
            darkobj |= o
    darkobj &= ~shaded_part  # no speckle fill inside shaded tires/grilles
    c_blk += darkness; c_x += darkness; c_h += darkness * (c_h > 0)
    black = (tone < c_blk) & (subj > 0)
    xh = ((tone < c_x) | (shade < 0.05)) & (subj > 0) & ~black
    hat = ((shade < 0.45) | (tone < c_h)) & (subj > 0) & ~black & ~xh

    def clean(b, open_k):
        b = b.astype(np.uint8)
        dk = (cv2.medianBlur(b * 255, 9) > 127) & darkobj  # despeckle dusty paint on dark cars
        b = np.where(darkobj, dk, cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8)))
        return drop_small(b.astype(np.uint8), 300)

    black, xh = clean(black, 3), clean(xh, 5)
    hat = cv2.morphologyEx(hat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) & (1 - black) & (1 - xh)

    # Every mark is a pen-stroke shape (lines, hatching, outlines); solid blacks and the cast
    # shadow are filled areas. The same data gives the raster and, on request, the SVG.
    rng = np.random.default_rng(7)  # seeded: pen pressure doesn't change between slider moves
    heavy = cv2.dilate(jump, np.ones((5, 5), np.uint8))
    lm = (lines | thick).astype(np.uint8)
    shapes = pen_lines(lm & (1 - pm), rng, 2.1, heavy=heavy, heavy_base=3.8)
    shapes += pen_lines(lm & pm, rng, 1.9, heavy=heavy, heavy_base=3.2, min_len=3, eps=0.6)  # parts: keep fine detail
    if style == 'sketchy':
        shapes += hatch_strokes(hat, xh, zx, zy, spacing)
    else:
        shapes += hatch_clean(hat, xh, black, subj, spacing, hatch_angle)

    # white-line detail inside blacks: bright ridges (chrome bars in a shaded grille, trim)
    # from a local-contrast-boosted image are carved back out of textured black areas
    carve = (dog(gc, detail) > 0.025) & ((black | xh) > 0) & ~smooth
    fills = black & (1 - drop_small(carve.astype(np.uint8), 30, np.ones((3, 3))))

    def outlines(m, width):
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            if cv2.contourArea(c) > 500:
                p = smooth_stroke(c.reshape(-1, 2).astype(np.float32), closed=True, eps=2.0)
                if len(p) >= 3:
                    sh = stroke_shape(p, pen_width(width, rng, closed=True), closed=True)
                    if sh:
                        shapes.append(sh)

    gshadow = None
    if masks:
        gshadow = ground_shadow(gray, cars, exclude=wipe)  # added after the red-brush wipe: red never chews the shadow
        if keep is not None:
            gshadow &= (~keep.astype(bool)).astype(np.uint8)  # never over a kept object
        if outline > 0:
            for v in vis:
                outlines(v, outline)
    if keep is not None and masks and outline > 0:  # kept scenery: thinner outline than the car
        outlines(keep.astype(np.uint8) & (1 - cars), max(2, outline / 2))
    if mode == 'bg':  # rest of the scene: thin pen lines, blacks only for big dark masses
        rest = (cv2.dilate(subj, np.ones((15, 15), np.uint8)) == 0).astype(np.uint8)
        shapes += pen_lines(xdog(g, detail * 0.6, rest, scale=1.3), rng, 1.6)
        fills |= drop_small(((cv2.GaussianBlur(gray0, (0, 0), 3) < 0.12) & (rest > 0)).astype(np.uint8), 5000)  # unlifted: night sky stays black

    if debug:
        cv2.imwrite(f'{debug}_shade.png', (np.clip(shade, 0, 1) * 255 * subj).astype(np.uint8))
        cv2.imwrite(f'{debug}_jump.png', jump * 255)
        cv2.imwrite(f'{debug}_mask.png', subj * 255)

    if len(badges) and masks:  # lettering: crisp two-tone straight from the photo (Otsu per badge)
        g8 = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)  # raw photo: levels/lift would crush the letters
        for b in badges:
            x0, y0 = max(0, int(b[0]) - 3), max(0, int(b[1]) - 3)
            x1, y1 = min(W, int(b[2]) + 3), min(H, int(b[3]) + 3)
            if subj[y0:y1, x0:x1].mean() < 0.6:
                continue
            roi = g8[y0:y1, x0:x1].astype(np.float32)
            up = cv2.GaussianBlur(cv2.resize(roi, None, fx=4, fy=4, interpolation=cv2.INTER_LANCZOS4), (0, 0), 1.5)
            lettr = (up < cv2.GaussianBlur(up, (0, 0), 12) + 4).astype(np.float32)  # darker than surroundings = ink
            fills[y0:y1, x0:x1] = (cv2.resize(lettr, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 0.5)
            shapes = [sh for sh in shapes if not all(x0 <= r[:, 0].mean() < x1 and y0 <= r[:, 1].mean() < y1 for r in sh)]
    ink = fill_shapes(H, W, shapes) | fills
    wiped = None
    if wipe is not None:  # user's red brush: blank paper there, whatever the mode
        wiped = cv2.dilate(wipe.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        ink[wiped > 0] = 0
    if gshadow is not None:
        ink |= gshadow
        fills = fills | gshadow
    out = np.where(ink > 0, 0, 255).astype(np.uint8)
    box = (0, 0, W, H)
    if mode == 'car' and ink.any():
        ys, xs = np.nonzero(ink)
        pad = 40
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad), min(H, ys.max() + pad))
        out = out[box[1]:box[3], box[0]:box[2]]
    if svg:
        return out, to_svg(shapes, fills, wiped, box, svg)
    return out


def _d(ring, close=True):
    return 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in ring) + (' Z' if close else '')


def to_svg(shapes, fills, wiped, box, style='paper'):
    """Vector drawing: each stroke is its own filled path (variable width survives), solid blacks
    are one even-odd path traced from the fill mask, the red-brush wipe is an SVG mask.
    style: 'paper' (off-white + charcoal ink, like the paper look) or 'plain' (white + black)."""
    x0, y0, x1, y1 = box
    paper_c, ink_c = ('#f6f3ec', '#2a2826') if style == 'paper' else ('#ffffff', '#000000')
    cnts, _ = cv2.findContours(fills.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    fill_d = ' '.join(_d(cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)) for c in cnts if len(c) >= 3)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {x1 - x0} {y1 - y0}" '
             f'width="{x1 - x0}" height="{y1 - y0}">',
             f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{paper_c}"/>']
    g = f'<g fill="{ink_c}" stroke="none"'
    if wiped is not None and wiped.any():
        wc, _ = cv2.findContours(wiped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        parts.append(f'<mask id="wipe"><rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#fff"/>'
                     f'<path fill="#000" d="{" ".join(_d(c.reshape(-1, 2)) for c in wc)}"/></mask>')
        g += ' mask="url(#wipe)"'
    parts.append(g + '>')
    if fill_d:
        parts.append(f'<path fill-rule="evenodd" d="{fill_d}"/>')
    for rings in shapes:  # one path per stroke: overlapping strokes can't cancel each other out
        parts.append(f'<path d="{" ".join(_d(r) for r in rings)}"/>')
    parts.append('</g></svg>')
    return '\n'.join(parts)


@functools.lru_cache(None)
def _grain():
    """Paper grain from a real scan (paper_grain.png: high-passed, stored as 128 + 6*grain),
    mirror-tiled so it has no seams, used at native resolution (upscaling made it look soft)."""
    g = (imread(Path(__file__).with_name('paper_grain.png'), 0).astype(np.float32) - 128) / 6
    g = np.vstack([np.hstack([g, g[:, ::-1]]), np.hstack([g[::-1], g[::-1, ::-1]])])
    return g / (g.std() + 1e-6)


def cover(img, H, W):
    """Scale an image to cover H x W (keep aspect), centre-crop."""
    s = max(H / img.shape[0], W / img.shape[1])
    r = cv2.resize(img, (max(W, round(img.shape[1] * s)), max(H, round(img.shape[0] * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    y, x = (r.shape[0] - H) // 2, (r.shape[1] - W) // 2
    return r[y:y + H, x:x + W]


def default_sheet():
    """paper.jpg / paper.png next to this file, if the user dropped one in. RGB or None."""
    for n in ('paper.jpg', 'paper.jpeg', 'paper.png'):
        p = Path(__file__).with_name(n)
        if p.exists():
            return cv2.cvtColor(imread(p), cv2.COLOR_BGR2RGB)
    return None


def paper(out, seed=0, sheet=None):
    """Finishing pass: binary drawing (0 = ink, 255 = paper) -> RGB that looks like marker on
    paper. Off-white paper with grain from a real scan, off-black ink that the paper tooth
    shows through a little, streaks inside big solid blacks, and slightly ragged edges (bleed).
    sheet: optional RGB photo/scan of a whole sheet of paper. The drawing is laid over the full
    sheet (scaled to cover, not tiled) and the ink is multiplied into it, so the sheet's own
    tone, grain and lighting show through. Use a scan at least as big as the drawing (~2400px+)
    or it gets upscaled and looks soft."""
    H, W = out.shape
    rng = np.random.default_rng(seed)

    def noise(cell, aniso=1):
        n = rng.standard_normal((max(2, H // cell), max(2, W // (cell * aniso)))).astype(np.float32)
        n = cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
        return n / (n.std() + 1e-6)

    g = _grain()
    g = np.tile(g, (H // g.shape[0] + 1, W // g.shape[1] + 1))[:H, :W]
    ink = (out < 128).astype(np.float32)
    # bleed: soften, then re-threshold against the grain so edges catch on the paper tooth
    a = cv2.GaussianBlur(ink, (0, 0), 0.9)
    a = np.clip((a - 0.5 + 0.08 * g) * 3 + 0.5, 0, 1)
    P = np.clip(np.array([246, 243, 236], np.float32)[None, None] + (4.0 * g + 1.5 * noise(80))[..., None], 0, 255)
    # ink ~#2a2826 (soft charcoal): grain shows through faintly; marker passes visible inside wide blacks
    solid = cv2.distanceTransform((out < 128).astype(np.uint8), cv2.DIST_L2, 3)
    streak = cv2.GaussianBlur(noise(3), (0, 0), sigmaX=1, sigmaY=12)
    lift = np.clip((solid - 4) / 10, 0, 1) * np.clip(streak, 0, None) * 7 + 2.0 * g + 0.7 * noise(40)  # low: big blotches looked mottled
    I = np.clip(np.array([42, 40, 38], np.float32)[None, None] + lift[..., None], 0, 255)
    if sheet is not None:  # full sheet as the backdrop; ink multiplied in like real ink on paper
        P = cover(sheet, H, W).astype(np.float32)
        I = P * (I / 246.0)
    return np.clip(P * (1 - a[..., None]) + I * a[..., None], 0, 255).astype(np.uint8)


def draw(a, detail=0.7, erase=None, add=None, hide_bg=False, **kw):
    """Fast part: re-run on every slider change with the cached analyze() result.
    Green (`add`) means "keep this object": it is snapped to the whole object(s) under the
    stroke and drawn with its own thinner outline. hide_bg (use with an analyze(mode='bg')
    result) draws only the car plus those objects; the whole frame is available, so objects
    outside the car crop can be added."""
    wipe = to_crop(a, erase) if erase is not None and erase.any() else None
    keep = None
    if a['raw'] is not None and add is not None and add.any():  # SAM snap: cache per stroke set
        key = hash(np.packbits(add).tobytes())
        if a.get('snap_key') != key:
            a['snap_key'], a['snap'] = key, snap_keep(a, add)
        keep = None if a['snap'] is None else a['snap'].copy()
        if keep is not None and wipe is not None:
            keep &= ~wipe
    mode = 'car' if hide_bg and a['raw'] is not None else a['mode']
    if mode == 'full':  # interiors / engine bays: everything is subject, so push detail
        detail = min(1.0, detail + 0.15)
    return render(a['crop'], subject_masks(a, erase), a['depth'], mode, detail, parts=a['parts'], badges=a.get('badges', []),
                  wipe=wipe, keep=keep, **kw)


def run(path, box=None, erase=None, mode='auto', detail=0.7, fast=False, **kw):
    a = analyze(imread(path), box, mode, fast)
    e = imread(erase, 0) > 127 if erase else None
    return draw(a, detail, erase=e, **kw), a['mode']


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('photo')
    p.add_argument('--box', type=lambda s: [int(v) for v in s.split(',')], help='x0,y0,x1,y1: draw only this')
    p.add_argument('--erase', help='eraser mask: white = not subject')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--full', action='store_const', const='full', dest='mode', help='whole frame, no subject')
    g.add_argument('--bg', action='store_const', const='bg', dest='mode', help='subjects + background in thin lines')
    p.add_argument('--detail', type=float, default=0.7)
    p.add_argument('--light', type=float, default=135.0, help='light azimuth, deg (0 right, 90 top)')
    p.add_argument('--elev', type=float, default=40.0, help='light elevation, deg')
    p.add_argument('--zscale', type=float, default=0.1, help='depth relief; higher = more hatching')
    p.add_argument('--debug', action='store_true', help='also write shade/jump/mask maps')
    p.add_argument('--paper', action='store_true', help='off-white paper + soft black ink finish')
    p.add_argument('--sheet', help='photo/scan of a full sheet of paper to draw on (with --paper)')
    p.add_argument('--style', choices=['clean', 'sketchy'], default='clean')
    p.add_argument('--hatch-angle', type=float, default=55.0, help='clean style; 55 = / (right-handed)')
    p.add_argument('--fast', action='store_true', help='for slow computers: ~2x faster analysis, slightly less fine detail')
    p.add_argument('-o', '--out')
    a = p.parse_args()
    stem = Path(a.photo).with_suffix('')
    (out, svg), mode = run(a.photo, a.box, a.erase, a.mode or 'auto', a.detail, fast=a.fast, light=a.light, elev=a.elev,
                           zscale=a.zscale, svg='paper' if a.paper else 'plain', style=a.style,
                           hatch_angle=a.hatch_angle, debug=f'{stem}' if a.debug else None)
    Path(a.out or f'{stem}_ink.png').with_suffix('.svg').write_text(svg)
    if a.paper:
        sh = cv2.cvtColor(imread(a.sheet), cv2.COLOR_BGR2RGB) if a.sheet else default_sheet()
        out = cv2.cvtColor(paper(out, sheet=sh), cv2.COLOR_RGB2BGR)
    imwrite(a.out or f'{stem}_ink.png', out)
    print(f'{mode} mode -> {a.out or f"{stem}_ink.png"} (+ .svg)')
