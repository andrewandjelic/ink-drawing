"""Local web UI for ink.py.  Run:  python app.py   (or double-click "Ink Drawing.command")"""
import hashlib
import sys
import tempfile

import cv2
import gradio as gr
import numpy as np

import ink

MODES = {'Automatic': 'auto', 'Just the car': 'car', 'Car + background': 'bg', 'Whole photo': 'full'}
RED, GREEN = '#ff2a2a', '#22cc44'
_cache = {}  # (photo hash, mode, fast) -> analyze() result. ponytail: last 3 photos kept in RAM


def analysis(photo, mode, fast=False):
    key = (hashlib.md5(photo.tobytes()).hexdigest(), mode, fast)
    if key not in _cache:
        if len(_cache) >= 3:
            _cache.pop(next(iter(_cache)))
        _cache[key] = ink.analyze(cv2.cvtColor(photo, cv2.COLOR_RGB2BGR), mode=mode, fast=fast)
    return _cache[key]


def brush_masks(ed, shape):
    """Red strokes = remove from drawing, green = add. Read from the editor's paint layers."""
    erase, add = np.zeros(shape, bool), np.zeros(shape, bool)
    for layer in ed.get('layers') or []:
        if layer is None or layer.shape[2] < 4 or layer.shape[:2] != shape:
            continue
        on = layer[:, :, 3] > 0
        r, g = layer[:, :, 0].astype(int), layer[:, :, 1].astype(int)
        erase |= on & (r > g)
        add |= on & (g > r)
    return erase, add


NOTES = {'car': 'Drew the car.', 'bg': 'Drew the car and the background.',
         'full': 'Drew the whole photo (no car cut-out).'}


def make(ed, style, hide_bg, paper_look, mode_label, detail, darkness, light, elev, zscale, spacing, outline, hatch_angle, sheet,
         fast=False):
    if not ed or ed.get('background') is None:
        return None, None, ''
    photo = ed['background'][:, :, :3]
    a = analysis(photo, 'bg' if hide_bg else MODES[mode_label], fast)
    erase, add = brush_masks(ed, photo.shape[:2])
    hide = hide_bg and a['raw'] is not None
    out, svg = ink.draw(a, detail, erase=erase, add=add, hide_bg=hide, light=light, elev=elev, zscale=zscale,
                        darkness=darkness, spacing=int(spacing), outline=int(outline),
                        svg='paper' if paper_look else 'plain', style=style.lower(), hatch_angle=hatch_angle)
    f = tempfile.NamedTemporaryFile(suffix='.png', prefix='ink_', delete=False)
    fs = tempfile.NamedTemporaryFile(suffix='.svg', prefix='ink_', delete=False, mode='w')
    fs.write(svg); fs.close()
    if paper_look:
        out = ink.paper(out, sheet=sheet if sheet is not None else ink.default_sheet())  # RGB
    ink.imwrite(f.name, cv2.cvtColor(out, cv2.COLOR_RGB2BGR) if out.ndim == 3 else out)
    if hide:
        note = 'Drew the car only. Paint green over anything else you want to keep (cover the whole thing).'
        if add.any():
            note = 'Drew the car plus the green objects.'
    else:
        note = NOTES[a['mode']]
        if add.any():
            note += ' Green has no effect on a whole-photo drawing.' if a['mode'] == 'full' else ' Green objects kept.'
    if hide_bg and a['raw'] is None:
        note = 'No car found, so the whole photo was drawn.'
    if erase.any():
        note += ' Red areas erased.'
    return out, [f.name, fs.name], note


FONT = gr.themes.GoogleFont('Inter')
THEME = gr.themes.Base(primary_hue='neutral', neutral_hue='neutral', radius_size='none',
                       font=[FONT, 'system-ui', 'sans-serif']).set(
    body_background_fill='#000', body_background_fill_dark='#000',
    body_text_color='#fff', body_text_color_dark='#fff',
    body_text_color_subdued='#9a9a9a', body_text_color_subdued_dark='#9a9a9a',
    background_fill_primary='#000', background_fill_primary_dark='#000',
    background_fill_secondary='#0b0b0b', background_fill_secondary_dark='#0b0b0b',
    block_background_fill='#000', block_background_fill_dark='#000',
    block_border_color='#2a2a2a', block_border_color_dark='#2a2a2a', block_border_width='1px',
    block_label_background_fill='#000', block_label_background_fill_dark='#000',
    block_label_text_color='#fff', block_label_text_color_dark='#fff',
    border_color_primary='#2a2a2a', border_color_primary_dark='#2a2a2a',
    input_background_fill='#000', input_background_fill_dark='#000',
    button_primary_background_fill='#fff', button_primary_background_fill_dark='#fff',
    button_primary_background_fill_hover='#d4d4d4', button_primary_background_fill_hover_dark='#d4d4d4',
    button_primary_text_color='#000', button_primary_text_color_dark='#000',
    slider_color='#fff', slider_color_dark='#fff',
    checkbox_background_color_selected='#fff', checkbox_background_color_selected_dark='#fff',
    color_accent='#fff', color_accent_soft='#1a1a1a', color_accent_soft_dark='#1a1a1a',
)
CSS = '''
@import url('https://fonts.googleapis.com/css2?family=Pirata+One&display=swap');
.gradio-container { max-width: 1400px !important; }
#title h1 { font-family: 'Pirata One', 'UnifrakturCook', serif; font-weight: 400; font-size: 4.2rem;
            letter-spacing: .02em; line-height: 1; margin: .2em 0 .1em; color: #fff; }
#title p { color: #9a9a9a; margin: 0 0 .6em; }
.block-label, label > span, .label-wrap span, #redraw, h2 { font-family: 'Pirata One', serif !important;
            font-weight: 400 !important; font-size: 1.2rem !important; letter-spacing: .04em; }
#redraw { font-size: 1.5rem !important; }
input[type=range] { accent-color: #fff; }
footer { display: none !important; }
[data-testid="block-label"] { font-family: 'Pirata One', serif !important; font-size: 1.05rem !important;
            font-weight: 400 !important; letter-spacing: .04em; background: #000 !important; color: #fff !important; }
#download { max-height: 170px; }
#status p { color: #9a9a9a; margin: .3em 0; }
'''

with gr.Blocks(title='Ink Drawing') as app:
    gr.Markdown('# Ink Drawing\n'
                'Drop in a photo · tune the sliders · paint '
                '<span style="color:#ff4d4d">red</span> to remove, '
                '<span style="color:#3ddc65">green</span> to add, then Redraw',
                elem_id='title')
    with gr.Row():
        with gr.Column():
            editor = gr.ImageEditor(label='Photo', type='numpy', height=520,
                                    brush=gr.Brush(colors=[RED, GREEN], color_mode='fixed', default_size=40),
                                    eraser=gr.Eraser(default_size=40), sources=['upload', 'clipboard'])
            detail = gr.Slider(0, 1, 0.7, step=0.05, label='Detail', info='Left: simpler. Right: more lines.')
            darkness = gr.Slider(-0.1, 0.1, 0, step=0.01, label='Darkness', info='Left: lighter. Right: more black.')
            style = gr.Radio(['Clean', 'Sketchy'], value='Clean', label='Style',
                             info='Clean: long, even pen hatching. Sketchy: loose, scratchy strokes.')
            paper_look = gr.Checkbox(True, label='Paper look', info='Off-white paper and soft black ink. Off: pure black and white.')
            hide_bg = gr.Checkbox(False, label='Hide background',
                                  info='Draw only the car. Then paint green over anything else to keep (a rock, a person).')
            # on by default only on Windows PCs without an NVIDIA GPU (Mac and GPU defaults unchanged)
            fast = gr.Checkbox(ink.DEV == 'cpu' and sys.platform == 'win32', label='Fast',
                               info='For slower computers: about twice as fast per new photo, slightly less fine detail.')
            redraw = gr.Button('Redraw', variant='primary', elem_id='redraw')
            pro = gr.Checkbox(False, label='Pro options')
            with gr.Group(visible=False) as pro_box:
                mode = gr.Radio(list(MODES), value='Automatic', label='What to draw')
                light = gr.Slider(0, 360, 135, step=5, label='Light direction (°)', info='0 = from the right, 90 = from above')
                elev = gr.Slider(10, 80, 40, step=5, label='Light height (°)')
                zscale = gr.Slider(0.03, 0.3, 0.1, step=0.01, label='Shading depth', info='Higher = more hatching on curves')
                spacing = gr.Slider(6, 20, 11, step=1, label='Hatch spacing (px)')
                outline = gr.Slider(0, 14, 6, step=1, label='Outline weight (px)')
                hatch_angle = gr.Slider(20, 160, 55, step=5, label='Hatch angle (°)',
                                        info='Clean style. 55 = / (a right-handed stroke), 125 = \\')
                sheet = gr.Image(label='Paper photo (optional)', type='numpy', height=160, sources=['upload'],
                                 image_mode='RGB')
        with gr.Column():
            result = gr.Image(label='Drawing', type='numpy', height=620, format='png')
            status = gr.Markdown('', elem_id='status')
            download = gr.File(label='Download (PNG image + SVG vector)', elem_id='download', height=130, file_count='multiple')

    pro.change(lambda v: gr.update(visible=v), pro, pro_box)
    inputs = [editor, style, hide_bg, paper_look, mode, detail, darkness, light, elev, zscale, spacing, outline, hatch_angle, sheet, fast]
    editor.upload(make, inputs, [result, download, status])
    redraw.click(make, inputs, [result, download, status])
    for s in [sheet, style, hide_bg, paper_look, fast, mode, detail, darkness, light, elev, zscale, spacing, outline, hatch_angle]:
        s.release(make, inputs, [result, download, status]) if isinstance(s, gr.Slider) else s.change(make, inputs, [result, download, status])

if __name__ == '__main__':
    import sys
    app.launch(inbrowser='--open' in sys.argv, theme=THEME, css=CSS)
