"""What the three removal add-ons share: reading Subtitld's request, its frames and its selection, what to
take out of it, and writing the patches back.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

The same file is in addon-opencv-inpaint, addon-lama and addon-propainter; each add-on only fills the
holes its own way (`fill` in `run`).

The request (`video.patch`, VIDEO_LAYERS_PLAN.md in Subtitld)
-------------------------------------------------------------
    {effect, frames_path, frames_rect: [x, y, w, h], start_frame, end_frame, fps, width, height,
     region: [x, y, w, h] | null, mask_path | null, output_dir, options}

frames_path is a lossless FFV1 video of the area frames_rect of the picture, frames start_frame up to
end_frame. The effect works on a selection ("selection": true in the manifest): mask_path is a grey FFV1
video of the same area, frame for frame, white where the selection is on that frame (it moves with the
layer's keys, or is the layer's mask). A Subtitld without it sends region alone: the selection is then
that rectangle on every frame.

What is taken out (`options`)
-----------------------------
    what   'all': all of the selection; 'light' / 'dark': only light (or dark) letters in it, with their
           outline, for burned-in subtitles and captions
    grow   pixels the hole grows by around what is taken out (an outline, a soft edge, compression)

The answer: patches.json {patches: [{frame, x, y, w, h, file}]}, one PNG a frame where something was
taken out: the filled picture over the hole, a soft edge around it, clear elsewhere.

While it works, `partial` messages {patches, through} tell the frames finished since the last one: every
frame before `through` is done, so Subtitld (27.01) shows them before the rest are made. An older one
passes them over.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib

import numpy as np

FEATHER = 2          # pixels of soft edge around a hole
LIGHT_LEVEL = 165    # brightness from which a pixel counts as a light letter's (0..255)
DARK_LEVEL = 70      # brightness up to which one counts as a dark letter's
OUTLINE = 3          # pixels of outline taken with the letters
STROKES_IN_HEIGHT = 14   # a letter's stroke is about the selection's height over this
STROKE_LEAST, STROKE_MOST = 2, 12
PART_SECONDS = 0.25   # the frames finished are told this often at most


class BadRequest(Exception):
    pass


class Cancelled(Exception):
    pass


class ReadFailed(Exception):
    """FFmpeg read nothing of a video Subtitld wrote."""


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
def _rect(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise BadRequest(f'{name} must be four whole numbers')
    try:
        out = [int(round(float(v))) for v in value]
    except (TypeError, ValueError):
        raise BadRequest(f'{name} must be four whole numbers') from None
    if out[2] <= 0 or out[3] <= 0:
        raise BadRequest(f'{name} is empty')
    return out


def parse(params, settings):
    """The request checked, with the options cleaned against `settings` (the effect's fields)."""
    path = params.get('frames_path')
    if not isinstance(path, str) or not os.path.isfile(path):
        raise BadRequest('frames_path is not a file')
    mask = params.get('mask_path')
    if mask is not None and (not isinstance(mask, str) or not os.path.isfile(mask)):
        raise BadRequest('mask_path is not a file')
    out_dir = params.get('output_dir')
    if not isinstance(out_dir, str) or not os.path.isdir(out_dir):
        raise BadRequest('output_dir is not a folder')
    rect = _rect(params.get('frames_rect'), 'frames_rect')
    try:
        first, end = int(params['start_frame']), int(params['end_frame'])
    except (KeyError, TypeError, ValueError):
        raise BadRequest('start_frame and end_frame must be whole numbers') from None
    if end <= first:
        raise BadRequest('there are no frames')
    region = params.get('region')
    region = _rect(region, 'region') if region is not None else None
    if mask is None and region is None:
        raise BadRequest('nothing is selected: no mask_path and no region')
    return {'frames': path, 'mask': mask, 'rect': rect, 'first': first, 'end': end, 'region': region,
            'out': out_dir, 'fps': float(params.get('fps') or 25.0),
            'options': options(settings, params.get('options'))}


def options(settings, given):
    """`given` cleaned: each field of `settings` at its default where it is missing or wrong."""
    given = given if isinstance(given, dict) else {}
    out = {}
    for field in settings:
        key, value = field['key'], given.get(field['key'], field.get('default'))
        kind = field.get('type')
        try:
            if kind == 'int':
                value = int(round(float(value)))
                value = max(field.get('min', value), min(field.get('max', value), value))
            elif kind == 'bool':
                value = bool(value)
            elif kind == 'select':
                allowed = [option['value'] for option in field.get('options') or []]
                value = value if value in allowed else field.get('default')
        except (TypeError, ValueError):
            value = field.get('default')
        out[key] = value
    return out


# ---------------------------------------------------------------------------
# Frames in, patches out
# ---------------------------------------------------------------------------
def ffmpeg():
    """The FFmpeg Subtitld ships (a frozen install has none on PATH), else the system's."""
    found = os.environ.get('SUBTITLD_FFMPEG_EXECUTABLE')
    if found and os.path.isfile(found):
        return found
    return shutil.which('ffmpeg') or 'ffmpeg'


def outside_env():
    """The environment for a program from outside the bundle: a PyInstaller bundle points the library path at
    its own libraries (an older libstdc++ among them), which FFmpeg's would not load with."""
    env = dict(os.environ)
    if getattr(sys, 'frozen', False):
        for name in ('LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH'):
            original = env.pop(name + '_ORIG', None)
            if original is not None:
                env[name] = original
            else:
                env.pop(name, None)
    return env


class Reader:
    """The frames of an FFV1 video one after another, as numpy arrays (H, W, channels)."""

    def __init__(self, path, width, height, grey=False):
        self.shape = (height, width) if grey else (height, width, 3)
        self.size = width * height * (1 if grey else 3)
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if sys.platform == 'win32' else 0
        self.path = path
        try:
            self.process = subprocess.Popen([ffmpeg(), '-v', 'error', '-nostdin', '-i', path, '-f', 'rawvideo',
                                             '-pix_fmt', 'gray' if grey else 'rgb24', '-'],
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags,
                                            env=outside_env())
        except OSError as error:
            raise ReadFailed(f'FFmpeg could not be started ({error})') from None

    def read(self):
        data = self.process.stdout.read(self.size)
        if len(data) < self.size:
            return None
        return np.frombuffer(data, np.uint8).reshape(self.shape)

    def failure(self):
        """What FFmpeg said, when it read nothing."""
        try:
            self.process.wait(timeout=10)
            said = self.process.stderr.read().decode('utf-8', 'replace').strip()
        except (OSError, subprocess.TimeoutExpired):
            said = ''
        return said.splitlines()[-1] if said else f'exit code {self.process.returncode}'

    def close(self):
        for stream in (self.process.stdout, self.process.stderr):
            try:
                stream.close()
            except OSError:
                pass
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


def frames(request):
    """(frame number, picture, selection) for each frame, the selection white where it is (uint8)."""
    x, y, w, h = request['rect']
    pictures = Reader(request['frames'], w, h)
    masks = Reader(request['mask'], w, h, grey=True) if request['mask'] else None
    still = None
    if masks is None:
        rx, ry, rw, rh = request['region']
        still = np.zeros((h, w), np.uint8)
        still[max(0, ry - y):max(0, ry - y + rh), max(0, rx - x):max(0, rx - x + rw)] = 255
    try:
        for number in range(request['first'], request['end']):
            picture = pictures.read()
            if picture is None:
                if number == request['first']:
                    raise ReadFailed(f'the frames could not be read: {pictures.failure()}')
                return
            selection = still if masks is None else masks.read()
            if selection is None:
                if number == request['first']:
                    raise ReadFailed(f'the selection could not be read: {masks.failure()}')
                return
            yield number, picture, selection
    finally:
        pictures.close()
        if masks is not None:
            masks.close()


def png(rgba):
    """An RGBA PNG of a (H, W, 4) uint8 array."""
    height, width = rgba.shape[:2]

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    rows = np.empty((height, width * 4 + 1), np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = rgba.reshape(height, width * 4)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(rows.tobytes(), 3)) + chunk(b'IEND', b''))


class Writer:
    """Patches written to output_dir as they come, and patches.json at the end."""

    def __init__(self, request):
        self.request = request
        self.patches = []

    def add(self, number, filled, hole):
        """`filled` (H, W, 3) laid where `hole` (H, W, uint8 0..255, soft at its edge) is."""
        rows, columns = np.nonzero(hole.any(axis=1))[0], np.nonzero(hole.any(axis=0))[0]
        if not len(rows):
            return
        top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
        rgba = np.empty((bottom - top, right - left, 4), np.uint8)
        rgba[..., :3] = filled[top:bottom, left:right]
        rgba[..., 3] = hole[top:bottom, left:right]
        name = f'{number}.png'
        with open(os.path.join(self.request['out'], name), 'wb') as handle:
            handle.write(png(rgba))
        x, y = self.request['rect'][:2]
        self.patches.append({'frame': int(number), 'x': int(x + left), 'y': int(y + top),
                             'w': int(right - left), 'h': int(bottom - top), 'file': name})

    def finish(self):
        path = os.path.join(self.request['out'], 'patches.json')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'patches': self.patches}, handle)
        return path


# ---------------------------------------------------------------------------
# What is taken out
# ---------------------------------------------------------------------------
def _shift_max(values, radius, axis):
    out = values.copy()
    for step in range(1, radius + 1):
        ahead = np.roll(values, step, axis)
        behind = np.roll(values, -step, axis)
        if axis == 0:
            ahead[:step] = 0
            behind[-step:] = 0
        else:
            ahead[:, :step] = 0
            behind[:, -step:] = 0
        np.maximum(out, ahead, out=out)
        np.maximum(out, behind, out=out)
    return out


def grow(mask, radius):
    """`mask` (uint8) grown by `radius` pixels (a square: the same in every direction along the axes)."""
    radius = int(radius)
    if radius <= 0:
        return mask
    return _shift_max(_shift_max(mask, radius, 0), radius, 1)


def soften(mask, radius):
    """`mask` (uint8) with a soft edge `radius` pixels wide, by a box blur, held at 255 inside."""
    radius = int(radius)
    if radius <= 0:
        return mask
    values = mask.astype(np.float32)
    for axis in (0, 1):
        widths = [(radius + 1, radius), (0, 0)] if axis == 0 else [(0, 0), (radius + 1, radius)]
        padded = np.pad(values, widths, mode='edge')
        total = np.cumsum(padded, axis=axis)
        size = 2 * radius + 1
        values = (np.take(total, range(size, total.shape[axis]), axis=axis)
                  - np.take(total, range(0, total.shape[axis] - size), axis=axis)) / size
    return np.maximum(values, mask).clip(0, 255).astype(np.uint8)


def shrink(mask, radius):
    """`mask` (uint8) shrunk by `radius` pixels."""
    return 255 - grow(255 - mask, radius)


def brightness(picture):
    return (picture[..., 0] * 0.299 + picture[..., 1] * 0.587 + picture[..., 2] * 0.114).astype(np.float32)


def hole(picture, selection, what, grown):
    """What is taken out of `picture` (H, W, 3) on a frame: all of its selection (uint8, 0..255), or the
    light or dark letters in it with their outline; grown by `grown` pixels, inside the selection grown as
    much. A hard mask (0 or 255)."""
    selected = selection >= 128
    if what in ('light', 'dark'):
        level = brightness(picture)
        letters = (level >= LIGHT_LEVEL) if what == 'light' else (level <= DARK_LEVEL)
        letters &= selected
        # Letters are strokes: what stays after taking away everything wider than a stroke (a top-hat) is
        # them, not a light wall or sky behind them.
        rows = np.nonzero(selected.any(axis=1))[0]
        stroke = int(min(STROKE_MOST, max(STROKE_LEAST, (rows[-1] - rows[0] + 1) / STROKES_IN_HEIGHT))) \
            if len(rows) else STROKE_LEAST
        wide = grow(shrink(letters.astype(np.uint8) * 255, stroke), stroke) > 0
        letters &= ~wide
        out = grow(letters.astype(np.uint8) * 255, OUTLINE + int(grown))
        return np.where(grow(selected.astype(np.uint8) * 255, int(grown)) > 0, out, 0).astype(np.uint8)
    return grow(selected.astype(np.uint8) * 255, int(grown))


def edge(taken):
    """The alpha a patch is laid with: the hole, and a soft edge around it."""
    return soften(grow(taken, FEATHER // 2), FEATHER)


# ---------------------------------------------------------------------------
# One request
# ---------------------------------------------------------------------------
def run(request, fill, report=lambda done, total: None, cancelled=lambda: False, window=1, overlap=0,
        part=None):
    """Take what the request says out of each of its frames with `fill`, and write the patches.

    `fill(pictures, holes)` gets lists of `window` frames at most (H, W, 3 uint8 pictures and their H, W
    uint8 holes, 255 where to fill) and returns the filled pictures. Windows after the first start
    `overlap` frames before the last one ended, and the frames they share are blended.
    `part(patches, through)`, when given, is told the patches written since the last time as frames are
    finished, every frame before `through` being done. Returns patches.json's path."""
    writer = Writer(request)
    total = request['end'] - request['first']
    what, grown = request['options'].get('what', 'all'), request['options'].get('grow', 2)
    pending = []       # (number, picture, hole) not yet filled
    held = []          # (number, filled, hole) from the last window, for the overlap
    done = 0
    told, told_at = 0, time.monotonic()

    def flush(final=False):
        nonlocal pending, held, done, told, told_at
        if cancelled():
            raise Cancelled()
        if not pending:
            return
        if final and len(pending) == len(held):
            # Nothing came after the last window: what it kept back is filled already.
            out = [item[1] for item in held]
            held = []
        elif not any(item[2].any() for item in pending):
            out = [item[1] for item in pending]
        else:
            out = fill([item[1] for item in pending], [item[2] for item in pending])
        shared = len(held)
        for index, (number, picture, taken) in enumerate(pending):
            result = out[index]
            if index < shared:
                weight = (index + 1) / (shared + 1)
                result = (held[index][1].astype(np.float32) * (1 - weight)
                          + result.astype(np.float32) * weight).round().astype(np.uint8)
            if index < len(pending) - (0 if final else overlap):
                if taken.any():
                    writer.add(number, result, edge(taken))
                done += 1
                report(done, total)
        if part is not None and not final and time.monotonic() - told_at >= PART_SECONDS:
            part(writer.patches[told:], request['first'] + done)
            told, told_at = len(writer.patches), time.monotonic()
        if final:
            pending, held = [], []
            return
        keep = pending[len(pending) - overlap:] if overlap else []
        held = [(number, out[len(pending) - overlap + i], taken) for i, (number, _p, taken) in enumerate(keep)]
        pending = list(keep)

    for number, picture, selection in frames(request):
        if cancelled():
            raise Cancelled()
        pending.append((number, picture, hole(picture, selection, what, grown)))
        if len(pending) >= window:
            flush()
    flush(final=True)
    return writer.finish()
