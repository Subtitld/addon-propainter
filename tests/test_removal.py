"""What is taken out and how the patches come back (removal.py, the same in the three removal add-ons).

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from conftest import BOX, COUNT, HEIGHT, RECT, WIDTH, request, selection, write
from propainter_addon import __main__ as addon
from propainter_addon import removal


def test_options_are_cleaned():
    out = removal.options(addon.SETTINGS, {'what': 'nonsense', 'grow': 400})
    assert out['what'] == 'all' and out['grow'] == 40
    assert removal.options(addon.SETTINGS, None)['grow'] == 2


def test_bad_requests_are_refused(clip):
    for change in ({'frames_path': '/nowhere'}, {'mask_path': '/nowhere'}, {'output_dir': '/nowhere'},
                   {'frames_rect': [0, 0, 0, 10]}, {'start_frame': 5, 'end_frame': 5},
                   {'mask_path': None, 'region': None}):
        with pytest.raises(removal.BadRequest):
            removal.parse(request(clip, **change), addon.SETTINGS)


def test_grow_and_soften():
    mask = np.zeros((20, 20), np.uint8)
    mask[10, 10] = 255
    assert removal.grow(mask, 2).sum() == 25 * 255
    soft = removal.soften(removal.grow(mask, 3), 2)
    assert soft[10, 10] == 255 and 0 < soft[10, 14] < 255 and soft[0, 0] == 0


def test_letters_only_not_the_light_wall_behind_them():
    picture = np.full((60, 200, 3), 40, np.uint8)
    picture[:, 150:] = 230                     # a light wall in the selection
    picture[20:40, 20:24] = 250                # two strokes of a letter
    picture[20:24, 20:60] = 250
    selected = np.zeros((60, 200), np.uint8)
    selected[10:50, 10:190] = 255
    hole = removal.hole(picture, selected, 'light', 0)
    assert hole[30, 21] and hole[22, 40]
    assert not hole[30, 170], 'the wall is not a letter'
    assert not hole[45, 100], 'the dark picture between the letters stays'
    everything = removal.hole(picture, selected, 'all', 0)
    assert everything[45, 100] and not everything[5, 100]


def test_the_region_alone_when_there_is_no_mask(clip):
    params = request(clip, mask_path=None)
    parsed = removal.parse(params, addon.SETTINGS)
    _number, _picture, selected = next(removal.frames(parsed))
    x, y, w, h = BOX
    assert selected[y + 1, x + 1] == 255 and selected[y - 2, x] == 0


def test_patches_where_the_selection_is_on_each_frame(clip):
    moving = write(clip['tmp'] / 'moving.mkv', selection(moving=True), grey=True)
    parsed = removal.parse(request(clip, mask_path=moving), addon.SETTINGS)
    manifest = removal.run(parsed, lambda pictures, holes: [p.copy() for p in pictures], window=3, overlap=1)
    patches = json.load(open(manifest))['patches']
    assert [p['frame'] for p in patches] == list(range(200, 200 + COUNT))
    lefts = [p['x'] for p in patches]
    assert lefts == sorted(lefts) and lefts[-1] - lefts[0] == 6 * (COUNT - 1)
    for patch in patches:
        assert RECT[0] <= patch['x'] and patch['x'] + patch['w'] <= RECT[0] + WIDTH
        assert RECT[1] <= patch['y'] and patch['y'] + patch['h'] <= RECT[1] + HEIGHT
        assert os.path.isfile(os.path.join(clip['out'], patch['file']))


def test_windows_overlap_and_every_frame_comes_once(clip):
    parsed = removal.parse(request(clip), addon.SETTINGS)
    seen = []

    def fill(pictures, holes):
        seen.append(len(pictures))
        return [p.copy() for p in pictures]
    manifest = removal.run(parsed, fill, window=4, overlap=2)
    assert seen == [4, 4]
    assert len(json.load(open(manifest))['patches']) == COUNT


def test_frames_are_told_as_they_are_finished(clip, monkeypatch):
    monkeypatch.setattr(removal, 'PART_SECONDS', 0)
    parsed = removal.parse(request(clip), [])
    parts = []

    def part(patches, through):
        assert all(os.path.getsize(os.path.join(clip['out'], p['file'])) for p in patches), 'written whole'
        parts.append((list(patches), through))

    manifest = removal.run(parsed, lambda pictures, holes: [p.copy() for p in pictures], window=4, overlap=2, part=part)
    whole = json.load(open(manifest))['patches']
    throughs = [through for _patches, through in parts]
    assert parts and throughs == sorted(set(throughs)) and throughs[-1] < parsed['end']
    told = [p for patches, _through in parts for p in patches]
    assert told == whole[:len(told)]
    at = 0
    for patches, through in parts:
        at += len(patches)
        assert whole[:at] == [p for p in whole if p['frame'] < through]


def test_cancelled(clip):
    parsed = removal.parse(request(clip), addon.SETTINGS)
    with pytest.raises(removal.Cancelled):
        removal.run(parsed, lambda pictures, holes: pictures, cancelled=lambda: True)


def test_png_is_read_back():
    import struct
    import zlib
    rgba = np.zeros((3, 5, 4), np.uint8)
    rgba[1, 2] = (10, 20, 30, 40)
    data = removal.png(rgba)
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    width, height = struct.unpack('>II', data[16:24])
    raw = zlib.decompress(data[data.index(b'IDAT') + 4:data.index(b'IEND') - 8])
    rows = np.frombuffer(raw, np.uint8).reshape(height, width * 4 + 1)[:, 1:].reshape(height, width, 4)
    assert (width, height) == (5, 3) and (rows == rgba).all()


def test_a_video_that_cannot_be_read_says_so(clip):
    broken = clip['tmp'] / 'broken.mkv'
    broken.write_bytes(b'not a video')
    parsed = removal.parse(request(clip, frames_path=str(broken)), addon.SETTINGS)
    with pytest.raises(removal.ReadFailed, match='frames could not be read'):
        removal.run(parsed, lambda pictures, holes: pictures)


def test_ffmpeg_gets_the_library_path_from_outside_the_bundle(monkeypatch):
    import sys
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setenv('LD_LIBRARY_PATH', '/bundle/_internal')
    monkeypatch.setenv('LD_LIBRARY_PATH_ORIG', '/usr/local/lib')
    assert removal.outside_env()['LD_LIBRARY_PATH'] == '/usr/local/lib'
    monkeypatch.delenv('LD_LIBRARY_PATH_ORIG')
    assert 'LD_LIBRARY_PATH' not in removal.outside_env()


def test_stopping_one_request_leaves_the_other():
    import threading

    from propainter_addon import engine

    class Model:
        lock = threading.Lock()

        def inpaint(self, pictures, holes, report):
            if self.cancelled():
                raise engine.Interrupted()
            return pictures

    model = Model()
    pictures, holes = [np.zeros((64, 64, 3), np.uint8)], [np.zeros((64, 64), np.uint8)]
    with pytest.raises(engine.Interrupted):
        engine.fill(pictures, holes, model=model, cancelled=lambda: True)
    assert len(engine.fill(pictures, holes, model=model)) == 1
