"""The add-on through its JSON-line protocol, as Subtitld speaks it.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

Runs `python -m propainter_addon`, or the frozen binary when PROPAINTER_TEST_BINARY names it
(tests/test_installed.py).
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from conftest import BOX, COUNT, RECT, request, truth


def send(process, frame):
    process.stdin.write((json.dumps(frame) + '\n').encode())
    process.stdin.flush()


def read(process, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = process.stdout.readline()
        if not line:
            raise AssertionError('the add-on closed its output: ' + process.stderr.read().decode(errors='replace')[-2000:])
        if line.strip():
            return json.loads(line)
    raise AssertionError('no answer')


def answers(process, req_id):
    out = []
    while True:
        frame = read(process)
        if frame.get('id') != req_id:
            continue
        out.append(frame)
        if frame['type'] in ('result', 'error'):
            return out


def test_hello(addon):
    hello = read(addon)
    assert hello['type'] == 'hello' and hello['protocol'] == 1 and hello['addon'] == 'propainter'
    effect = hello['capabilities'][0]['effects'][0]
    assert hello['capabilities'][0]['task'] == 'video.patch'
    assert effect['id'] == 'remove' and effect['selection'] is True and effect['needs_region'] is True


def test_takes_the_bar_out(addon, clip):
    read(addon)
    send(addon, {'id': 'r1', 'type': 'video.patch', 'params': request(clip)})
    frames = answers(addon, 'r1')
    assert frames[-1]['type'] == 'result', frames[-1]
    assert any(f['type'] == 'progress' for f in frames)
    patches = json.load(open(frames[-1]['data']['manifest']))['patches']
    assert [p['frame'] for p in patches] == list(range(200, 200 + COUNT))
    patch = patches[2]
    picture = read_png(os.path.join(clip['out'], patch['file']))
    x, y, w, h = BOX
    left, top = patch['x'] - RECT[0], patch['y'] - RECT[1]
    inside = picture[y - top + 4:y - top + h - 4, x - left + 4:x - left + w - 4]
    assert (inside[..., 3] == 255).all(), 'the hole is covered'
    white = (inside[..., :3] > 245).all(-1).mean()
    assert white < 0.05, f'{white:.0%} of the bar is still white'
    error = np.abs(inside[..., :3].astype(np.float32) - truth(2)[y + 4:y + h - 4, x + 4:x + w - 4]).mean()
    assert error < MAX_ERROR, error


def read_png(path):
    import struct
    import zlib
    data = open(path, 'rb').read()
    width, height = struct.unpack('>II', data[16:24])
    chunks, at = [], 8
    while at < len(data):
        size = struct.unpack('>I', data[at:at + 4])[0]
        if data[at + 4:at + 8] == b'IDAT':
            chunks.append(data[at + 8:at + 8 + size])
        at += 12 + size
    raw = np.frombuffer(zlib.decompress(b''.join(chunks)), np.uint8).reshape(height, width * 4 + 1)
    return raw[:, 1:].reshape(height, width, 4)


def test_errors(addon, clip):
    read(addon)
    send(addon, {'id': 'e1', 'type': 'video.patch', 'params': request(clip, frames_path='/nowhere')})
    assert answers(addon, 'e1')[-1]['code'] == 'bad_params'
    send(addon, {'id': 'e2', 'type': 'video.patch', 'params': request(clip, effect='other')})
    assert answers(addon, 'e2')[-1]['code'] == 'bad_params'
    send(addon, {'id': 'e3', 'type': 'nonsense'})
    assert answers(addon, 'e3')[-1]['code'] == 'bad_params'


def test_cancel(addon, clip):
    read(addon)
    send(addon, {'id': 'c1', 'type': 'video.patch', 'params': request(clip)})
    send(addon, {'type': 'cancel', 'target': 'c1'})
    last = answers(addon, 'c1')[-1]
    assert last['type'] in ('error', 'result')
    if last['type'] == 'error':
        assert last['code'] == 'cancelled'


def test_shutdown(addon):
    read(addon)
    send(addon, {'type': 'shutdown'})
    assert addon.wait(timeout=10) == 0


MAX_ERROR = 35
