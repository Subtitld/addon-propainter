"""Shared fixtures: clips and selections written as Subtitld writes them (FFV1), whose answer is known.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 192, 96
COUNT = 6
# Where the clip sits in the picture Subtitld would have sent it from.
RECT = [400, 300, WIDTH, HEIGHT]
BOX = (40, 36, 112, 24)        # the white bar (x, y, w, h) in the clip, and the selection over it


def ffmpeg():
    return os.environ.get('SUBTITLD_FFMPEG_EXECUTABLE') or 'ffmpeg'


def truth(n):
    """Frame n of a soft pattern sliding right, 4 pixels a frame: what is behind the bar shows on the others."""
    xx, yy = np.meshgrid(np.arange(WIDTH) + 4 * n, np.arange(HEIGHT))
    return np.stack([128 + 90 * np.sin(xx / 9.0), 128 + 60 * np.cos(yy / 7.0), 110 + 0 * xx], -1).astype(np.uint8)


def damaged(n, colour=(255, 255, 255)):
    frame = truth(n)
    x, y, w, h = BOX
    frame[y:y + h, x:x + w] = colour
    return frame


def write(path, frames, grey=False):
    """`frames` (numpy arrays) as an FFV1 video, as Subtitld writes frames_path (bgr0) and mask_path (gray)."""
    height, width = frames[0].shape[:2]
    process = subprocess.Popen([ffmpeg(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray' if grey else 'rgb24',
                                '-s', f'{width}x{height}', '-r', '25', '-i', '-', '-c:v', 'ffv1', '-pix_fmt',
                                'gray' if grey else 'bgr0', str(path)], stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    assert process.wait(60) == 0
    return str(path)


def selection(moving=False):
    """The selection on each frame: the bar's box, or (moving) a box sliding 6 pixels right a frame."""
    out = []
    for n in range(COUNT):
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        x, y, w, h = BOX
        shift = 6 * n if moving else 0
        mask[y:y + h, x + shift:x + w + shift] = 255
        out.append(mask)
    return out


@pytest.fixture
def clip(tmp_path):
    """frames_path and mask_path of a clip with a white bar over it on every frame."""
    frames = write(tmp_path / 'frames.mkv', [damaged(n) for n in range(COUNT)])
    masks = write(tmp_path / 'mask.mkv', selection(), grey=True)
    out = tmp_path / 'out'
    out.mkdir()
    return {'frames': frames, 'mask': masks, 'out': str(out), 'tmp': tmp_path}


def request(clip, **extra):
    params = {'effect': 'remove', 'frames_path': clip['frames'], 'mask_path': clip['mask'], 'frames_rect': list(RECT),
              'start_frame': 200, 'end_frame': 200 + COUNT, 'fps': 25.0, 'width': 1280, 'height': 720,
              'colors': {}, 'region': [RECT[0] + BOX[0], RECT[1] + BOX[1], BOX[2], BOX[3]], 'audio_path': None,
              'video_path': '/nowhere.mp4', 'output_dir': clip['out'], 'options': dict(TEST_OPTIONS)}
    params.update(extra)
    return params


def addon_command():
    binary = os.environ.get('PROPAINTER_TEST_BINARY')
    return [binary] if binary else [sys.executable, '-m', 'propainter_addon']


@pytest.fixture
def addon():
    process = subprocess.Popen(addon_command(), cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    yield process
    try:
        process.stdin.close()
    except OSError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


TEST_OPTIONS = {'what': 'all', 'grow': 2, 'detail': 'full'}
