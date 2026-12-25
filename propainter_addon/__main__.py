"""ProPainter add-on for Subtitld: JSON-line protocol entry point.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
details: https://www.gnu.org/licenses/gpl-3.0.html

What this add-on is
-------------------
Serves `video.patch` with one effect, `remove`: text or a thing taken out of the picture where a video
layer's selection is on each frame (it may move with keys, or be the layer's mask), the hole filled in
from the frames around it by ProPainter on ONNX Runtime on the CPU (engine.py), a run of frames at a
time. The request, what is taken out and the answer are in removal.py.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import threading
import time
import traceback

from propainter_addon import ADDON_ID, PROTOCOL_VERSION, __version__

ADDON_VERSION = __version__
TASK = 'video.patch'

SETTINGS = [
    {'key': 'what', 'label': 'Take out', 'type': 'select', 'default': 'all',
     'options': [{'value': 'all', 'label': 'All of the selection'},
                 {'value': 'light', 'label': 'Light letters in it'},
                 {'value': 'dark', 'label': 'Dark letters in it'}],
     'help': 'Light or dark letters: only the text in the selection and its outline, for burned-in '
             'subtitles; the picture between the letters stays.'},
    {'key': 'grow', 'label': 'Grow by', 'type': 'int', 'default': 2, 'min': 0, 'max': 40, 'unit': 'px',
     'help': 'Pixels taken around what is taken out: an outline, a shadow, a soft edge.'},
    {'key': 'detail', 'label': 'Detail', 'type': 'select', 'default': 'normal',
     'options': [{'value': 'fast', 'label': 'Fast (320 × 180)'}, {'value': 'normal', 'label': 'Normal (640 × 360)'},
                 {'value': 'high', 'label': 'High (960 × 540)'}, {'value': 'full', 'label': 'Full size'}],
     'help': 'The size the selected area is worked on at, at most; the picture around the hole keeps its own '
             'detail. Each step up takes about twice as long.'},
]
WINDOW = 60          # frames ProPainter sees at once
WINDOW_OVERLAP = 8   # frames two windows share, blended
EFFECTS = [{'id': 'remove', 'name': 'Remove, accurate', 'needs_region': True, 'selection': True,
            'settings': SETTINGS}]

ERR_BAD_PARAMS = 'bad_params'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_OOM = 'out_of_memory'

log = logging.getLogger('propainter_addon')

_PROTO_IN = None
_PROTO_OUT = None
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol the real stdin/stdout alone, at the fd level, so a
    stray print cannot land in it."""
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd, out_fd = os.dup(0), os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN, _PROTO_OUT = sys.stdin.buffer, sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')
    sys.stdout = sys.stderr


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code, 'message': message, 'retryable': retryable})


class _Request:
    def __init__(self, req_id: str):
        self.id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()


def _handle(state: _Request, params: dict) -> None:
    from propainter_addon import engine, removal

    if (params.get('effect') or 'remove') != 'remove':
        raise removal.BadRequest(f'unknown effect {params.get("effect")!r}')
    request = removal.parse(params, SETTINGS)
    options = request['options']
    model = engine.engine()
    started = time.monotonic()
    last = [0.0]
    total = request['end'] - request['first']
    done_frames = [0]

    def send(value):
        now = time.monotonic()
        if value >= 1 or now - last[0] > 0.5:
            last[0] = now
            _emit({'id': state.id, 'type': 'progress', 'value': round(min(1.0, value), 4),
                   'message': f'{done_frames[0]} of {total} frames'})

    def part(patches, through):
        _emit({'id': state.id, 'type': 'partial', 'data': {'patches': patches, 'through': through}})

    def report(done, count):
        done_frames[0] = done
        send(done / max(1, count))

    def fill(pictures, holes):
        # Within a window, the generator's steps move the bar between the frames already written.
        base = done_frames[0]
        share = len(pictures) - (WINDOW_OVERLAP if base + len(pictures) < total else 0)
        return engine.fill(pictures, holes, options['detail'], model, cancelled=state.cancel.is_set,
                           report=lambda n, m: send((base + share * n / max(1, m)) / max(1, total)))

    try:
        manifest = removal.run(request, fill, report=report, cancelled=state.cancel.is_set, window=WINDOW,
                               overlap=WINDOW_OVERLAP, part=part)
    except engine.Interrupted:
        raise removal.Cancelled() from None
    elapsed = time.monotonic() - started
    count = request['end'] - request['first']
    log.info('filled %d frames in %.1f s (%.0f ms a frame)', count, elapsed, 1000 * elapsed / max(1, count))
    _emit({'id': state.id, 'type': 'result', 'data': {'manifest': manifest}})


def _spawn(req_id: str, params: dict) -> None:
    from propainter_addon import removal

    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def run():
        try:
            _handle(state, params)
        except removal.BadRequest as error:
            _emit_error(req_id, ERR_BAD_PARAMS, str(error))
        except removal.Cancelled:
            _emit_error(req_id, ERR_CANCELLED, 'cancelled')
        except removal.ReadFailed as error:
            _emit_error(req_id, ERR_INTERNAL, str(error))
        except FileNotFoundError as error:
            _emit_error(req_id, ERR_INTERNAL, f'{error}: the add-on is incomplete, reinstall it.')
        except MemoryError:
            _emit_error(req_id, ERR_OOM, 'out of memory')
        except Exception as error:  # noqa: BLE001
            log.error('remove failed: %s\n%s', error, traceback.format_exc())
            _emit_error(req_id, ERR_INTERNAL, f'{type(error).__name__}: {error}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    state.thread = threading.Thread(target=run, name=f'remove-{req_id}', daemon=True)
    state.thread.start()


# ---------------------------------------------------------------------------
# Handshake and frame loop
# ---------------------------------------------------------------------------
def hello() -> dict:
    return {'type': 'hello', 'protocol': PROTOCOL_VERSION, 'addon': ADDON_ID, 'version': ADDON_VERSION,
            'capabilities': [{'task': TASK, 'effects': EFFECTS}]}


def _read_frame():
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None
    text = line.decode('utf-8', errors='replace').strip().lstrip('\ufeff')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as error:
        log.warning('malformed frame %r: %s', line[:200], error)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        kind = frame.get('type')
        if kind == 'shutdown':
            return 0
        if kind == 'ready':
            log.info('handshake complete; host=%s %s', frame.get('host'), frame.get('host_version'))
            continue
        if kind == 'cancel':
            with _active_lock:
                state = _active.get(frame.get('target')) if isinstance(frame.get('target'), str) else None
            if state is not None:
                state.cancel.set()
            continue
        req_id = frame.get('id')
        if kind == TASK:
            if not isinstance(req_id, str) or not req_id:
                continue
            params = frame.get('params') or {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, params)
            continue
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {kind!r}')


def _stop_workers(budget: float = 3.5) -> None:
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))


def _self_test() -> int:
    """Take a white bar off a striped picture that slides along, with nothing but the bundle: the stripes the
    bar hides on one frame show on the others."""
    import numpy as np
    import onnxruntime

    from propainter_addon import engine

    pictures, holes, truth = [], [], []
    for n in range(6):
        columns = (np.arange(160) + 6 * n)[None, :, None]
        picture = np.broadcast_to(np.where((columns // 10) % 2 == 0, 50, 190), (96, 160, 3)).astype(np.uint8).copy()
        picture[:, :, 1] = 100
        hole = np.zeros((96, 160), np.uint8)
        hole[36:60, 30:130] = 255
        truth.append(picture.copy())
        picture[hole > 0] = 255
        pictures.append(picture)
        holes.append(hole)
    filled = engine.fill(pictures, holes, 'full')
    error = float(np.mean([np.abs(f[h > 0].astype(np.float32) - t[h > 0]).mean()
                           for f, h, t in zip(filled, holes, truth)]))
    ok = error < 40
    report = {'ok': bool(ok), 'version': ADDON_VERSION, 'onnxruntime': onnxruntime.__version__,
              'numpy': np.__version__, 'threads': engine.threads(), 'error': round(error, 2)}
    sys.__stdout__.write(json.dumps(report) + '\n')
    sys.__stdout__.flush()
    return 0 if ok else 1


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'propainter-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(level=(os.environ.get('PROPAINTER_LOG_LEVEL') or 'INFO').upper(),
                        format='%(asctime)s %(levelname)s %(name)s: %(message)s', stream=sys.stderr)
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('propainter-addon %s on %s %s, python %s', ADDON_VERSION, platform.system(),
             platform.machine(), platform.python_version())
    _emit(hello())
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
    finally:
        _stop_workers()
    return rc


if __name__ == '__main__':
    sys.exit(main())
