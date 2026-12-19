#!/usr/bin/env python3
"""Download the model files into models/, pinned by revision and sha256.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

    python tools/fetch_models.py           # what is missing or wrong
    python tools/fetch_models.py --check   # fails unless every file is there and right

The models are too large for git; every build (tools/build_linux.sh, the release workflow,
tools/build_haiku.py) fetches them first. A file already there with the right sha256 is kept.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
REPOSITORY = 'moonbox-dev/ProPainter-ONNX'
REVISION = '00992f5fe12c03066150f244f86dfaf33ceb45b7'
FOLDER = 'int8/'
# (file, bytes, sha256)
FILES = [
    ('fc_decoder.onnx', 331018, 'd1053b01b4428c0cae56ef1c96ace161f0b4e73fe2cf5d39fc9dddea3c01d951'),
    ('fc_encoder.onnx', 683639, '949766e8c13568b5bdb456d8b0eeb0586d2e80f014af434c24e6b27d0cb2af2f'),
    ('fc_step_backward.onnx', 2899908, 'c8f887385659e612812792b49160131364e734320b1144ad37ee761a20e35d94'),
    ('fc_step_forward.onnx', 3046659, '73071dbb750b8f3482c597f67a4a369fed1429c7a8545aacda3d0b869d417e4d'),
    ('gen_encoder.onnx', 4243375, 'e69ecdc695b210a9f53935fc222bc9f590a42b533ffd88b0f13ab370e6652b0c'),
    ('gen_step_backward.onnx', 2182759, 'dc50acb1ea891b9c382669f711718f7cc269d7fa3673aa5c0102ba3f6f0097cd'),
    ('gen_step_forward.onnx', 2181996, 'd17994ba880e4e79a35b44b31b1579c7677a26d12fdceb028c76a3ff72052083'),
    ('gen_transformer.onnx', 34796559, '551d2cedd7d8407f223962d9d6a02da936c25174be0201bed6715e53ac9f755d'),
    ('img_step.onnx', 17812, '49973fad918fdb012e1f84603351e504ec125ee5454ddd515f9ef05e35c7d9c0'),
    ('raft.onnx', 5857038, '1ab239cd357dd2165824305073ff8aa878fe412e39e3413fbfbf563099d296af'),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def good(path: Path, size: int, expected: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == expected


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--check', action='store_true', help='only check, download nothing')
    args = parser.parse_args(argv)
    MODELS.mkdir(exist_ok=True)
    bad = []
    for name, size, expected in FILES:
        path = MODELS / name
        if good(path, size, expected):
            continue
        if args.check:
            bad.append(name)
            continue
        url = f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{FOLDER}{name}'
        print(f'fetching {url}', file=sys.stderr)
        part = path.with_suffix(path.suffix + '.part')
        with urllib.request.urlopen(url, timeout=120) as response, open(part, 'wb') as handle:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                handle.write(block)
        if not good(part, size, expected):
            part.unlink(missing_ok=True)
            raise SystemExit(f'FATAL: {name} from {url} is not the file this release pins')
        part.replace(path)
    if bad:
        raise SystemExit('FATAL: missing or wrong in models/: ' + ', '.join(bad))
    print(f'models/: {len(FILES)} files, all as pinned', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
