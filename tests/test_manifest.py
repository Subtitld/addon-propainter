"""manifest.json, pyproject and the code agree with each other.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import filecmp
import json
import re
import tomllib
from pathlib import Path

from propainter_addon import ADDON_ID, __version__
from propainter_addon import __main__ as addon

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO_ROOT / 'manifest.json').read_text(encoding='utf-8'))


def test_versions_agree():
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert MANIFEST['version'] == __version__ == pyproject['project']['version'] == addon.ADDON_VERSION
    assert re.fullmatch(r'\d\d\.\d\d\.\d+', __version__), 'versions are YY.MM.N'
    assert MANIFEST['id'] == ADDON_ID == 'propainter'


def test_manifest_lists_what_the_code_offers():
    assert MANIFEST['tasks'] == ['video.patch']
    assert MANIFEST['effects'] == addon.EFFECTS == addon.hello()['capabilities'][0]['effects']
    effect = MANIFEST['effects'][0]
    # Made frame by frame where the layer's keyed selection (or its mask) is: video.patch's mask_path.
    assert effect['id'] == 'remove' and effect['selection'] is True and effect['needs_region'] is True
    assert MANIFEST['compute'] == 'cpu'
    assert MANIFEST['executable'] == 'bin/propainter-addon'
    assert set(MANIFEST['platforms']) == {'linux', 'macos', 'windows', 'haiku'}
    assert MANIFEST['haiku_packages'] == ['python3.14', 'numpy_python3.14', 'onnxruntime_python3.14']
    assert MANIFEST['license'] == 'GPL-3.0-or-later'
    # Selection effects arrive with 27.01.
    assert MANIFEST['min_subtitld'] == '27.01'


def test_removal_is_the_shared_one():
    """removal.py is the same file in the three removal add-ons; the others are checked out beside this one
    in development (CI has only this one)."""
    mine = REPO_ROOT / 'propainter_addon' / 'removal.py'
    for other in ('addon-lama/lama_addon', 'addon-propainter/propainter_addon',
                  'addon-opencv-inpaint/opencv_inpaint_addon'):
        theirs = REPO_ROOT.parent / other / 'removal.py'
        if theirs.is_file():
            assert filecmp.cmp(mine, theirs, shallow=False), f'{theirs} differs from {mine}'


GRAPHS = [name + ".onnx" for name in ("raft", "fc_encoder", "fc_step_backward", "fc_step_forward", "fc_decoder", "img_step",
                                       "gen_encoder", "gen_step_backward", "gen_step_forward", "gen_transformer")]


def test_the_model_is_pinned():
    import importlib.util
    spec = importlib.util.spec_from_file_location('fetch_models', REPO_ROOT / 'tools' / 'fetch_models.py')
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    assert sorted(name for name, _size, _digest in fetch.FILES) == sorted(GRAPHS)
    assert "'models'" in (REPO_ROOT / 'pyinstaller.spec').read_text(encoding='utf-8')
