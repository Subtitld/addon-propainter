"""ProPainter, filling a hole through a run of frames from the frames around it, on ONNX Runtime.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

ProPainter (Zhou et al., "ProPainter: Improving Propagation and Transformer for Video Inpainting",
ICCV 2023; S-Lab License 1.0, non-commercial use only) as Moonbox's ten ONNX graphs
(moonbox-dev/ProPainter-ONNX): RAFT optical flow between frames, the recurrent network that completes the
flow inside the hole, and the generator that carries pixels and features along it from the frames where the
hole's picture shows and invents the rest with a temporal transformer. What is behind a thing that moves, or
what a moving camera shows a moment later, comes back as it was.

The loops around the graphs follow Moonbox's pipeline.py, itself the repository's inference_propainter.py
(video inpainting mode and its defaults: neighbour length 10, reference stride 10, sub-videos of 80, 20 RAFT
iterations), in numpy alone: no scipy, no Pillow, so the Haiku build runs on HaikuPorts' numpy and ONNX
Runtime. Subtitld's selection is already grown as the user asked (removal.py); the flow masks are grown by 4
pixels more, as the original grows them.

The frames are worked on at most WORK_PIXELS large (the `detail` option), as small as a multiple of 8 needs;
the filled picture is laid back at the frames' own size inside the hole only, so the picture around it keeps
all of its own detail.
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np

GRAPHS = ('raft', 'fc_encoder', 'fc_step_backward', 'fc_step_forward', 'fc_decoder', 'img_step', 'gen_encoder',
          'gen_step_backward', 'gen_step_forward', 'gen_transformer')
FLOW_GROW = 4
NEIGHBOURS = 10
REF_STRIDE = 10
SUB_VIDEO = 80
# The most pixels a frame is worked on at, by the `detail` option.
# RAFT is run at this share of the working size, above FLOW_SCALE_FROM pixels on the short side.
FLOW_SCALE = 0.5
FLOW_SCALE_FROM = 96
WORK_PIXELS = {'fast': 320 * 180, 'normal': 640 * 360, 'high': 960 * 540}


def models_folder() -> str:
    """The graphs' folder: in the frozen bundle, or the repository's models/; PROPAINTER_MODELS overrides both."""
    override = os.environ.get('PROPAINTER_MODELS')
    if override:
        return override
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (getattr(sys, '_MEIPASS', ''), os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
        if folder and os.path.isfile(os.path.join(folder, 'models', 'gen_transformer.onnx')):
            return os.path.join(folder, 'models')
    raise FileNotFoundError('the ProPainter models are missing from the add-on')


def threads() -> int:
    """Threads for each graph: PROPAINTER_THREADS, or up to 8."""
    try:
        wanted = int(os.environ.get('PROPAINTER_THREADS') or 0)
    except ValueError:
        wanted = 0
    return wanted if wanted > 0 else max(1, min(8, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# numpy in place of scipy and Pillow
# ---------------------------------------------------------------------------
def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize (pixel centres aligned) of an h x w (x c) uint8 or float array; area-averaged first
    where it shrinks by more than half."""
    h, w = image.shape[:2]
    if (w, h) == (width, height):
        return image
    kind = image.dtype
    values = image.astype(np.float32)
    flat = values.ndim == 2
    if flat:
        values = values[..., None]
    while values.shape[1] >= 2 * width and values.shape[0] >= 2 * height:
        hh, ww = values.shape[0] // 2 * 2, values.shape[1] // 2 * 2
        values = values[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2, -1).mean(axis=(1, 3))
    h, w = values.shape[:2]

    def axis(size, new):
        at = np.clip((np.arange(new, dtype=np.float32) + 0.5) * (size / new) - 0.5, 0, size - 1)
        low = np.floor(at).astype(np.intp)
        return low, np.minimum(low + 1, size - 1), (at - low).astype(np.float32)

    y0, y1, wy = axis(h, height)
    x0, x1, wx = axis(w, width)
    top, bottom = values[y0], values[y1]
    rows = top + (bottom - top) * wy[:, None, None]
    left, right = rows[:, x0], rows[:, x1]
    out = left + (right - left) * wx[None, :, None]
    if flat:
        out = out[..., 0]
    if kind == np.uint8:
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return out.astype(kind)


def dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    """scipy.ndimage.binary_dilation(mask, iterations=n) with its default cross: a diamond n pixels out."""
    out = mask.astype(bool)
    for _ in range(int(iterations)):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def down4(x, mode):
    """F.interpolate(scale_factor=1/4): bilinear (align_corners=False: the mean of rows / columns 4i+1, 4i+2) or
    nearest (row / column 4i)."""
    if mode == 'nearest':
        return x[..., ::4, ::4]
    x = 0.5 * (x[..., 1::4, :] + x[..., 2::4, :])
    return 0.5 * (x[..., 1::4] + x[..., 2::4])


def ref_index(mid, neighbours, length, stride=REF_STRIDE, num=-1):
    out = []
    if num == -1:
        return [i for i in range(0, length, stride) if i not in neighbours]
    s, e = max(0, mid - stride * (num // 2)), min(length, mid + stride * (num // 2))
    for i in range(s, e, stride):
        if i not in neighbours:
            if len(out) > num:
                break
            out.append(i)
    return out


def work_size(width, height, detail='normal'):
    """The size frames of `width` x `height` are worked on at: no more than the detail's pixels, multiples of 8."""
    limit = WORK_PIXELS.get(detail)
    scale = 1.0 if limit is None else min(1.0, (limit / float(width * height)) ** 0.5)
    w = max(8, int(width * scale) // 8 * 8)
    h = max(8, int(height * scale) // 8 * 8)
    return w, h


class Engine:
    """The ten graphs, loaded once."""

    def __init__(self, folder: str | None = None):
        import onnxruntime as ort
        folder = folder or models_folder()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = threads()
        options.inter_op_num_threads = 1
        # Ten graphs run one after another, many times a frame: threads left spinning after one would only
        # take the processor the next one needs (and ten pools of them bring a computer to a crawl).
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sessions = {name: ort.InferenceSession(os.path.join(folder, name + '.onnx'), options,
                                                    providers=['CPUExecutionProvider']) for name in GRAPHS}
        self.types = {name: {i.name: (np.float16 if i.type == 'tensor(float16)' else np.float32)
                             for i in session.get_inputs()} for name, session in self.sessions.items()}
        self.lock = threading.Lock()
        self.cancelled = lambda: False

    def run(self, name, **feeds):
        if self.cancelled():
            raise Interrupted()
        feeds = {k: np.ascontiguousarray(v, self.types[name][k]) for k, v in feeds.items()}
        out = [o.astype(np.float32) for o in self.sessions[name].run(None, feeds)]
        return out[0] if len(out) == 1 else out

    # -- flow ------------------------------------------------------------------------------------------------
    def raft(self, frames):
        """Forward and backward flows between consecutive frames, in clips as the original does; at half the
        working size (FLOW_SCALE) and scaled back up, as RAFT is half of ProPainter's time and the flow is
        smooth."""
        count, _, height, width = frames.shape
        small_w, small_h = max(8, int(width * FLOW_SCALE) // 8 * 8), max(8, int(height * FLOW_SCALE) // 8 * 8)
        if (small_w, small_h) != (width, height) and min(width, height) >= FLOW_SCALE_FROM:
            small = np.stack([resize(f.transpose(1, 2, 0), small_w, small_h).transpose(2, 0, 1) for f in frames])
            forward, backward = self._raft(small)
            return self._flow_up(forward, width, height), self._flow_up(backward, width, height)
        return self._raft(frames)

    @staticmethod
    def _flow_up(flows, width, height):
        _, _, h, w = flows.shape
        out = np.stack([resize(f.transpose(1, 2, 0), width, height).transpose(2, 0, 1) for f in flows])
        out[:, 0] *= width / w
        out[:, 1] *= height / h
        return out

    def _raft(self, frames):
        count, _, _, width = frames.shape
        clip = 12 if width <= 640 else 8 if width <= 720 else 4 if width <= 1280 else 2
        forward, backward = [], []
        for f in range(0, count, clip):
            seg = frames[f:min(count, f + clip)] if f == 0 else frames[f - 1:min(count, f + clip)]
            a, b = seg[:-1], seg[1:]
            if len(a):
                forward.append(self.run('raft', image1=a, image2=b))
                backward.append(self.run('raft', image1=b, image2=a))
        return np.concatenate(forward), np.concatenate(backward)

    def _fc_direction(self, flows, masks):
        """RecurrentFlowCompleteNet.forward on one direction: flows [T, 2, H, W] (masked), masks [T, 1, H, W]."""
        feat_mid, feat_e1 = self.run('fc_encoder', flows=flows[None], masks=masks[None])
        x = feat_mid[0]
        count = len(x)
        zero = np.zeros_like(x[0:1])
        feats = {}
        for name in ('backward', 'forward'):
            order = range(count - 1, -1, -1) if name == 'backward' else range(count)
            out, prop = [], zero
            for i, idx in enumerate(order):
                n2 = out[-2] if i > 1 else zero
                kw = {'feat_prop': prop, 'feat_n2': n2, 'feat_current': x[idx:idx + 1],
                      'first': np.array([1.0 if i == 0 else 0.0], np.float32)}
                if name == 'forward':
                    kw['feat_backward'] = feats['backward'][idx]
                prop = self.run(f'fc_step_{name}', **kw)
                out.append(prop)
            feats[name] = out[::-1] if name == 'backward' else out
        return self.run('fc_decoder', feat_mid=x, feat_b=np.concatenate(feats['backward']),
                        feat_f=np.concatenate(feats['forward']), feat_e1=feat_e1)

    def complete_flows(self, forward, backward, masks, sub=SUB_VIDEO):
        """forward_bidirect_flow + combine_flow, in sub-videos of `sub` flows padded by 5."""
        length = len(forward)

        def one(f, b, m):
            mf, mb = m[:-1], m[1:]
            pf = self._fc_direction(f * (1 - mf), mf)
            pb = self._fc_direction((b * (1 - mb))[::-1], mb[::-1])[::-1]
            return pf * mf + f * (1 - mf), pb * mb + b * (1 - mb)
        if length <= sub:
            return one(forward, backward, masks)
        pfs, pbs, pad = [], [], 5
        for f in range(0, length, sub):
            s, e = max(0, f - pad), min(length, f + sub + pad)
            ps, pe = f - s, e - min(length, f + sub)
            a, b = one(forward[s:e], backward[s:e], masks[s:e + 1])
            pfs.append(a[ps:e - s - pe])
            pbs.append(b[ps:e - s - pe])
        return np.concatenate(pfs), np.concatenate(pbs)

    # -- image propagation (no learned weights) ----------------------------------------------------------------
    def _img_prop(self, x, ff, fb, m):
        count = len(x)
        cur_f, cur_m = list(x), list(m)
        for name in ('backward', 'forward'):
            order = list(range(count - 1, -1, -1)) if name == 'backward' else list(range(count))
            flow_idx = order if name == 'backward' else list(range(-1, count - 1))
            prop_flows, check_flows = (ff, fb) if name == 'backward' else (fb, ff)
            nf, nm = [], []
            for i, idx in enumerate(order):
                if i == 0:
                    fp, mp = cur_f[idx], cur_m[idx]
                else:
                    j = flow_idx[i]
                    fp, mp = self.run('img_step', feat_prop=fp[None], mask_prop=mp[None],
                                      feat_current=cur_f[idx][None], mask_current=cur_m[idx][None],
                                      flow_prop=prop_flows[j:j + 1], flow_check=check_flows[j:j + 1])
                    fp, mp = fp[0], mp[0]
                nf.append(fp)
                nm.append(mp)
            if name == 'backward':
                nf, nm = nf[::-1], nm[::-1]
            cur_f, cur_m = nf, nm
        return np.stack(cur_f), np.stack(cur_m)

    def propagate_images(self, frames, masks, pf, pb, sub=SUB_VIDEO):
        masked = frames * (1 - masks)
        count, sub = len(frames), min(100, sub)
        if count <= sub:
            p, um = self._img_prop(masked, pf, pb, masks)
            return frames * (1 - masks) + p * masks, um
        fr, ms, pad = [], [], 10
        for f in range(0, count, sub):
            s, e = max(0, f - pad), min(count, f + sub + pad)
            ps, pe = f - s, e - min(count, f + sub)
            p, um = self._img_prop(masked[s:e], pf[s:e - 1], pb[s:e - 1], masks[s:e])
            fr.append((frames[s:e] * (1 - masks[s:e]) + p * masks[s:e])[ps:e - s - pe])
            ms.append(um[ps:e - s - pe])
        return np.concatenate(fr), np.concatenate(ms)

    # -- the generator -----------------------------------------------------------------------------------------
    def generate(self, imgs, masks, upd, ff, fb, l_t):
        enc = self.run('gen_encoder', frames=imgs, masks_in=masks, masks_updated=upd)
        local, ref = enc[:l_t], enc[l_t:]
        dff, dfb = down4(ff, 'bilinear') / 4.0, down4(fb, 'bilinear') / 4.0
        dm_in = down4(masks, 'nearest')[:l_t]
        dm_up = down4(upd[:l_t], 'nearest')
        pm = np.concatenate([dm_in, dm_up], 1)
        outs = {}
        cur = list(local)
        for name in ('backward', 'forward'):
            order = list(range(l_t - 1, -1, -1)) if name == 'backward' else list(range(l_t))
            flow_idx = order if name == 'backward' else list(range(-1, l_t - 1))
            pflows, cflows = (dff, dfb) if name == 'backward' else (dfb, dff)
            res, fp = [], None
            zf = np.zeros_like(pflows[0:1]) if len(pflows) else np.zeros((1, 2) + local.shape[-2:], np.float32)
            for i, idx in enumerate(order):
                first = i == 0
                j = flow_idx[i]
                fp = self.run(f'gen_step_{name}', feat_prop=cur[idx][None] if first else fp,
                              feat_current=cur[idx][None], flow_prop=zf if first else pflows[j:j + 1],
                              flow_check=zf if first else cflows[j:j + 1], mask_current=pm[idx:idx + 1],
                              first=np.array([1.0 if first else 0.0], np.float32))
                res.append(fp)
            if name == 'backward':
                res = res[::-1]
            outs[name] = np.concatenate(res)
            cur = list(outs[name])
        return self.run('gen_transformer', local_feat=local, feat_b=outs['backward'], feat_f=outs['forward'],
                        prop_mask=pm, ref_feat=ref, mask_local=dm_in)

    def inpaint(self, frames, holes, report=lambda done, total: None):
        """frames: [T, H, W, 3] uint8 (H, W multiples of 8); holes: [T, H, W] bool. The filled frames, uint8.
        `report(done, total)` as the generator's windows are done."""
        count = len(frames)
        if count == 1:
            # One frame has no other frames to take from: the generator alone fills it.
            frames = np.concatenate([frames, frames])
            holes = np.concatenate([holes, holes])
            return self.inpaint(frames, holes, report)[:1]
        fmask = np.stack([dilate(h, FLOW_GROW) for h in holes]).astype(np.float32)[:, None]
        mdil = holes.astype(np.float32)[:, None]
        x = frames.transpose(0, 3, 1, 2).astype(np.float32) / 255.0 * 2 - 1
        fw, bw = self.raft(x)
        pf, pb = self.complete_flows(fw, bw, fmask)
        upd, umask = self.propagate_images(x, mdil, pf, pb)
        stride = NEIGHBOURS // 2
        num = SUB_VIDEO // REF_STRIDE if count > SUB_VIDEO else -1
        comp = [None] * count
        keep = mdil[:, 0, :, :, None]
        windows = list(range(0, count, stride))
        for n, f in enumerate(windows):
            nb = list(range(max(0, f - stride), min(count, f + stride + 1)))
            ids = nb + ref_index(f, nb, count, REF_STRIDE, num)
            out = self.generate(upd[ids], mdil[ids], umask[ids], pf[nb[:-1]], pb[nb[:-1]], len(nb))
            out = (out + 1) / 2 * 255
            for i, idx in enumerate(nb):
                img = out[i].transpose(1, 2, 0) * keep[idx] + frames[idx] * (1 - keep[idx])
                comp[idx] = img if comp[idx] is None else comp[idx] * 0.5 + img * 0.5
            report(n + 1, len(windows))
        return np.stack([np.clip(c + 0.5, 0, 255).astype(np.uint8) for c in comp])


class Interrupted(Exception):
    pass


_engine = None
_engine_lock = threading.Lock()


def engine() -> Engine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine()
        return _engine


def fill(pictures, holes, detail='normal', model: Engine | None = None, report=lambda done, total: None,
         cancelled=lambda: False):
    """`pictures` (H, W, 3 uint8, one a frame) with their `holes` (H, W uint8, 255 where to fill) filled in by
    ProPainter from one another; worked on at the detail's size and laid back inside the holes only.
    Requests take turns; `cancelled` stops this one alone."""
    model = model or engine()
    height, width = pictures[0].shape[:2]
    w, h = work_size(width, height, detail)
    small = np.stack([resize(p, w, h) for p in pictures])
    small_holes = np.stack([resize(hole, w, h) >= 64 for hole in holes])
    with model.lock:
        model.cancelled = cancelled
        filled = model.inpaint(small, small_holes, report)
    out = []
    for picture, hole, done in zip(pictures, holes, filled):
        big = resize(done, width, height) if (w, h) != (width, height) else done
        result = picture.copy()
        inside = hole >= 128
        result[inside] = big[inside]
        out.append(result)
    return out
