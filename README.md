# ProPainter for Subtitld

A [Subtitld](https://subtitld.org) add-on that takes text, a logo, a thing
or a person out of the video, filled in from the frames around it by
ProPainter. **Non-commercial use only**: ProPainter's model is under the
S-Lab License 1.0 (below).

It is one of Subtitld's three removal add-ons:

- [OpenCV inpaint](https://github.com/Subtitld/addon-opencv-inpaint) carries
  the colours at the hole's edge into it, in milliseconds a frame: very good
  for thin things (the letters of a subtitle, a wire, a scratch), a smudge on
  a wide area;
- [LaMa](https://github.com/Subtitld/addon-lama) paints what would be behind
  the hole, one frame at a time: wide areas come back as picture, though the
  fill can shimmer a little from frame to frame on a moving shot;
- [ProPainter](https://github.com/Subtitld/addon-propainter) fills the hole
  from the frames around it, along the optical flow: what the camera shows a
  moment earlier or later comes back as it was, and the fill holds still and
  moves with the picture. The slowest by far.

- Runs on the CPU, slowly: several seconds a frame at the normal detail.
  Keep the selection to what has to go and the layer to the frames it is on.
- Its ten graphs (about 56 MB) come in the archive: nothing is downloaded,
  nothing leaves the computer.
- Linux, macOS, Windows and Haiku. On Haiku it runs on HaikuPorts' Python,
  numpy and ONNX Runtime (`tools/build_haiku.py`).

## How it works

[ProPainter](https://github.com/sczhou/ProPainter) (Zhou and others, S-Lab,
NTU, "ProPainter: Improving Propagation and Transformer for Video
Inpainting", ICCV 2023) works on a run of frames at once. RAFT finds the
optical flow between them; a recurrent network completes the flow inside the
hole; pixels and features are carried along it from the frames where the
hidden picture shows, and a temporal transformer invents what no frame shows.
The add-on runs Moonbox's
[ProPainter-ONNX](https://huggingface.co/moonbox-dev/ProPainter-ONNX) graphs
on ONNX Runtime, with the loops around them in numpy
(`propainter_addon/engine.py`, after Moonbox's pipeline.py and the original
`inference_propainter.py`, with its defaults). It takes up to 60 frames at a
time, the windows overlapping by 8 frames and blended there.

It uses up to eight threads; `PROPAINTER_THREADS` sets another number.

## Using it

Add a video layer over the shot and give it the **Remove, accurate** effect. Put
its selection over what should go: move and size the layer's region on the
preview, and key it (position, size, rotation) where the thing moves, or give
the layer a mask for an outline that is not a rectangle. Subtitld makes the
layer frame by frame where the selection is on that frame and lays the result
where it was made.

The effect's settings:

- **Take out**: all of the selection, or only the *light letters* or *dark
  letters* in it, with their outline: for burned-in subtitles and captions,
  the picture between the letters stays as it is. Only strokes as thin as a
  letter's count, so a light wall or sky behind the text stays too.
- **Grow by**: pixels the hole grows around what is taken out, for a soft
  edge, a shadow or compression around it.
- **Detail**: the size the frames are worked on at, at most (320 × 180,
  640 × 360, 960 × 540 or the full size of the area); the filled hole is laid
  back at the frame's own size, so the picture around it keeps its detail.
  Each step up takes about twice as long.

## Protocol

It serves `video.patch` with one effect, `remove`, declared
`"selection": true`. Subtitld sends:

    {effect, frames_path, mask_path, frames_rect: [x, y, w, h], start_frame,
     end_frame, fps, width, height, region, output_dir, options}

`frames_path` is a lossless FFV1 video of the area `frames_rect` of the
picture; `mask_path` a grey FFV1 video of the same area, white where the
selection is on each frame. (Without `mask_path`, `region` is the selection
on every frame.) The add-on answers with progress, then a result,
`{manifest: output_dir/patches.json}`, which lists one PNG a frame:
`{patches: [{frame, x, y, w, h, file}]}`, the filled picture over the hole
and clear elsewhere, in picture pixels. `removal.py`, which reads the request
and writes the patches, is the same file in the three removal add-ons
([OpenCV inpaint](https://github.com/Subtitld/addon-opencv-inpaint),
[LaMa](https://github.com/Subtitld/addon-lama),
[ProPainter](https://github.com/Subtitld/addon-propainter)).

## Building

    pip install -c constraints.txt -e '.[dev]'
    python tools/fetch_models.py   # the graphs, pinned by revision and sha256
    pytest

The release archives are frozen with PyInstaller:

    tools/build_linux.sh   # Linux, in an AlmaLinux 8 container (glibc 2.28)

macOS and Windows build in `.github/workflows/release.yml`, which also packs
the Haiku archive (`tools/build_haiku.py`).

## Licence

The add-on's code is GPL-3.0-or-later. ProPainter's model, and these graphs
made from it, are under the [S-Lab License 1.0](https://github.com/sczhou/ProPainter/blob/main/LICENSE):
**non-commercial use only** (research and personal use; ask S-Lab for
anything else). Each archive carries `THIRD_PARTY_LICENSES/` with the licence
of everything in it (the model's S-Lab licence, ONNX Runtime MIT, numpy BSD,
CPython PSF). The add-on's complete source is attached to each release.
