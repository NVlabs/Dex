# Video encoding

Evaluation videos use `imageio-ffmpeg==0.8.2` to locate FFmpeg. The recorder starts
FFmpeg as a subprocess and writes raw RGB24 frames to its standard input. It does
not load FFmpeg libraries in Python. The recording path does not use OpenCV.

The selected Linux builds are the PyPI `imageio-ffmpeg` 0.8.2 wheels for
`manylinux_2_28_x86_64` and `manylinux_2_28_aarch64` (glibc 2.28 or newer).
The wrapper is BSD-2-Clause; the bundled FFmpeg executable reports GPL-3.0-or-later.
Its terms are distinct from the NVIDIA source-code license. Users obtain the wheel
from PyPI during installation; the Dex source distribution contains neither the
wheel nor an FFmpeg executable. Redistribution in a separately built container or
binary distribution needs its own component inventory and applicable notices.

## Recording configuration

`src/dextrah/training/video/recorder.py` selects H.264 via `libx264`, preset `fast`,
CRF 23, YUV420p, MP4 with `+faststart`, and no audio (`-an`). Frame dimensions must
be positive and even. Frame rate comes from the environment's control time step.
The selected Linux executables report FFmpeg
`n9.0.2-17-g2a571b6068-20260930` and x264 core 165.

The executable enables more codecs than the recorder selects, including H.265,
AV1, VP8/VP9 and audio codecs. The complete enabled codec, encoder, decoder and
format lists, build flags, library versions, license output, download URLs and
SHA-256 identities are in [video_encoding/](video_encoding/). In particular,
`--enable-gpl`, `--enable-version3`, `--enable-libx264` and `--enable-libx265` are
enabled; `libfdk-aac` is disabled. Codec availability is a build property; `-an`
only disables audio for the selected recording command.

## Reproducing the selected build

Install the pinned wheel for the target architecture. Leave
`IMAGEIO_FFMPEG_EXE` unset so `imageio_ffmpeg.get_ffmpeg_exe()` resolves the wheel's
bundled executable. Check its SHA-256 against the architecture's `artifact.json`.
The wrapper also supports executable overrides; a system, conda or overridden
FFmpeg is a different build and is not described by these manifests. Other
platforms need their own executable identity and capability record.

The x86_64 encoder is exercised by `tests/test_video_encoder.py`, including
decoded H.264 format, RGB ordering, frame count and error cleanup. No simulator
is needed for these encoder tests. The aarch64 build also encoded and decoded five
frames with the same recording command under QEMU; this is not a native aarch64
or GPU validation.

## Upstream records

- [Pinned PyPI release](https://pypi.org/project/imageio-ffmpeg/0.8.2/)
- [PyPI artifact metadata](https://pypi.org/pypi/imageio-ffmpeg/0.8.2/json)
- [imageio-ffmpeg binary selection](https://github.com/imageio/imageio-ffmpeg#binaries)
- [FFmpeg licensing and build configuration](https://ffmpeg.org/legal.html)
