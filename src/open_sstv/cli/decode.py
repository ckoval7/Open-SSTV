# SPDX-License-Identifier: GPL-3.0-or-later
"""Decode SSTV images from a WAV or FLAC recording.

Usage::

    open-sstv-decode in.wav -o out.png
    open-sstv-decode in.wav -o out.png --deep

The default search returns one complete image. Use ``--deep`` to
include partial images and search the entire file for VIS headers
and line sync, with noise reduction (``--no-denoise`` turns it off).
Multiple images get numbered filenames (``out_1.png``, ``out_2.png``, ...).
Use ``--quiet`` to suppress success messages.

Exit codes:
    0  All decoded images were saved.
    1  No image decoded, or a file operation failed.
    2  Invalid arguments.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import sys
import wave
from pathlib import Path

import numpy as np
import platformdirs

from open_sstv.core.decoder import decode_wav


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sstv-app-decode",
        description=(
            "Decode an SSTV WAV file into an image. The mode is detected "
            "automatically from the VIS header. Returns a non-zero exit "
            "code if no SSTV header is found in the audio."
        ),
    )
    parser.add_argument(
        "wav",
        type=Path,
        help="Input WAV (or FLAC) file. 16-bit mono PCM is the canonical "
             "format; 8/24/32-bit PCM, float WAVs and stereo are accepted "
             "and mixed down.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output image file path. Format is inferred from the extension. "
            "If omitted, writes to "
            "<platform pictures dir>/Open-SSTV/sstv_<mode>_<UTC timestamp>.png "
            "(mirrors the GUI auto-save behaviour and the .gitignore "
            "convention for the project's own sstv_*.png pattern; "
            "M-9 audit follow-up)."
        ),
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help=(
            "Decode all images in the recording, including partial images "
            "and those without a VIS header. Number the output files if "
            "more than one image is found."
        ),
    )
    parser.add_argument(
        "--no-denoise",
        action="store_true",
        help=(
            "With --deep, skip noise reduction and decode pixels as the "
            "live decoder does."
        ),
    )
    parser.add_argument(
        "--steer",
        action="store_true",
        help=(
            "With --deep, let the LineNet model adjust each line's start "
            "time. Helps most on multipath."
        ),
    )
    parser.add_argument(
        "--read-text",
        action="store_true",
        help=(
            "Read the text on each decoded image and print the lines read "
            "with confidence (with --deep, the station ID helps)."
        ),
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress the success message on stdout.",
    )
    return parser


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a WAV file as a mono float64 buffer plus its sample rate.

    Thin wrapper around ``open_sstv.audio.file_io.load_audio_file`` kept
    for backwards compatibility with any external callers that imported
    this private helper.  New code should use ``load_audio_file``
    directly — it also handles FLAC.
    """
    from open_sstv.audio.file_io import load_audio_file  # noqa: PLC0415
    return load_audio_file(path)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.wav.exists():
        print(f"sstv-app-decode: input not found: {args.wav}", file=sys.stderr)
        return 1

    try:
        samples, fs = _read_wav(args.wav)
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        # v0.6.14 audit (CLI low): EOFError (empty .wav from stdlib wave)
        # used to escape as a traceback.
        print(f"sstv-app-decode: failed to read WAV: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        # FLAC input without the optional ``soundfile`` package.
        print(f"sstv-app-decode: {exc}", file=sys.stderr)
        return 1

    if args.deep:
        return _main_deep(args, samples, fs)

    result = decode_wav(samples, fs)
    if result is None:
        print(
            "sstv-app-decode: no SSTV header found, or unsupported mode",
            file=sys.stderr,
        )
        _print_fsk_scan(samples, fs, args.quiet)
        return 1

    # M-9 (audit 4.7/v0.2.9): if the user didn't pass ``-o``, build a
    # platform-appropriate default path now that we know the mode.  This
    # mirrors the GUI auto-save behaviour and stops the CLI's old
    # required-``-o`` requirement from being a footgun on the obvious
    # "open-sstv-decode foo.wav" invocation.  No collision protection
    # because the timestamp is per-second; on the rare second-bucket
    # collision the user can pass ``-o`` explicitly.
    if args.output is None:
        args.output = _default_output(result.mode.value)

    if not _save(result.image, args.output):
        return 1

    if not args.quiet:
        print(
            f"sstv-app-decode: wrote {args.output} "
            f"(mode={result.mode.value}, vis=0x{result.vis_code:02x}, "
            f"size={result.image.size[0]}x{result.image.size[1]})"
        )
    if args.read_text:
        _print_text(result.image, args.output, ())
    _print_fsk_scan(samples, fs, args.quiet)
    return 0


def _print_text(image: object, path: Path, station_ids: object) -> None:
    """Print the text lines read with confidence on ``image`` (``--read-text``)."""
    from open_sstv.core.station_id import StationId  # noqa: PLC0415
    from open_sstv.ml.text_reading import read_picture_text  # noqa: PLC0415

    ids = [s for s in station_ids if isinstance(s, StationId)]  # type: ignore[attr-defined]
    reads = read_picture_text(image, ids)
    if reads is None:
        print("sstv-app-decode: text reading unavailable (model weights missing)",
              file=sys.stderr)
        return
    for r in reads.shown:
        note = f", matches the {r.id_match} station ID" if r.id_match else ""
        unsure = "" if r.confident else ", ? marks unsure characters"
        print(f"sstv-app-decode: text on {path.name}: \"{r.marked}\" "
              f"(confidence {r.confidence:.2f}{note}{unsure})")
    if not reads.shown:
        print(f"sstv-app-decode: no text read with confidence on {path.name}")


def _describe_id(sid: object) -> str:
    """One station ID for the console: the call, and the CW text when it says more."""
    from open_sstv.core.station_id import StationId  # noqa: PLC0415

    assert isinstance(sid, StationId)
    unsure = "" if sid.trusted else ", unconfirmed"
    if sid.kind == "fsk":
        return f"{sid.text} (FSK ID{unsure})"
    return f"{sid.call} (CW ID \"{sid.text}\"{unsure})"


def _print_fsk_scan(samples: np.ndarray, fs: int, quiet: bool) -> None:
    """Print the FSK IDs anywhere in the recording (CW needs a picture's end)."""
    if quiet:
        return
    from open_sstv.core.station_id import scan_fsk_ids  # noqa: PLC0415

    for sid in scan_fsk_ids(samples, fs):
        print(f"sstv-app-decode: station ID at {sid.start_s:.1f} s: {_describe_id(sid)}")


def _default_output(mode_name: str) -> Path:
    out_dir = Path(platformdirs.user_pictures_dir()) / "Open-SSTV"
    timestamp = _dt.datetime.now(tz=_dt.UTC).strftime("%Y%m%d_%H%M%S")
    return out_dir / f"sstv_{mode_name}_{timestamp}.png"


def _save(image: object, path: Path) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)  # type: ignore[attr-defined]
    except (OSError, ValueError) as exc:
        print(f"sstv-app-decode: failed to write image: {exc}", file=sys.stderr)
        return False
    return True


def _main_deep(args: argparse.Namespace, samples: np.ndarray, fs: int) -> int:
    """Write every image ``deep_search`` finds; number them if there are several."""
    from open_sstv.core.deep_search import deep_search  # noqa: PLC0415
    from open_sstv.core.modes import MODE_TABLE  # noqa: PLC0415

    planes = False
    if args.read_text:
        from open_sstv.ml.textnet import wants_audio  # noqa: PLC0415

        planes = wants_audio()
    found = deep_search(samples, fs, denoise=not args.no_denoise, steer=args.steer,
                        audio_planes=planes)
    if not found:
        print("sstv-app-decode: no SSTV image found", file=sys.stderr)
        _print_fsk_scan(samples, fs, args.quiet)
        return 1
    base = args.output or _default_output(found[0].mode.value)
    for i, img in enumerate(found, start=1):
        path = base if len(found) == 1 else base.with_name(f"{base.stem}_{i}{base.suffix}")
        if not _save(img.image, path):
            return 1
        if not args.quiet:
            height = MODE_TABLE[img.mode].height
            rows = "complete" if img.complete else (
                f"lines {img.first_row}–{img.first_row + img.lines} of {height}"
            )
            print(
                f"sstv-app-decode: wrote {path} (mode={img.mode.value}, "
                f"from {'VIS' if img.source == 'vis' else 'line sync'} at "
                f"{img.start_s:.1f} s, {rows})"
            )
            for sid in img.station_ids:
                print(f"sstv-app-decode: station ID after {path.name}: {_describe_id(sid)}")
        if args.read_text:
            if img.audio is not None:
                from open_sstv.ml.text_reading import AUDIO_INFO_KEY  # noqa: PLC0415

                img.image.info[AUDIO_INFO_KEY] = img.audio
            _print_text(img.image, path, img.station_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
