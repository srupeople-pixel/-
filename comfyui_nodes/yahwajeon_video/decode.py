"""동영상 파일 -> 프레임 배치."""

import json
import os
import shutil
import subprocess

import numpy as np

from .encode import find_ffmpeg

VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".gif", ".webp", ".m4v")


def find_ffprobe():
    for env in ("YAHWA_FFPROBE", "FFPROBE_PATH"):
        candidate = os.environ.get(env)
        if candidate and os.path.isfile(candidate):
            return candidate
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg = find_ffmpeg()
    if ffmpeg:  # 같은 디렉터리에 들어 있는 경우가 많다
        guess = os.path.join(os.path.dirname(ffmpeg), "ffprobe")
        for path in (guess, guess + ".exe"):
            if os.path.isfile(path):
                return path
    return None


def _parse_rate(value):
    try:
        if "/" in str(value):
            num, den = str(value).split("/")
            return float(num) / float(den) if float(den) else 0.0
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def probe(path):
    """width / height / fps / frame_count 를 읽어 온다."""
    ffprobe = find_ffprobe()
    if ffprobe is None:
        raise RuntimeError("ffprobe 를 찾을 수 없습니다. ffmpeg 를 설치하세요.")

    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
         "-show_entries", "format=duration", "-of", "json", path],
        capture_output=True, check=False)
    if out.returncode != 0:
        raise RuntimeError("ffprobe 실패: %s" % out.stderr.decode("utf-8", "replace").strip())

    data = json.loads(out.stdout.decode("utf-8", "replace") or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("영상 스트림을 찾지 못했습니다: %s" % path)
    stream = streams[0]

    fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate")) or 30.0
    try:
        frame_count = int(stream.get("nb_frames"))
    except (TypeError, ValueError):
        duration = float((data.get("format") or {}).get("duration") or 0.0)
        frame_count = int(round(duration * fps))

    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(fps),
        "frame_count": max(0, frame_count),
    }


def decode_frames(path, skip_first=0, frame_cap=0, every_nth=1,
                  force_width=0, force_height=0):
    """uint8 RGB ndarray [N,H,W,3] 로 디코딩."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg 를 찾을 수 없습니다. ffmpeg 를 설치하세요.")
    if not os.path.isfile(path):
        raise FileNotFoundError("영상 파일이 없습니다: %s" % path)

    info = probe(path)
    width, height = info["width"], info["height"]

    skip_first = max(0, int(skip_first))
    every_nth = max(1, int(every_nth))
    filters = []
    if skip_first or every_nth > 1:
        filters.append(
            r"select='gte(n\,{0})*not(mod(n-{0}\,{1}))'".format(skip_first, every_nth))
    if force_width > 0 and force_height > 0:
        width, height = int(force_width), int(force_height)
        filters.append("scale=%d:%d:flags=lanczos" % (width, height))

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", path]
    if filters:
        cmd += ["-vf", ",".join(filters), "-vsync", "0"]
    if frame_cap and int(frame_cap) > 0:
        cmd += ["-frames:v", str(int(frame_cap))]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg 디코딩 실패: %s" % proc.stderr.decode("utf-8", "replace").strip())

    frame_bytes = width * height * 3
    if frame_bytes == 0 or len(proc.stdout) < frame_bytes:
        raise RuntimeError("디코딩된 프레임이 없습니다: %s" % path)

    usable = (len(proc.stdout) // frame_bytes) * frame_bytes
    frames = np.frombuffer(proc.stdout[:usable], dtype=np.uint8)
    return frames.reshape(-1, height, width, 3).copy()
