"""프레임 배치를 동영상 파일로 인코딩."""

import os
import shutil
import subprocess
import tempfile
import wave

import numpy as np

FORMATS = ("mp4", "webm", "gif", "webp", "png_sequence")
DITHERS = ("none", "bayer", "floyd_steinberg")

EXTENSIONS = {
    "mp4": ".mp4",
    "webm": ".webm",
    "gif": ".gif",
    "webp": ".webp",
    "png_sequence": "",
}

# ffmpeg 없이도 되는 포맷
_PIL_ONLY = ("webp", "png_sequence")


def find_ffmpeg():
    """ffmpeg 실행 파일 경로. 없으면 None."""
    for env in ("YAHWA_FFMPEG", "FFMPEG_PATH"):
        candidate = os.environ.get(env)
        if candidate and os.path.isfile(candidate):
            return candidate
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:  # ComfyUI 환경에 흔히 깔려 있는 번들 ffmpeg
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _quality_to_crf(quality, max_crf):
    """0(최저)~100(최고) 품질을 코덱별 CRF 로 변환."""
    quality = int(np.clip(quality, 0, 100))
    return int(round(max_crf * (1.0 - quality / 100.0)))


def write_wav(audio, path):
    """ComfyUI AUDIO({'waveform': [B,C,N], 'sample_rate': int}) -> 16bit wav."""
    waveform = audio["waveform"]
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().cpu().numpy()
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim == 1:
        waveform = waveform[None]

    pcm = np.clip(waveform, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16).T  # [N, C] 인터리브
    with wave.open(path, "wb") as fh:
        fh.setnchannels(pcm.shape[1])
        fh.setsampwidth(2)
        fh.setframerate(int(audio.get("sample_rate", 44100)))
        fh.writeframes(pcm.tobytes())
    return path


def _run_ffmpeg_pipe(ffmpeg, frames, args, out_path):
    height, width = frames.shape[1:3]
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "%dx%d" % (width, height),
    ] + args + [out_path]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        try:
            proc.stdin.write(np.ascontiguousarray(frames).tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass  # ffmpeg 가 먼저 죽은 경우 — 아래에서 stderr 로 원인을 알린다
        stderr = proc.stderr.read().decode("utf-8", "replace")
    finally:
        for pipe in (proc.stdin, proc.stderr):
            if pipe is not None and not pipe.closed:
                pipe.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg 인코딩 실패 (%d):\n%s" % (proc.returncode, stderr.strip()))
    return out_path


# 짝수 해상도 강제 — yuv420p 는 홀수 폭/높이를 못 받는다
_EVEN = "crop=trunc(iw/2)*2:trunc(ih/2)*2"


def _encode_ffmpeg(frames, out_path, fmt, fps, quality, loop_count, dither, audio_path):
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(
            "'%s' 포맷은 ffmpeg 가 필요합니다. ffmpeg 를 설치하거나 "
            "format 을 webp / png_sequence 로 바꾸세요." % fmt)

    args = ["-r", "%.6f" % fps, "-i", "-"]
    if audio_path:
        args += ["-i", audio_path]

    if fmt == "mp4":
        args += ["-vf", _EVEN, "-c:v", "libx264", "-preset", "medium",
                 "-crf", str(_quality_to_crf(quality, 51)), "-pix_fmt", "yuv420p"]
    elif fmt == "webm":
        args += ["-vf", _EVEN, "-c:v", "libvpx-vp9", "-b:v", "0",
                 "-crf", str(_quality_to_crf(quality, 63)), "-pix_fmt", "yuv420p"]
    elif fmt == "gif":
        use = {"none": "dither=none",
               "bayer": "dither=bayer:bayer_scale=5",
               "floyd_steinberg": "dither=floyd_steinberg"}[dither]
        args += ["-vf",
                 "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=%s" % use,
                 "-loop", str(int(loop_count))]
    else:
        raise ValueError("ffmpeg 경로로 처리할 수 없는 포맷: %s" % fmt)

    if audio_path and fmt in ("mp4", "webm"):
        args += ["-c:a", "aac" if fmt == "mp4" else "libopus", "-shortest"]
    else:
        args += ["-an"]

    return _run_ffmpeg_pipe(ffmpeg, frames, args, out_path)


def _encode_pil(frames, out_path, fmt, fps, quality, loop_count):
    from PIL import Image

    images = [Image.fromarray(f) for f in frames]
    if fmt == "webp":
        images[0].save(
            out_path, format="WEBP", save_all=True, append_images=images[1:],
            duration=max(1, int(round(1000.0 / fps))), loop=int(loop_count),
            quality=int(np.clip(quality, 0, 100)), method=4)
        return out_path

    if fmt == "gif":
        images[0].save(
            out_path, format="GIF", save_all=True, append_images=images[1:],
            duration=max(1, int(round(1000.0 / fps))), loop=int(loop_count),
            disposal=2, optimize=True)
        return out_path

    if fmt == "png_sequence":
        os.makedirs(out_path, exist_ok=True)
        for i, image in enumerate(images):
            image.save(os.path.join(out_path, "frame_%05d.png" % i), format="PNG")
        return out_path

    raise ValueError("PIL 경로로 처리할 수 없는 포맷: %s" % fmt)


def encode(frames, out_path, fmt="mp4", fps=12.0, quality=85,
           loop_count=0, dither="bayer", audio=None):
    """프레임 배치(uint8 [N,H,W,3])를 out_path 로 인코딩하고 경로를 돌려준다."""
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[0] == 0:
        raise ValueError("인코딩할 프레임이 없습니다.")
    if fmt not in FORMATS:
        raise ValueError("지원하지 않는 포맷: %s" % fmt)
    fps = max(0.1, float(fps))

    if fmt in _PIL_ONLY:
        return _encode_pil(frames, out_path, fmt, fps, quality, loop_count)

    audio_path = None
    tmpdir = None
    try:
        if audio is not None and fmt in ("mp4", "webm"):
            tmpdir = tempfile.mkdtemp(prefix="yahwa_audio_")
            audio_path = write_wav(audio, os.path.join(tmpdir, "audio.wav"))

        if fmt == "gif" and find_ffmpeg() is None:
            # ffmpeg 가 없으면 PIL 로라도 GIF 는 뽑아준다
            return _encode_pil(frames, out_path, "gif", fps, quality, loop_count)

        return _encode_ffmpeg(frames, out_path, fmt, fps, quality,
                              loop_count, dither, audio_path)
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
