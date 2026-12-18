"""ComfyUI 런타임과의 경계.

ComfyUI 안에서는 torch 텐서/folder_paths 를 쓰고, 밖(테스트)에서는
numpy 만으로 동작하도록 얇게 감싼다. 실제 영상 로직은 전부 numpy 기반이라
이 파일만 ComfyUI 의존성을 안다.
"""

import importlib
import os
import re
import tempfile

import numpy as np

try:  # ComfyUI 안에서는 항상 존재
    import torch
except ImportError:  # 단위 테스트용
    torch = None


def _folder_paths():
    try:
        return importlib.import_module("folder_paths")
    except ImportError:
        return None


def _fallback_dir(name):
    """ComfyUI 밖(테스트 등)에서 쓰이는 임시 경로. 리포지토리를 더럽히지 않는다."""
    base = os.path.join(tempfile.gettempdir(), "yahwajeon_video", name)
    os.makedirs(base, exist_ok=True)
    return base


def _comfy_dir(getter_name, fallback_name):
    """ComfyUI 폴더를 묻되, 그 함수가 없거나 터지면 임시 폴더로 떨어진다."""
    fp = _folder_paths()
    getter = getattr(fp, getter_name, None) if fp else None
    if getter is not None:
        try:
            path = getter()
            if isinstance(path, str) and path:
                return path
        except BaseException:
            pass
    return _fallback_dir(fallback_name)


def output_directory():
    return _comfy_dir("get_output_directory", "output")


def temp_directory():
    return _comfy_dir("get_temp_directory", "temp")


def input_directory():
    return _comfy_dir("get_input_directory", "input")


_ILLEGAL = re.compile(r"[^\w\-. ]+", re.UNICODE)


def sanitize_prefix(prefix):
    """경로 탈출(../)과 금지 문자를 막는다. 하위 폴더 지정은 허용."""
    parts = []
    for part in str(prefix).replace("\\", "/").split("/"):
        part = _ILLEGAL.sub("_", part).strip()
        if part in ("", ".", ".."):
            continue
        parts.append(part)
    if not parts:
        parts = ["yahwa_video"]
    return "/".join(parts)


def resolve_save_path(prefix, base_dir, ext):
    """`prefix_00001.ext` 형태로 겹치지 않는 저장 경로를 만든다.

    Returns: (full_path, filename, subfolder)
    """
    prefix = sanitize_prefix(prefix)
    subfolder, _, name = prefix.rpartition("/")
    folder = os.path.join(base_dir, subfolder) if subfolder else base_dir
    os.makedirs(folder, exist_ok=True)

    pattern = re.compile(re.escape(name) + r"_(\d+)\D*$")
    counter = 1
    for existing in os.listdir(folder):
        m = pattern.match(os.path.splitext(existing)[0])
        if m:
            counter = max(counter, int(m.group(1)) + 1)

    filename = "{}_{:05d}{}".format(name, counter, ext)
    return os.path.join(folder, filename), filename, subfolder


def images_to_frames(images, upscale=1):
    """IMAGE 텐서([B,H,W,C] float 0~1) -> uint8 RGB ndarray [B,H,W,3]."""
    arr = images
    if torch is not None and isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4:
        raise ValueError("IMAGE 텐서는 [B,H,W,C] 형태여야 합니다 (받은 shape: %s)" % (arr.shape,))

    if arr.dtype != np.uint8:
        arr = (np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    channels = arr.shape[-1]
    if channels == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif channels == 4:
        # 알파는 검정 위에 합성해서 버린다 (mp4/webm 은 알파를 못 담음)
        rgb = arr[..., :3].astype(np.uint16)
        alpha = arr[..., 3:4].astype(np.uint16)
        arr = ((rgb * alpha + 127) // 255).astype(np.uint8)
    elif channels != 3:
        raise ValueError("지원하지 않는 채널 수: %d" % channels)

    upscale = max(1, int(upscale))
    if upscale > 1:
        arr = arr.repeat(upscale, axis=1).repeat(upscale, axis=2)
    return np.ascontiguousarray(arr)


def frames_to_images(frames):
    """uint8 RGB ndarray [B,H,W,3] -> IMAGE 텐서(float 0~1)."""
    arr = np.asarray(frames)
    if arr.ndim == 3:
        arr = arr[None]
    out = arr.astype(np.float32) / 255.0
    if torch is None:
        return out
    return torch.from_numpy(np.ascontiguousarray(out))


def _video_api():
    """ComfyUI 버전에 따라 다른 VIDEO 타입 API 를 찾아 준다. 없으면 None."""
    candidates = (
        ("comfy_api.latest._input_impl", "comfy_api.latest._util"),
        ("comfy_api.input_impl", "comfy_api.util"),
        ("comfy_api.input_impl.video_types", "comfy_api.util.video_types"),
    )
    for impl_name, util_name in candidates:
        try:
            impl = importlib.import_module(impl_name)
            util = importlib.import_module(util_name)
            video_from = getattr(impl, "VideoFromComponents", None)
            components = getattr(util, "VideoComponents", None)
            if video_from is not None and components is not None:
                return video_from, components
        except Exception:
            continue
    return None


def video_supported():
    return _video_api() is not None


def make_video(images, fps, audio=None):
    """IMAGE 배치를 ComfyUI VIDEO 객체로. 지원하지 않는 버전이면 None."""
    api = _video_api()
    if api is None:
        return None
    video_from, components = api
    try:
        from fractions import Fraction

        return video_from(components(images=images,
                                     audio=audio,
                                     frame_rate=Fraction(round(float(fps) * 1000), 1000)))
    except Exception:
        return None
