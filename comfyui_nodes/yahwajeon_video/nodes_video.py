"""동영상 저장 / 불러오기 노드."""

import os

import numpy as np

from . import compat, decode, encode

CATEGORY = "야화전/동영상"


class YahwaVideoCombine:
    """IMAGE 배치를 동영상 파일로 저장한다 (동영상 생성의 마지막 노드)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "frame_rate": ("FLOAT", {"default": 12.0, "min": 0.1, "max": 240.0, "step": 0.1}),
                "format": (list(encode.FORMATS), {"default": "mp4"}),
                "quality": ("INT", {"default": 85, "min": 0, "max": 100}),
                "filename_prefix": ("STRING", {"default": "yahwa/video"}),
                "nearest_upscale": ("INT", {"default": 1, "min": 1, "max": 8,
                                            "tooltip": "픽셀아트용 정수배 확대 (뭉개지지 않음)"}),
                "pingpong": ("BOOLEAN", {"default": False}),
                "loop_count": ("INT", {"default": 0, "min": 0, "max": 1000,
                                       "tooltip": "gif/webp 반복 횟수, 0 = 무한"}),
                "dither": (list(encode.DITHERS), {"default": "bayer"}),
                "save_to_output": ("BOOLEAN", {"default": True,
                                               "tooltip": "끄면 temp 폴더에 저장(미리보기용)"}),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("video_path", "frame_count")
    FUNCTION = "combine"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def combine(self, images, frame_rate, format, quality, filename_prefix,
                nearest_upscale, pingpong, loop_count, dither, save_to_output,
                audio=None):
        frames = compat.images_to_frames(images, upscale=nearest_upscale)
        if pingpong:
            from .imageops import pingpong as make_pingpong

            frames = make_pingpong(frames)

        base_dir = compat.output_directory() if save_to_output else compat.temp_directory()
        full_path, filename, subfolder = compat.resolve_save_path(
            filename_prefix, base_dir, encode.EXTENSIONS[format])

        encode.encode(frames, full_path, fmt=format, fps=frame_rate, quality=quality,
                      loop_count=loop_count, dither=dither, audio=audio)

        preview = self._preview(frames[0])
        result = {
            "filename": filename,
            "subfolder": subfolder,
            "type": "output" if save_to_output else "temp",
            "format": format,
        }
        return {
            "ui": {"gifs": [result], "images": preview},
            "result": (full_path, int(len(frames))),
        }

    def _preview(self, first_frame):
        """노드 안에서 바로 보이도록 첫 프레임을 temp 에 PNG 로 남긴다."""
        try:
            from PIL import Image

            path, filename, subfolder = compat.resolve_save_path(
                "yahwa_preview", compat.temp_directory(), ".png")
            Image.fromarray(first_frame).save(path, format="PNG")
            return [{"filename": filename, "subfolder": subfolder, "type": "temp"}]
        except Exception:
            return []


class YahwaLoadVideo:
    """동영상 파일을 IMAGE 배치로 읽어 온다."""

    @classmethod
    def INPUT_TYPES(cls):
        input_dir = compat.input_directory()
        try:
            files = sorted(
                name for name in os.listdir(input_dir)
                if os.path.isfile(os.path.join(input_dir, name))
                and name.lower().endswith(decode.VIDEO_EXTENSIONS))
        except OSError:
            files = []
        return {
            "required": {
                "video": (files or ["(input 폴더에 동영상 없음)"], {"video_upload": True}),
                "skip_first_frames": ("INT", {"default": 0, "min": 0, "max": 100000}),
                "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": 100000,
                                           "tooltip": "0 = 전부"}),
                "select_every_nth": ("INT", {"default": 1, "min": 1, "max": 100}),
                "force_width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 8}),
                "force_height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 8}),
            },
            "optional": {
                "path_override": ("STRING", {"default": "",
                                             "tooltip": "직접 경로 입력 시 위 선택보다 우선"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "FLOAT")
    RETURN_NAMES = ("images", "frame_count", "fps")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    @classmethod
    def _resolve(cls, video, path_override):
        if path_override:
            return path_override
        return os.path.join(compat.input_directory(), video)

    @classmethod
    def IS_CHANGED(cls, video, path_override="", **kwargs):
        path = cls._resolve(video, path_override)
        try:
            stat = os.stat(path)
            return "%s:%s" % (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return float("NaN")

    def load(self, video, skip_first_frames, frame_load_cap, select_every_nth,
             force_width, force_height, path_override=""):
        path = self._resolve(video, path_override)
        frames = decode.decode_frames(
            path, skip_first=skip_first_frames, frame_cap=frame_load_cap,
            every_nth=select_every_nth, force_width=force_width, force_height=force_height)
        fps = decode.probe(path)["fps"] / max(1, int(select_every_nth))
        return (compat.frames_to_images(frames), int(len(frames)), float(fps))
