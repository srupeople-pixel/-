"""프레임을 만들어 내는 노드들 (동영상 소스가 되는 IMAGE 배치 생성)."""

from . import compat, imageops

CATEGORY = "야화전/동영상"


class YahwaKenBurns:
    """정지 이미지 한 장에서 팬/줌 동영상 프레임을 만든다."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "frames": ("INT", {"default": 48, "min": 1, "max": 4096}),
                "width": ("INT", {"default": 768, "min": 16, "max": 8192, "step": 8}),
                "height": ("INT", {"default": 432, "min": 16, "max": 8192, "step": 8}),
                "zoom_start": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 8.0, "step": 0.01}),
                "zoom_end": ("FLOAT", {"default": 1.25, "min": 1.0, "max": 8.0, "step": 0.01}),
                "center_start_x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "center_start_y": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "center_end_x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "center_end_y": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "easing": (list(imageops.EASINGS), {"default": "ease_in_out"}),
                "sampling": (list(imageops.SAMPLING), {"default": "bilinear",
                                                       "tooltip": "픽셀아트는 nearest"}),
                "batch_index": ("INT", {"default": 0, "min": 0, "max": 4096,
                                        "tooltip": "입력이 배치일 때 사용할 이미지"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "render"
    CATEGORY = CATEGORY

    def render(self, image, frames, width, height, zoom_start, zoom_end,
               center_start_x, center_start_y, center_end_x, center_end_y,
               easing, sampling, batch_index):
        batch = compat.images_to_frames(image)
        source = batch[min(int(batch_index), len(batch) - 1)]
        out = imageops.ken_burns(
            source, frames, int(width), int(height),
            zoom_start=float(zoom_start), zoom_end=float(zoom_end),
            center_start=(float(center_start_x), float(center_start_y)),
            center_end=(float(center_end_x), float(center_end_y)),
            easing=easing, sampling=sampling)
        return (compat.frames_to_images(out), int(len(out)))


class YahwaFrameInterpolate:
    """프레임 사이를 블렌딩해 프레임 수(=부드러움)를 늘린다."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "multiplier": ("INT", {"default": 2, "min": 1, "max": 16}),
                "loop": ("BOOLEAN", {"default": False,
                                     "tooltip": "마지막→첫 프레임도 이어서 반복 재생용"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "interpolate"
    CATEGORY = CATEGORY

    def interpolate(self, images, multiplier, loop):
        frames = compat.images_to_frames(images)
        out = imageops.blend_interpolate(frames, int(multiplier), loop=bool(loop))
        return (compat.frames_to_images(out), int(len(out)))


class YahwaSpriteSheetToFrames:
    """스프라이트 시트를 애니메이션 프레임으로 잘라 동영상 소스로 쓴다."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "columns": ("INT", {"default": 4, "min": 1, "max": 256}),
                "rows": ("INT", {"default": 1, "min": 1, "max": 256}),
                "frame_count": ("INT", {"default": 0, "min": 0, "max": 65536,
                                        "tooltip": "0 = 칸 전부"}),
                "start_index": ("INT", {"default": 0, "min": 0, "max": 65535}),
                "order": (list(imageops.ORDERS), {"default": "row_major"}),
                "batch_index": ("INT", {"default": 0, "min": 0, "max": 4096}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "split"
    CATEGORY = CATEGORY

    def split(self, image, columns, rows, frame_count, start_index, order, batch_index):
        batch = compat.images_to_frames(image)
        source = batch[min(int(batch_index), len(batch) - 1)]
        out = imageops.split_sprite_sheet(
            source, int(columns), int(rows), frame_count=int(frame_count),
            start_index=int(start_index), order=order)
        return (compat.frames_to_images(out), int(len(out)))
