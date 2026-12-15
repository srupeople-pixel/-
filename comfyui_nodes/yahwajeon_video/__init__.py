"""야화전 동영상 노드 팩 for ComfyUI.

ComfyUI/custom_nodes/ 아래에 이 폴더를 두면 '야화전/동영상' 카테고리에 노드가 뜬다.
"""

from .nodes_frames import (
    YahwaFrameInterpolate,
    YahwaKenBurns,
    YahwaSpriteSheetToFrames,
)
from .nodes_i2v import YahwaImageToVideo
from .nodes_translate import YahwaPromptTranslate
from .nodes_video import YahwaLoadVideo, YahwaVideoCombine

NODE_CLASS_MAPPINGS = {
    "YahwaImageToVideo": YahwaImageToVideo,
    "YahwaPromptTranslate": YahwaPromptTranslate,
    "YahwaVideoCombine": YahwaVideoCombine,
    "YahwaLoadVideo": YahwaLoadVideo,
    "YahwaKenBurns": YahwaKenBurns,
    "YahwaFrameInterpolate": YahwaFrameInterpolate,
    "YahwaSpriteSheetToFrames": YahwaSpriteSheetToFrames,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YahwaImageToVideo": "Image to Video (모델 직접 지정)",
    "YahwaPromptTranslate": "프롬프트 번역 (한글 → 영어)",
    "YahwaVideoCombine": "동영상으로 저장 (Video Combine)",
    "YahwaLoadVideo": "동영상 불러오기 (Load Video)",
    "YahwaKenBurns": "이미지 → 팬/줌 영상 (Ken Burns)",
    "YahwaFrameInterpolate": "프레임 보간 (Interpolate)",
    "YahwaSpriteSheetToFrames": "스프라이트 시트 → 프레임",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
