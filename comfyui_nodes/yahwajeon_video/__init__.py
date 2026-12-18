"""야화전 동영상 노드 팩 for ComfyUI.

ComfyUI/custom_nodes/ 아래에 이 폴더를 두면 '야화전/동영상' 카테고리에 노드가 뜬다.
"""

import os
import traceback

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



# ---- INPUT_TYPES 안전망 -----------------------------------------------------
# ComfyUI 는 UI 를 띄울 때마다 노드마다 INPUT_TYPES() 를 부른다. 거기서 예외가
# 나면 그 노드는 목록에서 사라지고, 저장된 워크플로에서는 위젯 이름이 전부
# UNKNOWN 으로 뜨면서 "설치되지 않은 커스텀 노드" 로 보인다. 원인은 보통 우리
# 코드가 아니라 ComfyUI 쪽 함수가 바뀐 것인데, 아무 흔적도 남지 않아 찾기 어렵다.
# 그래서 예외를 잡아 콘솔에 원인을 찍고, 노드는 최소한의 형태로라도 띄운다.

def _guard_input_types(node_name, node_cls):
    original = node_cls.INPUT_TYPES

    def guarded(cls=None):
        try:
            return original()
        except BaseException as exc:
            traceback.print_exc()
            print("[야화전] '%s' 의 입력 목록을 만들지 못했습니다: %s: %s"
                  % (node_name, type(exc).__name__, exc))
            print("[야화전] 위 traceback 을 그대로 알려 주세요. 노드는 안내 문구만 "
                  "달고 뜹니다.")
            return {"required": {"error": ("STRING", {
                "multiline": True,
                "default": "이 노드의 입력 목록을 만들지 못했습니다.\n"
                           "ComfyUI 시작 로그의 [야화전] 줄을 확인하세요.\n"
                           "%s: %s" % (type(exc).__name__, exc)})}}

    node_cls.INPUT_TYPES = classmethod(guarded)


def _self_check():
    """로드 직후 한 번 돌려, 문제가 있으면 시작 로그에 바로 남긴다."""
    broken = []
    for node_name, node_cls in NODE_CLASS_MAPPINGS.items():
        _guard_input_types(node_name, node_cls)
        try:
            node_cls.INPUT_TYPES()
        except BaseException:  # guarded 가 삼키므로 여기 올 일은 거의 없다
            broken.append(node_name)
    if broken:
        print("[야화전] 입력 목록을 못 만든 노드: %s" % ", ".join(broken))


_self_check()

# 로드됐는지 한눈에 보이게 — 이 줄이 ComfyUI 시작 로그에 없으면 팩이 안 올라온 것이다
print("[야화전] 노드 팩 로드 완료 — 노드 %d개 (%s)"
      % (len(NODE_CLASS_MAPPINGS), os.path.dirname(os.path.abspath(__file__))))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
