"""모델 비종속 Image to Video 올인원 노드.

unet / clip / vae / lora / clip_vision 을 전부 드롭다운에서 직접 고르고,
이미지 조건부(i2v) 단계는 설치된 ComfyUI 의 빌트인 노드로 분기한다.
WAN, LTXV, HunyuanVideo, SVD, Cosmos ... 무엇이든 같은 노드로 돌린다.
"""

from . import builtin, compat
from . import translate as translate_mod

CATEGORY = "야화전/동영상"

AUTO = "auto"
NONE = "none"
TEXT_TO_VIDEO = "text_to_video (이미지 조건 없음)"

# 알려진 i2v 조건부 노드 — 설치돼 있는 것만 드롭다운에 뜬다.
KNOWN_I2V = (
    "MiniMaxH3ImageToVideo",
    "MiniMaxH3CombinedImageAndReferenceToVideo",
    "MiniMaxH3ReferenceToVideo",
    "WanFirstLastFrameToVideo",
    "WanImageToVideo",
    "WanFunInpaintToVideo",
    "WanAnimateToVideo",
    "LTXVImgToVideo",
    "HunyuanImageToVideo",
    "SVD_img2vid_Conditioning",
    "CosmosImageToVideoLatent",
)

# 빈 latent 노드 — text_to_video 일 때 쓴다.
KNOWN_EMPTY_LATENT = (
    "EmptyWanLatentVideo",
    "EmptyHunyuanLatentVideo",
    "EmptyLTXVLatentVideo",
    "EmptyCosmosLatentVideo",
    "EmptyMochiLatentVideo",
    "EmptyLatentImage",
)

# diffusion_model 클래스 이름 조각 → 우선 시도할 i2v 노드.
# 모델이 스스로 알려주는 값이라 clip_type 추측보다 훨씬 정확하다.
ARCH_HINTS = (
    ("minimax", ("MiniMaxH3ImageToVideo",
                 "MiniMaxH3CombinedImageAndReferenceToVideo")),
    ("wan", ("WanFirstLastFrameToVideo", "WanImageToVideo")),
    ("hunyuanvideo", ("HunyuanImageToVideo",)),
    ("ltxv", ("LTXVImgToVideo",)),
    ("lightricks", ("LTXVImgToVideo",)),
    ("cosmos", ("CosmosImageToVideoLatent",)),
    ("videounet", ("SVD_img2vid_Conditioning",)),
)

# 각 i2v 노드가 만드는 latent 의 차원 수 (latent_format.latent_dimensions 기준:
# 2 = (B,C,H,W), 3 = (B,C,T,H,W)). SVD 는 프레임을 배치 차원에 쌓아 2를 쓴다.
DEFAULT_I2V_DIMENSIONS = 3
I2V_DIMENSIONS = {"SVD_img2vid_Conditioning": 2}

# 채널 수가 모델과 무관하게 고정인 노드만 적는다. 나머지는 모델을 따라가므로 비워 둔다.
I2V_CHANNELS = {"SVD_img2vid_Conditioning": 4}


def _i2v_fits_model(node_name, channels, dimensions):
    """그 노드가 만드는 latent 를 이 모델이 받을 수 있는지."""
    if dimensions is not None and I2V_DIMENSIONS.get(
            node_name, DEFAULT_I2V_DIMENSIONS) != dimensions:
        return False
    fixed = I2V_CHANNELS.get(node_name)
    return not (channels is not None and fixed is not None and fixed != channels)

# clip_type 힌트 → 우선 시도할 i2v 노드. 맞는 게 없으면 설치된 것 중 첫 번째.
AUTO_HINTS = (
    ("wan", ("WanFirstLastFrameToVideo", "WanImageToVideo")),
    ("hunyuan", ("HunyuanImageToVideo",)),
    ("ltxv", ("LTXVImgToVideo",)),
    ("cosmos", ("CosmosImageToVideoLatent",)),
    ("stable_video", ("SVD_img2vid_Conditioning",)),
)

WEIGHT_DTYPES = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")

# 메인 모델을 어디서 가져올지.
SOURCE_DIFFUSION = "diffusion_model (unet+clip+vae)"
SOURCE_CHECKPOINT = "checkpoint (통합 체크포인트)"
SOURCE_CHECKPOINT_SVD = "checkpoint_svd (SVD 전용, 텍스트 인코더 없음)"
SOURCE_MINIMAX_H3 = "minimax_h3 (전용 프리셋 — 파일 자동 선택)"
MODEL_SOURCES = (SOURCE_DIFFUSION, SOURCE_MINIMAX_H3,
                 SOURCE_CHECKPOINT, SOURCE_CHECKPOINT_SVD)

# MiniMax H3 파일명에 공통으로 들어가는 조각. 파인튠은 철자가 제각각이라
# ('minmaxxed' 처럼) 둘 다 본다.
MINIMAX_TOKENS = ("minimax", "minmax")

# minimax_h3 프리셋이 각 칸을 채울 때 쓰는 규칙.
#   입력 이름: (폴더, 반드시 포함, 동점이면 우선, 있으면 후보에서 제외)
# 폴더가 이미 종류를 갈라 주므로 avoid 는 같은 폴더 안에서 헷갈리는 것만 막는다.
MINIMAX_PRESET = (
    ("unet_name", ("diffusion_models", "unet"), MINIMAX_TOKENS, ("fl2va", "ref2va"),
     ("vae", "text_encoder", "textencoder")),
    ("clip_name", ("text_encoders", "clip"), MINIMAX_TOKENS, ("qwen",), ()),
    ("vae_name", ("vae",), MINIMAX_TOKENS, ("video",), ("audio",)),
    ("audio_vae_name", ("vae",), MINIMAX_TOKENS, ("audio",), ("video",)),
)

# 프리셋에서 비어 있어도 괜찮은 칸 (오디오는 선택 사항이다)
MINIMAX_OPTIONAL = ("audio_vae_name",)

# 그림 생성 단계 — SVD 는 텍스트 인코더가 없어 그림을 못 만든다
IMAGE_STAGE_SOURCES = (SOURCE_DIFFUSION, SOURCE_CHECKPOINT)
TARGET_FIRST_FRAME = "first_frame (이 그림이 1번 프레임, FL2VA)"
TARGET_REFERENCE = "reference_image (생김새만 참고, Ref2VA)"
IMAGE_TARGETS = (TARGET_FIRST_FRAME, TARGET_REFERENCE)

CHECKPOINT_LOADERS = {
    SOURCE_CHECKPOINT: "CheckpointLoaderSimple",
    SOURCE_CHECKPOINT_SVD: "ImageOnlyCheckpointLoader",
}


# 모델 폴더가 비었을 때 드롭다운에 넣는 자리표시자.
# 이게 실제 파일명으로 ComfyUI 에 넘어가면 엉뚱한 FileNotFoundError 가 나므로,
# 로더를 부르기 전에 걸러서 "무엇을 어디에 넣어야 하는지" 알려 준다.
EMPTY_MARK = "⚠ "


def _empty_marker(folder):
    return "%s%s 폴더가 비어 있습니다" % (EMPTY_MARK, folder)


def _is_empty_marker(value):
    return isinstance(value, str) and value.startswith(EMPTY_MARK)


def _require_model(value, input_name, folder, what):
    """자리표시자가 그대로 넘어왔으면 실행 전에 알아듣게 막는다."""
    if _is_empty_marker(value) or not value or value == NONE:
        raise RuntimeError(
            "%s 이(가) 선택되지 않았습니다. models/%s 폴더에 %s 을(를) 넣고 "
            "ComfyUI 를 재시작한 뒤 %s 에서 고르세요.\n"
            "(통합 체크포인트 한 장으로 쓰시려면 model_source 를 "
            "'%s' 로 바꾸고 ckpt_name 을 고르세요.)"
            % (input_name, folder, what, input_name, SOURCE_CHECKPOINT))
    return value


def _preset_pick(files, musts, prefers=(), avoid=()):
    """프리셋이 쓸 파일 하나를 고른다.

    (고른 것, 조건을 만족한 후보 전부) 를 돌려준다. 후보가 여럿이면 prefers
    토큰이 더 많이 든 쪽. 왜 그게 뽑혔는지 보여 줘야 하므로 후보 목록도 같이
    돌려준다.
    """
    best, best_score, matches = None, -1, []
    for name in files:
        low = name.lower()
        if not any(token in low for token in musts):
            continue
        if any(token in low for token in avoid):
            continue
        matches.append(name)
        score = sum(1 for token in prefers if token in low)
        if score > best_score:
            best, best_score = name, score
    return best, matches


def _combo(values, fallback):
    """드롭다운 목록. 비어 있으면 안내 문구 하나라도 띄워 노드가 깨지지 않게."""
    return list(values) if values else [fallback]


class YahwaImageToVideo:
    """Image to Video (모델 직접 지정)."""

    @classmethod
    def INPUT_TYPES(cls):
        unets = _combo(builtin.model_list("diffusion_models", "unet"),
                       _empty_marker("diffusion_models"))
        clips = _combo(builtin.model_list("text_encoders", "clip"),
                       _empty_marker("text_encoders"))
        vaes = _combo(builtin.model_list("vae"), _empty_marker("vae"))
        loras = [NONE] + builtin.model_list("loras")
        clip_visions = [NONE] + builtin.model_list("clip_vision")
        # 여기서 전체 노드를 스캔하면 안 된다 — ComfyUI 는 UI 를 띄울 때마다
        # INPUT_TYPES() 를 부르기 때문에 로딩이 멈춘다. 모르는 노드 탐지는
        # 실행 시점(_choose_method)에서만 한다.
        methods = [AUTO] + builtin.available(KNOWN_I2V) + [TEXT_TO_VIDEO]
        checkpoints = [NONE] + builtin.model_list("checkpoints")

        return {
            "required": {
                "model_source": (list(MODEL_SOURCES), {
                    "default": SOURCE_DIFFUSION,
                    "tooltip": "minimax_h3 로 두면 unet/clip/vae/audio_vae 와 clip_type 을 "
                               "폴더에서 알아서 찾아 쓰고 i2v 노드도 MiniMax 것으로 "
                               "고정합니다 (아래 칸은 비워 둬도 됩니다). "
                               "통합 체크포인트를 쓰려면 checkpoint 로 바꾸고 "
                               "ckpt_name 을 고르세요"}),
                "unet_name": (unets,),
                "weight_dtype": (list(WEIGHT_DTYPES),),
                "clip_name": (clips,),
                "clip_type": (builtin.clip_types(),),
                "vae_name": (vaes,),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 8,
                                  "tooltip": "0 이면 first_frame 크기를 그대로 사용"}),
                "height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 8}),
                "duration": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 120.0, "step": 0.1,
                                       "tooltip": "초 단위. 프레임 수 = duration × fps"}),
                "fps": ("FLOAT", {"default": 16.0, "min": 1.0, "max": 120.0, "step": 0.1}),
                "snap_length_4n1": ("BOOLEAN", {"default": True,
                                                "tooltip": "프레임 수를 4n+1 로 맞춤 (대부분의 영상 모델이 요구)"}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 1000}),
                "cfg": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (builtin.sampler_names(),),
                "scheduler": (builtin.scheduler_names(),),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "i2v_method": (methods, {"default": AUTO,
                                         "tooltip": "auto = clip_type 으로 추정. 직접 고를 수도 있음"}),
            },
            "optional": {
                "model": ("MODEL", {"tooltip": "연결하면 unet_name/ckpt_name 대신 이걸 쓴다"}),
                "clip": ("CLIP", {"tooltip": "연결하면 clip_name 대신 이걸 쓴다"}),
                "vae": ("VAE", {"tooltip": "연결하면 vae_name 대신 이걸 쓴다"}),
                "clip_vision": ("CLIP_VISION", {"tooltip": "연결하면 clip_vision_name 대신 이걸 쓴다"}),
                # ---- 그림 생성 단계 (Moss 등으로 첫 프레임/참조를 직접 만든다) ----
                "image_model_source": (list(IMAGE_STAGE_SOURCES),
                                       {"default": SOURCE_DIFFUSION,
                                        "tooltip": "그림 모델이 통합 체크포인트면 checkpoint 로"}),
                "image_ckpt_name": ([NONE] + builtin.model_list("checkpoints"),
                                    {"tooltip": "그림용 통합 체크포인트 (Moss 병합본 등). "
                                                "이걸 고르면 그림 생성 단계가 켜진다"}),
                "image_unet_name": ([NONE] + builtin.model_list("diffusion_models", "unet"),
                                    {"tooltip": "그림용 확산 모델. 이걸 고르면 그림 생성 "
                                                "단계가 켜지고, 결과가 아래 image_target 으로 간다"}),
                "image_clip_name": ([NONE] + builtin.model_list("text_encoders", "clip"),
                                    {"tooltip": "그림용 텍스트 인코더 (Moss 는 Qwen3.5-9B)"}),
                "image_clip_type": (builtin.clip_types(),
                                    {"tooltip": "그림 모델용 CLIP 타입 (Moss 는 moss_image)"}),
                "image_vae_name": ([NONE] + builtin.model_list("vae"),
                                   {"tooltip": "그림용 VAE (Moss 는 flux2-vae)"}),
                "image_prompt": ("STRING", {"default": "", "multiline": True,
                                            "tooltip": "비우면 위 prompt 를 그대로 쓴다"}),
                "image_steps": ("INT", {"default": 25, "min": 1, "max": 1000}),
                "image_cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "image_target": (list(IMAGE_TARGETS), {
                    "default": TARGET_FIRST_FRAME,
                    "tooltip": "만든 그림을 첫 프레임으로 쓸지(FL2VA), "
                               "참조로 쓸지(Ref2VA)"}),
                "audio_vae_name": ([NONE] + builtin.model_list("vae"), {
                    "tooltip": "영상+오디오를 함께 만드는 모델용 (MiniMax H3 는 "
                               "minimax_h3_audio_vae_fp32). 비우면 오디오를 건너뛴다"}),
                "audio_vae": ("VAE", {"tooltip": "오디오 VAE 소켓 입력"}),
                "image_model": ("MODEL", {"tooltip": "외부 로더를 쓸 때. image_unet_name 대신"}),
                "image_clip": ("CLIP",),
                "image_vae": ("VAE",),
                "reference_image": ("IMAGE", {
                    "tooltip": "참조(Ref2VA)용. 첫 프레임이 아니라 '이런 인물/느낌으로' 라는 "
                               "참고 자료다. 참조 입력이 있는 노드에만 전달된다"}),
                "reference_image2": ("IMAGE", {"tooltip": "두 번째 참조 이미지"}),
                "reference_image3": ("IMAGE", {"tooltip": "세 번째 참조 이미지"}),
                "ckpt_name": (checkpoints, {"tooltip": "model_source 가 checkpoint 일 때 쓰는 통합 모델"}),
                "override_vae": ("BOOLEAN", {"default": False,
                                             "tooltip": "체크포인트 내장 VAE 대신 위 vae_name 사용"}),
                "override_clip": ("BOOLEAN", {"default": False,
                                              "tooltip": "체크포인트 내장 텍스트 인코더 대신 clip_name 사용"}),
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "clip_name2": (["none"] + builtin.model_list("text_encoders", "clip"),
                               {"tooltip": "듀얼 텍스트 인코더 모델용 (예: HunyuanVideo)"}),
                "clip_vision_name": (clip_visions,
                                     {"tooltip": "WAN/SVD 계열 i2v 에 필요"}),
                "lora_name": (loras,),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "i2v_method_override": ("STRING", {"default": "",
                                                   "tooltip": "목록에 없는 커스텀 i2v 노드 이름을 직접 입력"}),
                "translate_prompt": (["off"] + [n for n in translate_mod.provider_names()
                                                if n != translate_mod.NONE],
                                     {"default": "off",
                                      "tooltip": "한글 프롬프트를 영어로 번역한 뒤 인코딩. "
                                                 "영어로만 쓴 프롬프트는 그대로 둔다"}),
                "translate_glossary": ("STRING", {"multiline": True, "default": "",
                                                  "tooltip": "한 줄에 하나씩 '한글=english'"}),
            },
        }

    RETURN_TYPES = ("VIDEO", "IMAGE", "LATENT", "IMAGE", "AUDIO")
    RETURN_NAMES = ("VIDEO", "frames", "latent", "generated_image", "audio")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    # ---- 내부 단계 -------------------------------------------------------

    def _load_text_encoder(self, clip_name, clip_name2, clip_type):
        _require_model(clip_name, "clip_name", "text_encoders", "텍스트 인코더")
        if clip_name2 and clip_name2 != NONE and builtin.get_node("DualCLIPLoader") is not None:
            _, out = builtin.call_node(
                "DualCLIPLoader",
                {"clip_name1": clip_name, "clip_name2": clip_name2, "type": clip_type},
                "텍스트 인코더 로드")
        else:
            _, out = builtin.call_node(
                "CLIPLoader",
                {"clip_name": clip_name, "type": clip_type, "clip_type": clip_type},
                "텍스트 인코더 로드")
        return out[0]

    def _load_vae(self, vae_name):
        _require_model(vae_name, "vae_name", "vae", "VAE")
        _, out = builtin.call_node("VAELoader", {"vae_name": vae_name}, "VAE 로드")
        return out[0]

    def _load_from_checkpoint(self, source, ckpt_name, clip_name, clip_name2, clip_type,
                              vae_name, override_vae, override_clip):
        """통합 체크포인트 한 장에서 MODEL/CLIP/VAE(+CLIP_VISION)를 꺼낸다."""
        if not ckpt_name or ckpt_name == NONE:
            raise RuntimeError(
                "model_source 가 '%s' 인데 ckpt_name 이 비어 있습니다. "
                "models/checkpoints 에 모델을 넣고 ckpt_name 에서 고르세요." % source)

        loader = CHECKPOINT_LOADERS[source]
        node_cls, out = builtin.call_node(loader, {"ckpt_name": ckpt_name}, "체크포인트 로드")

        def first(type_name, fallback_index=None):
            values = builtin.outputs_by_type(node_cls, out, type_name, fallback_index)
            return values[0] if values else None

        model = first("MODEL", 0)
        if model is None:
            raise RuntimeError("'%s' 가 MODEL 을 돌려주지 않았습니다." % loader)

        # CheckpointLoaderSimple: (MODEL, CLIP, VAE)
        # ImageOnlyCheckpointLoader: (MODEL, CLIP_VISION, VAE)
        clip = first("CLIP", 1 if source == SOURCE_CHECKPOINT else None)
        vae = first("VAE", 2)
        clip_vision = first("CLIP_VISION", 1 if source == SOURCE_CHECKPOINT_SVD else None)

        if override_vae or vae is None:
            vae = self._load_vae(vae_name)
        # SVD 체크포인트는 텍스트 인코더가 아예 없다 — 요청했을 때만 따로 불러온다
        if override_clip or (clip is None and source == SOURCE_CHECKPOINT):
            clip = self._load_text_encoder(clip_name, clip_name2, clip_type)

        return model, clip, vae, clip_vision

    def _load_models(self, source, ckpt_name, unet_name, weight_dtype, clip_name,
                     clip_name2, clip_type, vae_name, override_vae, override_clip,
                     ext_model=None, ext_clip=None, ext_vae=None):
        """(model, clip, vae, clip_vision) 반환.

        우선순위: 연결된 소켓 입력 > 체크포인트 > 드롭다운.
        clip 은 SVD 체크포인트에서 None 일 수 있다 (텍스트 인코더가 없는 모델).
        """
        model, clip, vae = ext_model, ext_clip, ext_vae

        if source != SOURCE_DIFFUSION:
            clip_satisfied = clip is not None or source == SOURCE_CHECKPOINT_SVD
            if model is not None and vae is not None and clip_satisfied:
                return model, clip, vae, None  # 체크포인트를 읽을 이유가 없다

            loaded = self._load_from_checkpoint(source, ckpt_name, clip_name, clip_name2,
                                                clip_type, vae_name, override_vae, override_clip)
            ckpt_model, ckpt_clip, ckpt_vae, ckpt_vision = loaded
            return (model or ckpt_model, clip or ckpt_clip, vae or ckpt_vae, ckpt_vision)

        if model is None:
            _require_model(unet_name, "unet_name", "diffusion_models", "확산 모델 본체")
            _, out = builtin.call_node("UNETLoader",
                                       {"unet_name": unet_name, "weight_dtype": weight_dtype},
                                       "확산 모델 로드")
            model = out[0]
        if clip is None:
            clip = self._load_text_encoder(clip_name, clip_name2, clip_type)
        if vae is None:
            vae = self._load_vae(vae_name)
        return model, clip, vae, None

    def _apply_lora(self, model, clip, lora_name, lora_strength):
        if not lora_name or lora_name == NONE or lora_strength == 0.0:
            return model, clip

        if clip is None:  # 텍스트 인코더가 없으면 모델에만 적용
            node_cls, out = builtin.call_node(
                "LoraLoaderModelOnly",
                {"model": model, "lora_name": lora_name, "strength_model": lora_strength},
                "LoRA 적용 (모델 전용)")
        else:
            node_cls, out = builtin.call_node(
                "LoraLoader",
                {"model": model, "clip": clip, "lora_name": lora_name,
                 "strength_model": lora_strength, "strength_clip": lora_strength},
                "LoRA 적용")
        models = builtin.outputs_by_type(node_cls, out, "MODEL", 0)
        clips = builtin.outputs_by_type(node_cls, out, "CLIP",
                                        1 if clip is not None else None)
        return (models[0] if models else model), (clips[0] if clips else clip)

    @staticmethod
    def _resolve_override(override):
        """손으로 적은 노드 이름을 실제 이름으로. 띄어쓰기·대소문자는 봐준다."""
        name = override.strip()
        resolved = builtin.resolve_node_name(name, KNOWN_I2V)
        if resolved is None:
            raise RuntimeError(builtin.missing_node_message(
                name, "이미지 조건부(i2v) — i2v_method_override", KNOWN_I2V))
        if resolved != name:
            print("[야화전] i2v_method_override '%s' 를 '%s' 로 읽었습니다."
                  % (name, resolved))
        return resolved

    @classmethod
    def _require_method_installed(cls, i2v_method, override):
        """고른 i2v 노드가 설치돼 있는지 모델 로드 전에 확인한다."""
        if (override or "").strip():
            cls._resolve_override(override)
            return
        if i2v_method not in (AUTO, TEXT_TO_VIDEO) and builtin.get_node(i2v_method) is None:
            raise RuntimeError(builtin.missing_node_message(
                i2v_method, "이미지 조건부(i2v)", KNOWN_I2V))

    def _decode_audio(self, audio_latents, audio_vae, audio_vae_name):
        """i2v 노드가 오디오 latent 를 같이 줬으면 오디오 VAE 로 디코딩한다.

        MiniMax H3 처럼 영상과 오디오를 한 번에 만드는 모델은 LATENT 를 두 개
        내놓고, 각각 전용 VAE 로 따로 디코딩해야 한다.
        """
        if not audio_latents:
            return None

        vae = audio_vae
        if vae is None:
            if not audio_vae_name or audio_vae_name == NONE or _is_empty_marker(audio_vae_name):
                print("[야화전] 참고: 오디오 latent 가 나왔지만 audio_vae_name 이 비어 "
                      "있어 오디오를 건너뜁니다. MiniMax H3 라면 "
                      "minimax_h3_audio_vae_fp32 를 고르세요.")
                return None
            vae = self._load_vae(audio_vae_name)

        node_name = ("VAEDecodeAudio" if builtin.get_node("VAEDecodeAudio")
                     else "VAEDecode")
        node_cls, out = builtin.call_node(
            node_name, {"samples": audio_latents[0], "vae": vae}, "오디오 VAE 디코딩")
        audios = builtin.outputs_by_type(node_cls, out, "AUDIO", 0)
        return audios[0] if audios else None

    def _encode_text(self, clip, text):
        _, out = builtin.call_node("CLIPTextEncode", {"clip": clip, "text": text}, "프롬프트 인코딩")
        return out[0]

    def _load_clip_vision(self, clip_vision_name):
        if not clip_vision_name or clip_vision_name == NONE:
            return None
        _, out = builtin.call_node("CLIPVisionLoader",
                                   {"clip_name": clip_vision_name}, "CLIP Vision 로드")
        return out[0]

    def _encode_vision(self, clip_vision, image):
        if clip_vision is None or image is None:
            return None
        _, out = builtin.call_node("CLIPVisionEncode",
                                   {"clip_vision": clip_vision, "image": image, "crop": "center"},
                                   "CLIP Vision 인코딩")
        return out[0]

    # ---- minimax_h3 프리셋 ----------------------------------------------

    def _minimax_preset(self, names, clip_type):
        """model_source 가 minimax_h3 일 때 파일과 clip_type 을 알아서 맞춘다.

        고른 값이 이미 MiniMax 파일이면 그대로 둔다 (여러 MiniMax 파일 중에서
        일부러 고른 것일 수 있다). 아니면 폴더에서 찾아 바꾸고, 무엇을 무엇으로
        바꿨는지 콘솔에 찍는다 — 말없이 바꾸면 왜 다른 게 돌아가는지 알 수 없다.
        """
        resolved = dict(names)
        for key, folders, musts, prefers, avoid in MINIMAX_PRESET:
            current = resolved.get(key)
            low = (current or "").lower()
            already = (current and current != NONE and not _is_empty_marker(current)
                       and any(t in low for t in musts)
                       and not any(t in low for t in avoid))
            if already:
                continue

            folder = folders[0]
            files = builtin.model_list(*folders)
            pick, matches = _preset_pick(files, musts, prefers, avoid)
            if pick is None:
                if key in MINIMAX_OPTIONAL:
                    print("[야화전] minimax_h3 프리셋: models/%s 에서 %s 에 쓸 파일을 "
                          "찾지 못해 건너뜁니다." % (folder, key))
                    resolved[key] = NONE
                    continue
                raise RuntimeError(
                    "minimax_h3 프리셋이 %s 에 쓸 파일을 models/%s 폴더에서 찾지 "
                    "못했습니다. 이름에 'minimax' 또는 'minmax' 가 든 파일이 거기 "
                    "있어야 합니다.\n지금 그 폴더에 있는 것: %s"
                    % (key, folder, ", ".join(files) or "(비어 있음)"))

            resolved[key] = pick
            others = [n for n in matches if n != pick]
            print("[야화전] minimax_h3 프리셋: %s = %s%s%s"
                  % (key, pick,
                     " (고르신 '%s' 대신)" % current
                     if current and current != NONE and not _is_empty_marker(current) else "",
                     " / 다른 후보: %s" % ", ".join(others) if others else ""))

        low = (clip_type or "").lower()
        if not any(token in low for token in MINIMAX_TOKENS):
            match = next((t for t in builtin.clip_types()
                          if any(token in t.lower() for token in MINIMAX_TOKENS)), None)
            if match:
                print("[야화전] minimax_h3 프리셋: clip_type = %s (고르신 '%s' 대신)"
                      % (match, clip_type))
                clip_type = match
            else:
                print("[야화전] minimax_h3 프리셋: 이 ComfyUI 에는 minimax 용 clip_type 이 "
                      "없어 '%s' 를 그대로 씁니다." % clip_type)
        return resolved, clip_type

    def _choose_method(self, i2v_method, override, clip_type, has_image, has_last_frame,

                       model_source=SOURCE_DIFFUSION, pool=None, model=None,
                       references=(), restrict=None):
        """auto 는 '설치돼 있고, 지금 가진 입력으로 실제 실행 가능한' 노드를 고른다."""
        if override:
            return self._resolve_override(override)
        if i2v_method == TEXT_TO_VIDEO or not has_image:
            return TEXT_TO_VIDEO
        if i2v_method != AUTO:
            if builtin.get_node(i2v_method) is None:
                raise RuntimeError(builtin.missing_node_message(
                    i2v_method, "이미지 조건부(i2v)", KNOWN_I2V))
            return i2v_method

        if model is not None:
            arch, channels, dimensions = builtin.model_info(model)
        else:
            arch, channels, dimensions = None, None, None

        # latent 형식이 모델과 다른 노드는 넣어 봐야 모양 오류로 터진다
        known = [name for name in builtin.available(KNOWN_I2V)
                 if _i2v_fits_model(name, channels, dimensions)]
        # 아는 노드 먼저, 그다음 '이 모델 전용으로 보이는' 모르는 노드.
        # 모양만 i2v 인 아무 노드나 집으면 엉뚱한 걸 돌려 시간만 버린다.
        installed = known + self._matching_unknown_nodes(arch)
        if restrict:
            # 프리셋이 켜져 있으면 그 계열 노드만 본다. 엉뚱한 노드를 집어
            # 몇 분씩 돌리고 모양 오류로 터지는 걸 막는다.
            narrowed = [name for name in installed
                        if any(token in name.lower() for token in restrict)]
            if not narrowed:
                raise RuntimeError(
                    "minimax_h3 프리셋을 골랐는데 MiniMax H3 용 i2v 노드가 설치돼 "
                    "있지 않습니다. ComfyUI 를 0.30.0 이상으로 올리거나 "
                    "model_source 를 '%s' 로 바꾸세요.\n"
                    "지금 설치된 i2v 노드: %s" % (SOURCE_DIFFUSION, ", ".join(installed)))
            installed = narrowed
        if not installed:
            raise RuntimeError(self._no_method_message(arch, dimensions))
        # SVD 체크포인트는 전용 노드 말고는 맞는 게 없다
        if model_source == SOURCE_CHECKPOINT_SVD and "SVD_img2vid_Conditioning" in installed:
            return "SVD_img2vid_Conditioning"

        ordered = []
        for hint, candidates in ARCH_HINTS:
            if hint in (arch or "").lower():
                ordered.extend(name for name in candidates if name in installed)
        for hint, candidates in AUTO_HINTS:
            if hint in (clip_type or "").lower():
                ordered.extend(name for name in candidates
                               if name in installed and name not in ordered)
        ordered.extend(name for name in installed if name not in ordered)

        blocked = []
        for name in ordered:
            # 끝 프레임이 없으면 first/last 전용 노드는 건너뛴다
            if "FirstLastFrame" in name and not has_last_frame:
                continue
            candidate_pool = dict(pool or {})
            candidate_pool.update(self._reference_pool(name, references))
            missing = builtin.missing_inputs(name, candidate_pool)
            if missing:
                blocked.append("%s (%s 없음)" % (name, ", ".join(missing)))
                continue
            if blocked:
                # 왜 앞 후보를 건너뛰었는지 안 보이면 엉뚱한 노드가 뽑힌 이유를 알 수 없다
                print("[야화전] auto 가 '%s' 를 골랐습니다. 건너뛴 후보: %s"
                      % (name, "; ".join(blocked)))
            return name

        raise RuntimeError(
            "지금 입력으로 실행할 수 있는 i2v 노드를 찾지 못했습니다.\n"
            "후보: %s\n"
            "clip_type 을 모델에 맞게 바꾸거나, i2v_method 에서 직접 고르거나, "
            "전용 노드가 있으면 i2v_method_override 에 그 이름을 적으세요."
            % ("; ".join(blocked) if blocked else "설치된 i2v 노드 없음"))

    # ---- 그림 생성 단계 --------------------------------------------------

    @staticmethod
    def _image_stage_on(source, ckpt_name, unet_name, ext_model):
        """그림 모델을 실제로 골랐을 때만 켠다."""
        if ext_model is not None:
            return True
        chosen = ckpt_name if source == SOURCE_CHECKPOINT else unet_name
        return bool(chosen) and chosen != NONE and not _is_empty_marker(chosen)

    @staticmethod
    def _snap16(value):
        """MOSS 계열은 가로세로가 16 의 배수여야 한다."""
        return max(16, int(value) // 16 * 16)

    def _generate_image(self, source, ckpt_name, unet_name, weight_dtype, clip_name,
                        clip_type, vae_name, prompt, negative_prompt, width, height,
                        first_frame, steps, cfg, sampler_name, scheduler, noise_seed,
                        ext_model, ext_clip, ext_vae):
        """그림 모델로 한 장 뽑아 IMAGE 로 돌려준다 (Moss → 첫 프레임/참조)."""
        model, clip, vae, _ = self._load_models(
            source, ckpt_name, unet_name, weight_dtype, clip_name, NONE,
            clip_type, vae_name, False, False,
            ext_model=ext_model, ext_clip=ext_clip, ext_vae=ext_vae)
        self._check_vae_matches_model(model, vae)
        if clip is None:
            raise RuntimeError(
                "그림을 만들려면 텍스트 인코더가 필요합니다. image_clip_name 을 고르거나 "
                "(Moss 는 Qwen3.5-9B, image_clip_type 은 moss_image) "
                "통합 체크포인트를 image_ckpt_name 에 넣으세요.")

        arch, _, _ = builtin.model_info(model)
        size_width, size_height = self._resolve_size(width, height, first_frame)
        size_width, size_height = self._snap16(size_width), self._snap16(size_height)

        positive = self._encode_text(clip, prompt)
        negative = self._encode_text(clip, negative_prompt)
        latent = self._empty_latent(
            {"width": size_width, "height": size_height, "length": 1, "batch_size": 1},
            arch, "그림용 빈 latent 생성")

        _, out = builtin.call_node(
            "KSampler",
            {"model": model, "seed": noise_seed, "noise_seed": noise_seed, "steps": steps,
             "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler,
             "positive": positive, "negative": negative, "latent_image": latent,
             "denoise": 1.0},
            "그림 샘플링")
        _, out = builtin.call_node("VAEDecode", {"samples": out[0], "vae": vae},
                                   "그림 VAE 디코딩")
        return out[0]

    @staticmethod
    def _reference_pool(method, references):
        """참조 이미지를 그 노드가 선언한 '참조' 입력에 순서대로 꽂는다.

        노드마다 이름이 제각각이라(reference_image / ref_images / ...) 선언된
        IMAGE 입력 중 이름에 ref 가 든 것을 찾아 쓴다. 참조 입력이 없는 노드
        (FL2VA 계열)에는 아무것도 넘기지 않는다.
        """
        images = [image for image in references if image is not None]
        if not images:
            return {}
        slots = [name for name in builtin.inputs_of_type(method, "IMAGE")
                 if "ref" in name.lower()]
        return {name: images[index] for index, name in enumerate(slots)
                if index < len(images)}

    @staticmethod
    def _matching_unknown_nodes(arch):
        """KNOWN_I2V 에 없지만 이 모델 전용으로 보이는 i2v 노드.

        아키텍처 이름 조각이 노드 이름에 들어 있어야 한다 (WanModel ↔ Wan*).
        아키텍처를 못 읽으면 판단 근거가 없으니 모양만 맞는 것들을 전부 준다.
        """
        unknown = builtin.discover_i2v_nodes(KNOWN_I2V)
        tokens = builtin.arch_tokens(arch)
        if not tokens:
            return unknown
        return [name for name in unknown
                if any(token in name.lower() for token in tokens)]

    def _check_vae_matches_model(self, model, vae):
        """VAE 의 latent 채널/차원을 모델이 선언한 것과 대조한다.

        여기가 어긋나면 어떤 i2v 노드를 골라도 전부 모양 오류로 터진다.
        무거운 인코딩을 시작하기 전에 잡아야 한다.
        """
        arch, channels, dimensions = builtin.model_info(model)
        vae_channels, vae_dimensions, downscale = builtin.vae_info(vae)

        # 채널 수는 막지 않는다 — 영상+오디오를 함께 만드는 모델은 VAE 채널이
        # 모델 선언과 다른 게 정상이다 (MiniMax H3: 영상 24채널, 오디오 32채널).
        if channels is not None and vae_channels is not None and channels != vae_channels:
            print("[야화전] 참고: 모델(%s)은 latent %d채널로 선언돼 있는데 고른 VAE 는 "
                  "%d채널입니다. 영상+오디오를 함께 만드는 모델이면 정상이니 그대로 "
                  "진행합니다. 모양 오류가 나면 vae_name 을 확인하세요."
                  % (arch or "?", channels, vae_channels))

        # 차원 수가 다르면 확실한 불일치다 (이미지 VAE ↔ 영상 모델)
        if dimensions is None or vae_dimensions is None or dimensions == vae_dimensions:
            return

        lines = ["VAE 가 모델과 맞지 않습니다. 이 조합으로는 어떤 i2v 노드를 골라도 "
                 "전부 모양(shape) 오류로 터집니다."]
        lines.append("  latent 차원 수 — 모델은 %d(%s), 이 VAE 는 %d(%s)"
                     % (dimensions, "이미지" if dimensions < 3 else "영상",
                        vae_dimensions, "이미지" if vae_dimensions < 3 else "영상"))
        lines.append("  모델: %s" % self._model_label(arch, dimensions))
        if downscale:
            lines.append("  이 VAE 의 공간 압축비: 1/%s" % (int(downscale)
                                                           if float(downscale).is_integer()
                                                           else downscale))
        lines.append("  vae_name 을 이 모델 전용 VAE 로 바꾸세요. 통합 체크포인트를 "
                     "쓰는 중이면 override_vae 를 꺼서 내장 VAE 를 쓰면 됩니다.")
        raise RuntimeError("\n".join(lines))

    @staticmethod
    def _model_label(arch, dimensions):
        if arch and dimensions is not None:
            return "%s (%d차원 latent)" % (arch, dimensions + 2)
        if arch:
            return arch
        return "알 수 없음"

    def _no_method_message(self, arch, dimensions):
        lines = ["지금 입력으로 실행할 수 있는 i2v 노드를 찾지 못했습니다.",
                 "  모델: %s" % self._model_label(arch, dimensions)]
        if dimensions is not None and dimensions < DEFAULT_I2V_DIMENSIONS:
            lines.append(
                "  이 모델은 이미지 latent 를 쓰는 모델이라, WAN·LTX·Hunyuan 같은 "
                "영상 i2v 노드가 만든 latent 를 넣을 수 없습니다.")
            lines.append(
                "  이 모델 전용 노드 팩을 설치한 뒤 i2v_method_override 에 그 노드 "
                "이름을 적거나, 영상 전용 모델(WAN 등)로 바꾸세요.")
        else:
            lines.append("  설치된 i2v 노드가 없습니다. i2v_method_override 에 "
                         "노드 이름을 직접 적거나 ComfyUI 를 업데이트하세요.")
        return "\n".join(lines)

    def _check_latent_matches_model(self, model, latent, method):
        """샘플링 전에 latent 형식을 모델이 선언한 것과 대조한다.

        어긋나면 KSampler 안에서 'unpack' 같은 모양 오류로 터지는데, 그 메시지로는
        원인을 알 수 없다. 여기서 먼저 무엇이 어떻게 다른지 알려 주고 멈춘다.
        """
        arch, channels, dimensions = builtin.model_info(model)
        rank = builtin.latent_rank(latent)
        got_channels = builtin.latent_channels(latent)

        # 채널 수는 막지 않는다 — 영상+오디오 모델은 영상 latent 채널(24)과
        # 모델 선언값(32, 오디오까지 합친 값)이 다른 게 정상이다.
        if channels is not None and got_channels is not None and channels != got_channels:
            print("[야화전] 참고: 모델(%s)은 latent %d채널로 선언돼 있는데 '%s' 가 만든 "
                  "latent 는 %d채널입니다. 영상+오디오 모델이면 정상이니 그대로 "
                  "진행합니다." % (arch or "?", channels, method, got_channels))

        # 차원 수가 다르면 확실한 불일치다 (이미지 latent ↔ 영상 모델)
        if dimensions is None or rank is None or rank == dimensions + 2:
            return

        lines = ["모델과 i2v 노드의 latent 형식이 서로 맞지 않습니다. "
                 "이대로 샘플링하면 모양(shape) 오류로 터집니다."]
        lines.append("  차원 수가 다릅니다 — 모델은 %d차원, '%s' 가 만든 latent 는 %d차원"
                     % (dimensions + 2, method, rank))
        lines.append("  모델: %s" % self._model_label(arch, dimensions))
        if dimensions is not None and dimensions < DEFAULT_I2V_DIMENSIONS:
            lines.append("  이 모델은 이미지 latent 모델입니다. 영상 i2v 노드로는 "
                         "안 되고, 이 모델 전용 노드 팩이 필요합니다 — 설치한 뒤 "
                         "i2v_method_override 에 그 노드 이름을 적으세요.")
        else:
            lines.append("  i2v_method 를 모델 아키텍처에 맞는 것으로 바꾸거나, "
                         "전용 노드 이름을 i2v_method_override 에 적으세요.")
        raise RuntimeError("\n".join(lines))

    @staticmethod
    def _empty_latent_candidates(arch):
        """모델 전용 빈 latent 노드를 먼저 — 채널 수와 패킹이 모델마다 다르다."""
        known = builtin.available(KNOWN_EMPTY_LATENT)
        tokens = builtin.arch_tokens(arch)
        if not tokens:
            return known
        pool = known + builtin.discover_empty_latent_nodes(KNOWN_EMPTY_LATENT)
        matched = [name for name in pool
                   if any(token in name.lower() for token in tokens)]
        return matched + [name for name in known if name not in matched]

    def _empty_latent(self, pool, arch=None, purpose="빈 latent 생성"):
        for name in self._empty_latent_candidates(arch):
            node_cls, out = builtin.call_node(name, pool, purpose)
            latents = builtin.outputs_by_type(node_cls, out, "LATENT")
            if latents:
                return latents[0]
        raise RuntimeError(
            "빈 latent 를 만들 노드를 찾지 못했습니다. i2v_method 를 직접 고르거나 "
            "first_frame 을 연결하세요.")

    def _conditioning(self, method, pool, positive, negative):
        """i2v 노드를 호출해 (positive, negative, latent) 를 갱신한다."""
        if method == TEXT_TO_VIDEO:
            if positive is None or negative is None:
                raise RuntimeError(
                    "텍스트 인코더가 없어 text_to_video 를 쓸 수 없습니다. "
                    "first_frame 을 연결하거나 override_clip 을 켜세요.")
            return positive, negative, self._empty_latent(pool), []

        node_cls, out = builtin.call_node(method, pool, "이미지 조건부(i2v)")
        conds = builtin.outputs_by_type(node_cls, out, "CONDITIONING")
        latents = builtin.outputs_by_type(node_cls, out, "LATENT")

        if len(conds) >= 1:
            positive = conds[0]
        if len(conds) >= 2:
            negative = conds[1]
        if not latents:
            raise RuntimeError("'%s' 노드가 LATENT 를 돌려주지 않았습니다." % method)
        if positive is None or negative is None:
            raise RuntimeError(
                "텍스트 인코더가 없어 '%s' 만으로는 conditioning 을 만들 수 없습니다. "
                "override_clip 을 켜서 clip_name 을 쓰거나, SVD 체크포인트라면 "
                "i2v_method 를 SVD_img2vid_Conditioning 으로 두세요." % method)
        # 영상+오디오 모델은 LATENT 를 두 개 준다 (영상 24채널 / 오디오 32채널)
        return positive, negative, latents[0], latents[1:]

    # ---- 실행 -----------------------------------------------------------

    def generate(self, model_source, unet_name, weight_dtype, clip_name, clip_type, vae_name,
                 prompt, negative_prompt, width, height, duration, fps,
                 snap_length_4n1, noise_seed, steps, cfg, sampler_name, scheduler,
                 denoise, i2v_method,
                 first_frame=None, last_frame=None, clip_name2=NONE,
                 clip_vision_name=NONE, lora_name=NONE, lora_strength=1.0,
                 i2v_method_override="", translate_prompt="off", translate_glossary="",
                 ckpt_name=NONE, override_vae=False, override_clip=False,
                 model=None, clip=None, vae=None, clip_vision=None,
                 reference_image=None, reference_image2=None, reference_image3=None,
                 image_model_source=SOURCE_DIFFUSION, image_ckpt_name=NONE,
                 image_unet_name=NONE, image_clip_name=NONE, image_clip_type=None,
                 image_vae_name=NONE, image_prompt="", image_steps=25, image_cfg=3.0,
                 image_target=TARGET_FIRST_FRAME,
                 image_model=None, image_clip=None, image_vae=None,
                 audio_vae_name=NONE, audio_vae=None):

        # 모델을 수 GB 불러오기 전에, 고른 i2v 노드가 있기는 한지부터 본다
        self._require_method_installed(i2v_method, i2v_method_override)

        # minimax_h3 프리셋: 파일/clip_type 을 알아서 맞추고, 이후 단계에는
        # 평범한 diffusion_model 소스처럼 보이게 한다.
        preset_tokens = None
        if model_source == SOURCE_MINIMAX_H3:
            resolved, clip_type = self._minimax_preset(
                {"unet_name": unet_name, "clip_name": clip_name,
                 "vae_name": vae_name, "audio_vae_name": audio_vae_name},
                clip_type)
            unet_name = resolved["unet_name"]
            clip_name = resolved["clip_name"]
            vae_name = resolved["vae_name"]
            audio_vae_name = resolved["audio_vae_name"]
            model_source = SOURCE_DIFFUSION
            preset_tokens = MINIMAX_TOKENS

        prompt = self._maybe_translate(prompt, translate_prompt, translate_glossary)
        negative_prompt = self._maybe_translate(negative_prompt, translate_prompt,
                                                translate_glossary)

        generated = None
        if self._image_stage_on(image_model_source, image_ckpt_name,
                                image_unet_name, image_model):
            generated = self._generate_image(
                image_model_source, image_ckpt_name, image_unet_name, weight_dtype,
                image_clip_name, image_clip_type or clip_type, image_vae_name,
                self._maybe_translate(image_prompt, translate_prompt, translate_glossary)
                or prompt,
                negative_prompt, width, height, first_frame,
                image_steps, image_cfg, sampler_name, scheduler, noise_seed,
                image_model, image_clip, image_vae)
            if image_target == TARGET_REFERENCE:
                reference_image = reference_image or generated
            else:
                first_frame = generated

        width, height = self._resolve_size(width, height, first_frame)
        length = self._resolve_length(duration, fps, snap_length_4n1)

        model, clip, vae, ckpt_clip_vision = self._load_models(
            model_source, ckpt_name, unet_name, weight_dtype, clip_name,
            clip_name2, clip_type, vae_name, override_vae, override_clip,
            ext_model=model, ext_clip=clip, ext_vae=vae)
        model, clip = self._apply_lora(model, clip, lora_name, lora_strength)
        self._check_vae_matches_model(model, vae)

        # SVD 체크포인트처럼 텍스트 인코더가 없으면 프롬프트를 인코딩할 수 없다.
        # 이때 conditioning 은 i2v 노드(SVD_img2vid_Conditioning)가 만들어 준다.
        if clip is not None:
            positive = self._encode_text(clip, prompt)
            negative = self._encode_text(clip, negative_prompt)
        else:
            positive = negative = None

        # 체크포인트에 CLIP Vision 이 들어 있으면 그걸 쓰고, 없으면 따로 불러온다
        clip_vision = clip_vision or ckpt_clip_vision or self._load_clip_vision(clip_vision_name)
        clip_vision_output = self._encode_vision(clip_vision, first_frame)

        # i2v 노드마다 입력 이름이 달라서, 쓸 만한 값을 전부 올려 두고
        # builtin.call_node 가 해당 노드가 선언한 것만 골라 쓰게 한다.
        pool = {
            "positive": positive,
            "negative": negative,
            "vae": vae,
            # 어떤 i2v 노드는 인코딩된 conditioning 대신 clip 과 프롬프트를 직접 받는다
            # (MiniMaxH3ImageToVideo 는 영상·오디오 조건을 한 번에 만들어야 해서 그렇다)
            "clip": clip,
            "prompt": prompt,
            "text": prompt,
            "positive_prompt": prompt,
            "negative_prompt": negative_prompt,
            "negative_text": negative_prompt,
            "width": width,
            "height": height,
            "length": length,
            "video_frames": length,
            "batch_size": 1,
            "fps": int(round(fps)),
            "start_image": first_frame,
            "image": first_frame,
            "init_image": first_frame,
            "end_image": last_frame,
            "clip_vision": clip_vision,
            "clip_vision_output": clip_vision_output,
            "clip_vision_start_image": clip_vision_output,
        }
        if last_frame is not None:
            pool["clip_vision_end_image"] = self._encode_vision(clip_vision, last_frame)

        references = [reference_image, reference_image2, reference_image3]
        method = self._choose_method(i2v_method, i2v_method_override, clip_type,
                                     first_frame is not None, last_frame is not None,
                                     model_source, pool, model, references,
                                     restrict=preset_tokens)
        pool.update(self._reference_pool(method, references))

        positive, negative, latent, audio_latents = self._conditioning(
            method, pool, positive, negative)
        self._check_latent_matches_model(model, latent, method)

        _, out = builtin.call_node(
            "KSampler",
            {"model": model, "seed": noise_seed, "noise_seed": noise_seed, "steps": steps,
             "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler,
             "positive": positive, "negative": negative, "latent_image": latent,
             "denoise": denoise},
            "샘플링")
        sampled = out[0]

        _, out = builtin.call_node("VAEDecode", {"samples": sampled, "vae": vae}, "VAE 디코딩")
        frames = out[0]

        audio = self._decode_audio(audio_latents, audio_vae, audio_vae_name)

        return (compat.make_video(frames, fps), frames, sampled,
                generated if generated is not None else frames, audio)

    @staticmethod
    def _maybe_translate(text, provider, glossary):
        """한글 프롬프트를 영어로. off 이거나 한글이 없으면 원문 그대로."""
        if provider == "off" or not translate_mod.contains_hangul(text):
            return text
        return translate_mod.translate(text, provider=provider, source="ko", target="en",
                                       glossary=glossary, only_if_hangul=True)

    @staticmethod
    def _resolve_size(width, height, first_frame):
        if width > 0 and height > 0:
            return int(width), int(height)
        if first_frame is None:
            raise RuntimeError("width/height 가 0 이면 first_frame 을 연결해야 합니다.")
        shape = getattr(first_frame, "shape", None)
        if not shape or len(shape) < 3:
            raise RuntimeError("first_frame 에서 크기를 읽을 수 없습니다.")
        source_h, source_w = int(shape[-3]), int(shape[-2])
        return (int(width) or source_w), (int(height) or source_h)

    @staticmethod
    def _resolve_length(duration, fps, snap):
        length = max(1, int(round(float(duration) * float(fps))))
        if snap:
            length = max(1, int(round((length - 1) / 4.0)) * 4 + 1)
        return length
