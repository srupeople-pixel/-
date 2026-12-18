"""테스트용 가짜 ComfyUI.

실제 ComfyUI 를 띄우지 않고도 노드가 빌트인 노드를 올바른 인자로 호출하는지
검증하기 위해, nodes / folder_paths / comfy.sd / comfy.samplers 를 흉내 낸다.
"""

import enum
import sys
import types

CALLS = []


def reset():
    del CALLS[:]
    from yahwajeon_video import builtin
    builtin._DISCOVER_CACHE.clear()  # 가짜 노드 목록이 테스트마다 바뀐다
    builtin._EMPTY_LATENT_CACHE.clear()


def calls_of(name):
    return [args for called, args in CALLS if called == name]


def called(name):
    return bool(calls_of(name))


def _make_node(name, required, optional=None, return_types=("LATENT",), outputs=None):
    def run(self, **kwargs):
        CALLS.append((name, kwargs))
        if outputs is not None:
            return outputs(kwargs)
        return tuple("%s:%s" % (name, t) for t in return_types)

    return type(name, (object,), {
        "INPUT_TYPES": classmethod(lambda cls, r=required, o=optional: {
            "required": dict(r), "optional": dict(o or {})}),
        "RETURN_TYPES": tuple(return_types),
        "FUNCTION": "run",
        "run": run,
    })


COMBO = (["a", "b"],)
INT = ("INT", {"default": 1})
FLOAT = ("FLOAT", {"default": 1.0})
ANY = ("*",)


def build_nodes():
    mappings = {}

    mappings["UNETLoader"] = _make_node(
        "UNETLoader", {"unet_name": COMBO, "weight_dtype": COMBO}, return_types=("MODEL",))
    mappings["CLIPLoader"] = _make_node(
        "CLIPLoader", {"clip_name": COMBO, "type": COMBO}, return_types=("CLIP",))
    mappings["DualCLIPLoader"] = _make_node(
        "DualCLIPLoader", {"clip_name1": COMBO, "clip_name2": COMBO, "type": COMBO},
        return_types=("CLIP",))
    mappings["VAELoader"] = _make_node(
        "VAELoader", {"vae_name": COMBO}, return_types=("VAE",))
    mappings["LoraLoader"] = _make_node(
        "LoraLoader",
        {"model": ANY, "clip": ANY, "lora_name": COMBO,
         "strength_model": FLOAT, "strength_clip": FLOAT},
        return_types=("MODEL", "CLIP"),
        outputs=lambda kw: ("MODEL:lora", "CLIP:lora"))
    mappings["CheckpointLoaderSimple"] = _make_node(
        "CheckpointLoaderSimple", {"ckpt_name": COMBO},
        return_types=("MODEL", "CLIP", "VAE"),
        outputs=lambda kw: ("MODEL:ckpt", "CLIP:ckpt", "VAE:ckpt"))
    mappings["ImageOnlyCheckpointLoader"] = _make_node(
        "ImageOnlyCheckpointLoader", {"ckpt_name": COMBO},
        return_types=("MODEL", "CLIP_VISION", "VAE"),
        outputs=lambda kw: ("MODEL:svd", "CLIP_VISION:svd", "VAE:svd"))
    mappings["LoraLoaderModelOnly"] = _make_node(
        "LoraLoaderModelOnly",
        {"model": ANY, "lora_name": COMBO, "strength_model": FLOAT},
        return_types=("MODEL",),
        outputs=lambda kw: ("MODEL:lora_only",))
    mappings["CLIPTextEncode"] = _make_node(
        "CLIPTextEncode", {"text": ("STRING", {"default": ""}), "clip": ANY},
        return_types=("CONDITIONING",),
        outputs=lambda kw: ("COND:" + kw["text"],))
    mappings["CLIPVisionLoader"] = _make_node(
        "CLIPVisionLoader", {"clip_name": COMBO}, return_types=("CLIP_VISION",))
    mappings["CLIPVisionEncode"] = _make_node(
        "CLIPVisionEncode", {"clip_vision": ANY, "image": ANY, "crop": COMBO},
        return_types=("CLIP_VISION_OUTPUT",),
        outputs=lambda kw: ("VISION_OUT",))

    mappings["WanImageToVideo"] = _make_node(
        "WanImageToVideo",
        {"positive": ANY, "negative": ANY, "vae": ANY,
         "width": INT, "height": INT, "length": INT, "batch_size": INT},
        {"clip_vision_output": ANY, "start_image": ANY},
        return_types=("CONDITIONING", "CONDITIONING", "LATENT"),
        outputs=lambda kw: ("COND:wan_pos", "COND:wan_neg", "LATENT:wan"))
    mappings["WanFirstLastFrameToVideo"] = _make_node(
        "WanFirstLastFrameToVideo",
        {"positive": ANY, "negative": ANY, "vae": ANY,
         "width": INT, "height": INT, "length": INT, "batch_size": INT},
        {"clip_vision_start_image": ANY, "clip_vision_end_image": ANY,
         "start_image": ANY, "end_image": ANY},
        return_types=("CONDITIONING", "CONDITIONING", "LATENT"),
        outputs=lambda kw: ("COND:flf_pos", "COND:flf_neg", "LATENT:flf"))
    mappings["LTXVImgToVideo"] = _make_node(
        "LTXVImgToVideo",
        {"positive": ANY, "negative": ANY, "vae": ANY, "image": ANY,
         "width": INT, "height": INT, "length": INT, "batch_size": INT},
        return_types=("CONDITIONING", "CONDITIONING", "LATENT"),
        outputs=lambda kw: ("COND:ltx_pos", "COND:ltx_neg", "LATENT:ltx"))
    mappings["HunyuanImageToVideo"] = _make_node(
        "HunyuanImageToVideo",
        {"positive": ANY, "vae": ANY, "width": INT, "height": INT,
         "length": INT, "batch_size": INT, "guidance_type": (["v1", "v2"],)},
        {"start_image": ANY},
        return_types=("CONDITIONING", "LATENT"),
        outputs=lambda kw: ("COND:hunyuan", "LATENT:hunyuan"))
    mappings["SVD_img2vid_Conditioning"] = _make_node(
        "SVD_img2vid_Conditioning",
        {"clip_vision": ANY, "init_image": ANY, "vae": ANY, "width": INT, "height": INT,
         "video_frames": INT, "motion_bucket_id": INT, "fps": INT, "augmentation_level": FLOAT},
        return_types=("CONDITIONING", "CONDITIONING", "LATENT"),
        outputs=lambda kw: ("COND:svd_pos", "COND:svd_neg", "LATENT:svd"))
    mappings["CosmosImageToVideoLatent"] = _make_node(
        "CosmosImageToVideoLatent",
        {"vae": ANY, "width": INT, "height": INT, "length": INT, "batch_size": INT},
        {"start_image": ANY, "end_image": ANY},
        return_types=("LATENT",),
        outputs=lambda kw: ("LATENT:cosmos",))
    mappings["EmptyHunyuanLatentVideo"] = _make_node(
        "EmptyHunyuanLatentVideo",
        {"width": INT, "height": INT, "length": INT, "batch_size": INT},
        return_types=("LATENT",),
        outputs=lambda kw: ("LATENT:empty",))

    mappings["KSampler"] = _make_node(
        "KSampler",
        {"model": ANY, "seed": INT, "steps": INT, "cfg": FLOAT, "sampler_name": COMBO,
         "scheduler": COMBO, "positive": ANY, "negative": ANY, "latent_image": ANY,
         "denoise": FLOAT},
        return_types=("LATENT",),
        outputs=lambda kw: ("LATENT:sampled",))
    mappings["VAEDecode"] = _make_node(
        "VAEDecode", {"samples": ANY, "vae": ANY}, return_types=("IMAGE",),
        outputs=lambda kw: ("IMAGE:decoded",))
    return mappings


FILES = {
    "diffusion_models": ["wan2.1_i2v_14B.safetensors", "ltxv.safetensors"],
    "unet": ["legacy_unet.safetensors"],
    "text_encoders": ["umt5_xxl.safetensors", "llava_llama3.safetensors"],
    "clip": ["umt5_xxl.safetensors"],
    "vae": ["wan_2.1_vae.safetensors"],
    "loras": ["speedup_lora.safetensors"],
    "clip_vision": ["clip_vision_h.safetensors"],
    "checkpoints": ["ltx-2.5-merge.safetensors", "svd_xt.safetensors"],
}


class CLIPType(enum.Enum):
    STABLE_DIFFUSION = 1
    WAN = 2
    HUNYUAN_VIDEO = 3
    LTXV = 4
    COSMOS = 5


def install(exclude=()):
    """가짜 ComfyUI 모듈을 sys.modules 에 올린다. exclude 로 특정 노드를 뺄 수 있다."""
    reset()
    mappings = {k: v for k, v in build_nodes().items() if k not in exclude}

    nodes = types.ModuleType("nodes")
    nodes.NODE_CLASS_MAPPINGS = mappings

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_filename_list = lambda key: list(FILES.get(key, []))

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    comfy_sd = types.ModuleType("comfy.sd")
    comfy_sd.CLIPType = CLIPType
    comfy_samplers = types.ModuleType("comfy.samplers")
    comfy_samplers.KSampler = type("KSampler", (object,), {
        "SAMPLERS": ["euler", "dpmpp_2m", "uni_pc"],
        "SCHEDULERS": ["normal", "karras", "simple"],
    })
    comfy.sd = comfy_sd
    comfy.samplers = comfy_samplers

    for name, module in (("nodes", nodes), ("folder_paths", folder_paths),
                         ("comfy", comfy), ("comfy.sd", comfy_sd),
                         ("comfy.samplers", comfy_samplers)):
        sys.modules[name] = module
    return mappings


def uninstall():
    for name in ("nodes", "folder_paths", "comfy.sd", "comfy.samplers", "comfy"):
        sys.modules.pop(name, None)
    reset()


def add_minimax_h3(mappings):
    """ComfyUI 빌트인 MiniMax H3 i2v 노드 (영상+오디오 latent 를 한 번에 만든다)."""
    mappings["MiniMaxH3ImageToVideo"] = _make_node(
        "MiniMaxH3ImageToVideo",
        # 실제 노드는 conditioning 이 아니라 clip 과 프롬프트를 직접 받는다
        {"clip": ANY, "prompt": ("STRING", {"default": ""}), "vae": ANY,
         "width": INT, "height": INT, "length": INT, "batch_size": INT},
        {"start_image": ANY, "end_image": ANY},
        return_types=("CONDITIONING", "CONDITIONING", "LATENT"),
        outputs=lambda kw: ("COND:mm_pos", "COND:mm_neg", "LATENT:minimax"))
    return mappings


IMAGE_IN = ("IMAGE",)


def add_minimax_ref(mappings):
    """MiniMax H3 Ref2VA 노드 — 첫 프레임이 아니라 참조 이미지를 받는다."""
    mappings["MiniMaxH3ReferenceToVideo"] = _make_node(
        "MiniMaxH3ReferenceToVideo",
        {"positive": ANY, "negative": ANY, "vae": ANY,
         "width": INT, "height": INT, "length": INT, "batch_size": INT,
         "reference_image": IMAGE_IN},
        {"reference_image_2": IMAGE_IN, "reference_image_3": IMAGE_IN},
        return_types=("CONDITIONING", "CONDITIONING", "LATENT"),
        outputs=lambda kw: ("COND:ref_pos", "COND:ref_neg", "LATENT:ref2va"))
    return mappings


def add_moss(mappings):
    """Moss 계열 그림 모델용 가짜 노드 — 전용 빈 latent 노드를 갖는다."""
    mappings["EmptyMossImageLatent"] = _make_node(
        "EmptyMossImageLatent",
        {"width": INT, "height": INT, "batch_size": INT},
        return_types=("LATENT",),
        outputs=lambda kw: ("LATENT:moss_empty",))
    return mappings


def add_av_nodes(mappings):
    """영상+오디오를 한 번에 만드는 모델용: LATENT 두 개 + 오디오 디코더."""
    mappings["AVImageToVideo"] = _make_node(
        "AVImageToVideo",
        {"positive": ANY, "negative": ANY, "vae": ANY,
         "width": INT, "height": INT, "length": INT, "batch_size": INT},
        {"start_image": ANY},
        return_types=("CONDITIONING", "CONDITIONING", "LATENT", "LATENT"),
        outputs=lambda kw: ("COND:av_pos", "COND:av_neg",
                            "LATENT:av_video", "LATENT:av_audio"))
    mappings["VAEDecodeAudio"] = _make_node(
        "VAEDecodeAudio", {"samples": ANY, "vae": ANY}, return_types=("AUDIO",),
        outputs=lambda kw: ("AUDIO:decoded",))
    return mappings
