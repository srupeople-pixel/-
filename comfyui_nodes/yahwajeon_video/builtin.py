"""ComfyUI 빌트인 노드를 런타임에 찾아 호출하는 헬퍼.

특정 모델(MiniMax/WAN/LTXV...)에 코드를 고정하지 않기 위해, 설치된 ComfyUI가
들고 있는 노드를 이름으로 찾아 쓰고, 넘길 인자는 그 노드가 선언한
INPUT_TYPES 에 맞춰 자동으로 걸러 낸다. 그래서 새 아키텍처가 추가돼도
이 파일은 손댈 필요가 없다.
"""

import importlib
import os
import re
import traceback


def _module(name):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def node_mappings():
    """ComfyUI 의 NODE_CLASS_MAPPINGS. ComfyUI 밖이면 빈 dict."""
    nodes = _module("nodes")
    return getattr(nodes, "NODE_CLASS_MAPPINGS", {}) if nodes else {}


def get_node(name):
    return node_mappings().get(name)


def comfyui_version():
    """설치된 ComfyUI 버전. 못 읽으면 None."""
    module = _module("comfyui_version")
    version = getattr(module, "__version__", None) if module else None
    return version if isinstance(version, str) else None


def available(names):
    """주어진 이름들 중 실제로 설치돼 있는 것만 순서대로."""
    mappings = node_mappings()
    return [name for name in names if name in mappings]


def model_list(*folder_keys):
    """folder_paths 에서 모델 파일 목록을 모은다 (여러 폴더 키를 합침)."""
    folder_paths = _module("folder_paths")
    if folder_paths is None:
        return []
    names = []
    for key in folder_keys:
        try:
            names.extend(folder_paths.get_filename_list(key))
        except Exception:
            continue
    seen = set()
    return [n for n in names if not (n in seen or seen.add(n))]


def clip_types():
    """설치된 ComfyUI 가 아는 모든 CLIP 타입 이름."""
    comfy_sd = _module("comfy.sd")
    clip_type = getattr(comfy_sd, "CLIPType", None) if comfy_sd else None
    names = []
    try:  # Enum 이 아닐 수도 있다 — 여기서 터지면 노드 전체가 안 뜬다
        for member in clip_type or ():
            name = getattr(member, "name", None)
            if isinstance(name, str):
                names.append(name.lower())
    except BaseException:
        names = []
    return names or ["stable_diffusion"]


def widget_default(definition):
    """노드 입력 정의에서 기본값을 뽑는다. 못 뽑으면 None."""
    if not isinstance(definition, (tuple, list)) or not definition:
        return None
    spec = definition[0]
    options = definition[1] if len(definition) > 1 and isinstance(definition[1], dict) else {}
    if "default" in options:
        return options["default"]
    if isinstance(spec, (list, tuple)):  # 콤보 — 첫 항목
        return spec[0] if spec else None
    return {"INT": 0, "FLOAT": 0.0, "STRING": "", "BOOLEAN": False}.get(spec)


def call_node(node_name, pool, purpose=""):
    """빌트인 노드를 pool 에서 맞는 인자만 골라 호출하고 (클래스, 결과튜플) 반환."""
    node_cls = get_node(node_name)
    if node_cls is None:
        raise RuntimeError(missing_node_message(node_name, purpose))

    spec = node_cls.INPUT_TYPES() or {}
    required = spec.get("required", {}) or {}
    optional = spec.get("optional", {}) or {}

    kwargs = {}
    missing = []
    for name, definition in required.items():
        if pool.get(name) is not None:
            kwargs[name] = pool[name]
            continue
        default = widget_default(definition)
        if default is None:
            missing.append(name)
        else:
            kwargs[name] = default
    for name in optional:
        if pool.get(name) is not None:
            kwargs[name] = pool[name]

    if missing:
        raise RuntimeError(
            "'%s' 노드에 필요한 입력 %s 을(를) 채울 수 없습니다%s."
            % (node_name, ", ".join(missing), " (%s)" % purpose if purpose else ""))

    try:
        raw = getattr(node_cls(), node_cls.FUNCTION)(**kwargs)
    except Exception as exc:  # 빌트인 노드 안에서 터진 오류 — 어디서 왜인지 남긴다
        if _passthrough(exc):
            raise
        raise RuntimeError(call_failure(node_name, purpose, kwargs, exc)) from exc
    return node_cls, normalize_result(raw)


def normalize_result(result):
    """노드 반환값을 값 튜플로 편다.

    ComfyUI 버전마다 모양이 다르다: 평범한 튜플, OUTPUT_NODE 의 dict,
    그리고 V3 스키마의 NodeOutput 객체(.result 에 실제 값이 들어 있다).
    """
    seen = 0
    while seen < 4:  # 중첩돼 있어도 몇 번만 벗긴다
        if isinstance(result, dict) and "result" in result:
            result = result["result"]
        elif isinstance(result, dict) and "ui" in result:
            result = ()  # 미리보기만 내보내는 노드
        elif isinstance(result, dict):
            break  # LATENT 같은 평범한 값 — 포장이 아니다
        elif hasattr(result, "result") and not isinstance(result, (tuple, list)):
            result = result.result
        else:
            break
        seen += 1

    if isinstance(result, tuple):
        return result
    if isinstance(result, list):
        return tuple(result)
    return (result,)


def _squash(text):
    return "".join(char for char in str(text).lower() if char.isalnum())


def resolve_node_name(name, preferred=()):
    """사람이 적은 이름을 실제 노드 이름으로. 하나로 안 좁혀지면 None.

    'MiniMaxH3ImageToVideo' 를 'MiniMax H3' 나 'minimaxh3imagetovideo' 로 적어도
    찾아 준다. 'MiniMax H3' 처럼 여러 노드에 걸리면 고르게 둬야 하므로 None.
    """
    if not name:
        return None
    if get_node(name) is not None:
        return name
    target = _squash(name)
    if not target:
        return None

    names = list(node_mappings())
    exact = [found for found in names if _squash(found) == target]
    if len(exact) == 1:
        return exact[0]

    partial = [found for found in names if target in _squash(found)]
    in_preferred = [found for found in partial if found in preferred]
    if len(in_preferred) == 1:
        return in_preferred[0]
    if len(partial) == 1:
        return partial[0]
    return None


def near_node_names(name, preferred=()):
    """이름이 비슷한 설치된 노드들 (오타 안내용)."""
    target = _squash(name)
    if not target:
        return []
    names = list(node_mappings())
    near = [found for found in names
            if target in _squash(found) or _squash(found) in target]
    ordered = [found for found in preferred if found in near]
    return ordered + [found for found in near if found not in ordered]


def missing_node_message(node_name, purpose="", alternatives=()):
    """설치 안 된 노드를 불렀을 때 — 버전과 대안을 같이 알려 준다."""
    lines = ["ComfyUI 노드 '%s' 를 찾을 수 없습니다%s."
             % (node_name, " (%s)" % purpose if purpose else "")]
    version = comfyui_version()
    if version:
        lines.append("  지금 설치된 ComfyUI 버전: %s" % version)
    near = near_node_names(node_name, alternatives)
    if near:
        lines.append("  혹시 이것들 중 하나인가요: %s" % ", ".join(near[:5]))
    installed = [name for name in alternatives if get_node(name)]
    if installed:
        lines.append("  지금 쓸 수 있는 것: %s" % ", ".join(installed))
    lines.append("  i2v_method 드롭다운에서 고르는 쪽이 확실합니다. 목록에 없으면 "
                 "ComfyUI 를 업데이트하거나 그 노드가 든 노드 팩을 설치하세요.")
    return "\n".join(lines)


def _looks_like_latent(value):
    """ComfyUI 의 LATENT 는 'samples' 를 가진 dict."""
    return isinstance(value, dict) and "samples" in value


def _looks_like_conditioning(value):
    """CONDITIONING 은 [[tensor, {...}], ...] 모양의 리스트."""
    if not isinstance(value, list) or not value:
        return False
    first = value[0]
    return isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[1], dict)


_PROBES = {"LATENT": _looks_like_latent, "CONDITIONING": _looks_like_conditioning}


def outputs_by_type(node_cls, result, type_name, fallback_index=None):
    """특정 타입의 출력만 순서대로 뽑는다.

    1) RETURN_TYPES 로 찾고,
    2) 못 찾으면 값의 모양으로 찾고 (V3 스키마처럼 RETURN_TYPES 가 없을 때),
    3) 그래도 없으면 관례상의 위치를 쓴다.
    """
    types = getattr(node_cls, "RETURN_TYPES", ()) or ()
    found = [result[i] for i, t in enumerate(types) if t == type_name and i < len(result)]
    if found:
        return found

    probe = _PROBES.get(type_name)
    if probe is not None:
        found = [value for value in result if probe(value)]
        if found:
            return found

    if fallback_index is not None and fallback_index < len(result):
        return [result[fallback_index]]
    return []


def sampler_names():
    comfy_samplers = _module("comfy.samplers")
    ksampler = getattr(comfy_samplers, "KSampler", None) if comfy_samplers else None
    return list(getattr(ksampler, "SAMPLERS", [])) or ["euler"]


def scheduler_names():
    comfy_samplers = _module("comfy.samplers")
    ksampler = getattr(comfy_samplers, "KSampler", None) if comfy_samplers else None
    return list(getattr(ksampler, "SCHEDULERS", [])) or ["normal"]


def missing_inputs(node_name, pool):
    """그 노드를 pool 로 호출할 때 채울 수 없는 필수 입력 이름들."""
    node_cls = get_node(node_name)
    if node_cls is None:
        return ["(노드 없음)"]
    required = (node_cls.INPUT_TYPES() or {}).get("required", {}) or {}
    missing = []
    for name, definition in required.items():
        if pool.get(name) is not None:
            continue
        if widget_default(definition) is None:
            missing.append(name)
    return missing


# ---- 빌트인 노드 실행 실패 진단 ------------------------------------------
# ComfyUI 는 커스텀 노드 안에서 난 예외를 "자체 코드에서 버그가 발생했습니다" 로만
# 보여 준다. 우리가 부른 빌트인 노드가 터진 거라면 어느 노드가, 어떤 입력으로,
# 어느 파일 몇 번째 줄에서 터졌는지까지 메시지에 담아야 원인을 찾을 수 있다.

_PASSTHROUGH_WORDS = ("Interrupt", "OutOfMemory", "OOM")


def _passthrough(exc):
    """ComfyUI 가 직접 처리하는 예외(실행 취소 / VRAM 부족)는 그대로 올려보낸다."""
    name = type(exc).__name__
    return any(word in name for word in _PASSTHROUGH_WORDS)


def describe_value(value):
    """오류 메시지에 넣을 값 요약. 텐서는 shape 까지 보여 준다."""
    if value is None or isinstance(value, bool) or isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return repr(value if len(value) <= 40 else value[:37] + "...")
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            return "%s%s" % (type(value).__name__, tuple(int(n) for n in shape))
        except Exception:
            return type(value).__name__
    if isinstance(value, dict):
        inner = getattr(value.get("samples"), "shape", None)
        if inner is not None:
            try:
                return "LATENT%s" % (tuple(int(n) for n in inner),)
            except Exception:
                return "LATENT"
        return "dict(%s)" % ", ".join(sorted(str(key) for key in value)[:6])
    if isinstance(value, (list, tuple)):
        return "%s[%d]" % (type(value).__name__, len(value))
    return type(value).__name__


def _origin(exc):
    """예외가 실제로 터진 파일:줄 (함수). 스택이 없으면 빈 문자열."""
    tb = getattr(exc, "__traceback__", None)
    if tb is None:
        return ""
    try:
        frames = traceback.extract_tb(tb)
    except Exception:
        return ""
    if not frames:
        return ""
    last = frames[-1]
    return "%s:%s (%s)" % (os.path.basename(last.filename), last.lineno, last.name)


_MISMATCH_WORDS = ("unpack", "shape", "size", "dimension", "channel",
                   "mat1", "mat2", "broadcast")

_WRONG_FOLDER = ("  힌트: 고른 파일이 %s 가 아닙니다. 다른 종류의 파일을 "
                 "models\\%s 폴더에 넣으면 드롭다운에는 뜨지만 불러올 때 터집니다.\n"
                 "  그 파일을 제자리로 옮기고(LoRA → models\\loras, "
                 "통합 모델 → models\\checkpoints, 확산 모델 → models\\diffusion_models), "
                 "%s 에서 진짜 %s 파일을 고르세요.")

# (메시지 조각들, 힌트) — 먼저 맞는 것 하나만 붙인다.
_HINT_RULES = (
    (("vae is invalid",), _WRONG_FOLDER % ("VAE", "vae", "vae_name", "VAE")),
    (("clip input is invalid", "clip is invalid"),
     _WRONG_FOLDER % ("텍스트 인코더", "text_encoders", "clip_name", "텍스트 인코더")),
    (("could not detect model type", "unexpected architecture",
      "unable to detect model type"),
     "  힌트: 이 파일의 모델 종류를 ComfyUI 가 알아보지 못했습니다. 확산 모델이 "
     "아니거나(VAE·LoRA·텍스트 인코더를 넣은 경우) ComfyUI 가 모르는 아키텍처입니다. "
     "파일 종류를 확인하고, 맞다면 ComfyUI 를 업데이트하거나 그 모델 전용 노드 팩을 "
     "설치하세요."),
    (_MISMATCH_WORDS,
     "  힌트: 모델 아키텍처와 이 노드가 서로 맞지 않을 때 이런 모양(shape) 오류가 "
     "납니다. 모델 전용 i2v 노드가 있으면 i2v_method_override 에 그 이름을 적고, "
     "VAE 와 텍스트 인코더도 같은 모델용인지 확인하세요."),
)


def _mismatch_hint(text):
    lowered = text.lower()
    for fragments, hint in _HINT_RULES:
        if any(fragment in lowered for fragment in fragments):
            return "\n" + hint
    return ""


def call_failure(node_name, purpose, kwargs, exc):
    """빌트인 노드 실행 실패를 원인 추적이 가능한 메시지로 바꾼다."""
    lines = ["'%s' 노드를 실행하다 오류가 났습니다%s."
             % (node_name, " (%s)" % purpose if purpose else "")]
    lines.append("  원인: %s: %s" % (type(exc).__name__, exc))
    origin = _origin(exc)
    if origin:
        lines.append("  위치: %s" % origin)
    if kwargs:
        lines.append("  넘긴 입력: %s"
                     % ", ".join("%s=%s" % (name, describe_value(value))
                                 for name, value in sorted(kwargs.items())))
    return "\n".join(lines) + _mismatch_hint(str(exc))


# ---- 이름을 모르는 i2v 노드 찾아내기 --------------------------------------

def _declared_inputs(node_cls):
    try:
        spec = node_cls.INPUT_TYPES() or {}
        return set(spec.get("required", {}) or {}) | set(spec.get("optional", {}) or {})
    except BaseException:
        # 남의 커스텀 노드가 INPUT_TYPES 에서 뭘 하든 우리까지 죽으면 안 된다
        return set()


def inputs_of_type(node_name, type_name):
    """그 노드가 선언한 입력 중 해당 타입인 것들을 선언 순서대로."""
    node_cls = get_node(node_name)
    if node_cls is None:
        return []
    try:
        spec = node_cls.INPUT_TYPES() or {}
    except BaseException:
        return []
    names = []
    for section in ("required", "optional"):
        for name, definition in (spec.get(section) or {}).items():
            declared = (definition[0]
                        if isinstance(definition, (list, tuple)) and definition else None)
            if declared == type_name:
                names.append(name)
    return names


def discover_i2v_nodes(known=()):
    """설치된 노드 중 '이미지 + VAE → LATENT' 모양인 것을 이름 없이 찾아낸다.

    KNOWN_I2V 목록에 없는 새 아키텍처(MiniMax 등)도 auto 가 집어낼 수 있게 한다.
    VAEEncode 처럼 pixels 를 받는 노드는 이미지 입력 이름이 달라 걸러진다.
    """
    mappings = node_mappings()
    cache_key = (id(mappings), len(mappings))
    cached = _DISCOVER_CACHE.get(cache_key)
    if cached is None:
        cached = _discover_all(mappings)
        _DISCOVER_CACHE.clear()  # 노드 목록이 바뀌면 이전 결과는 버린다
        _DISCOVER_CACHE[cache_key] = cached
    known = set(known)
    return [name for name in cached if name not in known]


_DISCOVER_CACHE = {}


def _discover_all(mappings):
    found = []
    for name, node_cls in list(mappings.items()):  # 순회 중 변경돼도 안전하게
        names = _declared_inputs(node_cls)
        if "vae" not in names or not any(
                "image" in name or "frame" in name for name in names):
            continue
        types = tuple(getattr(node_cls, "RETURN_TYPES", ()) or ())
        if types:
            if "LATENT" not in types:
                continue
        elif not {"positive", "negative"}.issubset(names):
            # RETURN_TYPES 가 없는 V3 노드는 conditioning 입력으로 확인한다
            continue
        found.append(name)
    return sorted(found)


# ---- 모델이 스스로 알려주는 latent 형식 ------------------------------------
# ComfyUI 모델은 latent_format 에 채널 수와 차원 수를 들고 있고
# (이미지 모델 = 2, 영상 모델 = 3), diffusion_model 클래스 이름이 아키텍처다.
# 이걸 읽으면 clip_type 추측보다 훨씬 정확하게 맞는 i2v 노드를 고를 수 있다.

def model_info(model):
    """(arch, channels, dimensions). 알 수 없는 값은 None."""
    inner = getattr(model, "model", None) or model
    latent_format = getattr(inner, "latent_format", None)
    diffusion = getattr(inner, "diffusion_model", None)
    arch = type(diffusion).__name__ if diffusion is not None else None
    channels = getattr(latent_format, "latent_channels", None)
    dimensions = getattr(latent_format, "latent_dimensions", None)
    return (arch if isinstance(arch, str) else None,
            channels if isinstance(channels, int) else None,
            dimensions if isinstance(dimensions, int) else None)


def latent_rank(latent):
    """LATENT 의 차원 수. samples 가 없거나 shape 를 모르면 None."""
    if not isinstance(latent, dict):
        return None
    shape = getattr(latent.get("samples"), "shape", None)
    try:
        return len(shape) if shape is not None else None
    except TypeError:
        return None


def latent_channels(latent):
    if not isinstance(latent, dict):
        return None
    shape = getattr(latent.get("samples"), "shape", None)
    try:
        return int(shape[1]) if shape is not None and len(shape) >= 2 else None
    except (TypeError, ValueError, IndexError):
        return None


def vae_info(vae):
    """(channels, dimensions, downscale). comfy.sd.VAE 가 들고 있는 값. 모르면 None."""
    channels = getattr(vae, "latent_channels", None)
    dimensions = getattr(vae, "latent_dim", None)
    downscale = getattr(vae, "downscale_ratio", None)
    if not isinstance(channels, int):
        channels = None
    if not isinstance(dimensions, int):
        dimensions = None
    if not isinstance(downscale, (int, float)):
        downscale = None
    return channels, dimensions, downscale


_GENERIC_ARCH_WORDS = frozenset((
    "model", "models", "transformer", "transformers", "unet", "dit", "net",
    "video", "image", "images", "latent", "diffusion", "predict", "base",
    "2d", "3d", "v1", "v2", "v3", "xl", "pipeline",
))


def arch_tokens(arch):
    """아키텍처 클래스 이름에서 모델 계열을 나타내는 조각만 뽑는다.

    'QwenImageTransformer2DModel' -> {'qwen'}, 'WanModel' -> {'wan'}.
    일반적인 단어(Model/Transformer/Video...)는 아무 노드 이름에나 들어 있어서 뺀다.
    """
    if not arch:
        return set()
    # CamelCase 를 단어로 쪼갠다 (숫자는 버린다): LTXVTransformer3D -> LTXV, Transformer, D
    words = re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]+|[a-z]+", arch)
    return {word.lower() for word in words
            if len(word) >= 3 and word.lower() not in _GENERIC_ARCH_WORDS}


def discover_empty_latent_nodes(known=()):
    """width/height 만 받아 LATENT 를 만드는 노드 (이미지/영상 입력 없음).

    모델마다 빈 latent 노드가 달라서(채널 수·패킹이 다름) 이름을 박아 둘 수 없다.
    """
    mappings = node_mappings()
    cache_key = (id(mappings), len(mappings))
    cached = _EMPTY_LATENT_CACHE.get(cache_key)
    if cached is None:
        cached = _discover_empty_latents(mappings)
        _EMPTY_LATENT_CACHE.clear()
        _EMPTY_LATENT_CACHE[cache_key] = cached
    known = set(known)
    return [name for name in cached if name not in known]


_EMPTY_LATENT_CACHE = {}


def _discover_empty_latents(mappings):
    found = []
    for name, node_cls in list(mappings.items()):
        types = tuple(getattr(node_cls, "RETURN_TYPES", ()) or ())
        if types != ("LATENT",):
            continue
        names = _declared_inputs(node_cls)
        if "width" not in names or "height" not in names:
            continue
        # 이미지나 VAE 를 받는 건 빈 latent 노드가 아니라 조건부 노드다
        if "vae" in names or any("image" in n or "frame" in n or "pixels" in n
                                 for n in names):
            continue
        found.append(name)
    return sorted(found)
