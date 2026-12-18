"""ComfyUI 빌트인 노드를 런타임에 찾아 호출하는 헬퍼.

특정 모델(MiniMax/WAN/LTXV...)에 코드를 고정하지 않기 위해, 설치된 ComfyUI가
들고 있는 노드를 이름으로 찾아 쓰고, 넘길 인자는 그 노드가 선언한
INPUT_TYPES 에 맞춰 자동으로 걸러 낸다. 그래서 새 아키텍처가 추가돼도
이 파일은 손댈 필요가 없다.
"""

import importlib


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
    if clip_type is None:
        return ["stable_diffusion"]
    return [member.name.lower() for member in clip_type]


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
        raise RuntimeError(
            "ComfyUI 노드 '%s' 를 찾을 수 없습니다%s. ComfyUI 를 최신 버전으로 "
            "업데이트하거나 다른 방식을 고르세요." % (node_name, " (%s)" % purpose if purpose else ""))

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

    result = getattr(node_cls(), node_cls.FUNCTION)(**kwargs)
    if isinstance(result, dict):  # OUTPUT_NODE 스타일
        result = result.get("result", ())
    if not isinstance(result, tuple):
        result = (result,)
    return node_cls, result


def outputs_by_type(node_cls, result, type_name):
    """RETURN_TYPES 기준으로 특정 타입 출력만 순서대로 뽑는다."""
    types = getattr(node_cls, "RETURN_TYPES", ())
    return [result[i] for i, t in enumerate(types) if t == type_name and i < len(result)]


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
