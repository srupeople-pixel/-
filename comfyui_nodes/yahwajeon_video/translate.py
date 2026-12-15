"""프롬프트 번역 — 한글 프롬프트를 텍스트 인코더가 알아듣는 언어로 바꾼다.

영상 모델의 텍스트 인코더는 대부분 영어로 학습돼 있어서, 한글을 그대로 넣으면
무시되거나 엉뚱하게 해석된다. (WAN 의 UMT5 처럼 다국어 인코더는 어느 정도
알아듣기도 한다.) 여기서는 인코딩 직전에 번역을 끼워 넣되,
오프라인/API 백엔드를 골라 쓸 수 있게 한다.

API 키는 노드 입력이 아니라 환경변수로만 읽는다 — 노드 입력에 넣으면
워크플로 JSON 에 그대로 저장돼서 공유할 때 키가 새어 나간다.
"""

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")

AUTO = "auto"
NONE = "none"

LANGUAGES = ("ko", "en", "ja", "zh")

# 번역해도 뭉개지면 안 되는 고유명사를 감싸는 자리표시자.
# 기계번역을 통과해도 살아남도록 알파벳+숫자만 쓴다.
_PLACEHOLDER = "XQZ%dXQZ"
_PLACEHOLDER_RE = re.compile(r"XQZ\s*(\d+)\s*XQZ", re.IGNORECASE)

_CACHE = {}
_CACHE_LIMIT = 512
_PIPELINES = {}
_OLLAMA_PROBE = {}


def contains_hangul(text):
    return bool(HANGUL.search(text or ""))


# ---- 용어집 ---------------------------------------------------------------


def parse_glossary(text):
    """'한글=english' 줄들을 dict 로. 빈 줄과 # 주석은 무시."""
    terms = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for separator in ("=", "->", ":", "\t"):
            if separator in line:
                key, _, value = line.partition(separator)
                key, value = key.strip(), value.strip()
                if key and value:
                    terms[key] = value
                break
    return terms


def protect_terms(text, terms):
    """용어를 자리표시자로 바꿔 번역기가 건드리지 못하게 한다."""
    if not terms:
        return text, {}
    # 긴 용어부터 치환해야 짧은 용어가 긴 용어를 쪼개지 않는다
    ordered = sorted(terms.items(), key=lambda item: len(item[0]), reverse=True)
    mapping = {}
    for index, (source, target) in enumerate(ordered):
        if source not in text:
            continue
        token = _PLACEHOLDER % index
        text = text.replace(source, token)
        mapping[str(index)] = target
    return text, mapping


def restore_terms(text, mapping):
    if not mapping:
        return text

    def replace(match):
        return mapping.get(match.group(1), match.group(0))

    return _PLACEHOLDER_RE.sub(replace, text)


# ---- HTTP -----------------------------------------------------------------


def _urlopen(request, timeout):  # 테스트에서 갈아끼우는 지점
    return urllib.request.urlopen(request, timeout=timeout)


def _post_json(url, data, headers, timeout=20, form=False):
    if form:
        body = urllib.parse.urlencode(data).encode("utf-8")
        headers = dict(headers, **{"Content-Type": "application/x-www-form-urlencoded"})
    else:
        body = json.dumps(data).encode("utf-8")
        headers = dict(headers, **{"Content-Type": "application/json"})

    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _urlopen(request, timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise RuntimeError("번역 API 오류 (%s %s): %s" % (error.code, url, detail))
    except urllib.error.URLError as error:
        raise RuntimeError("번역 API 에 연결하지 못했습니다 (%s): %s" % (url, error.reason))


# ---- 백엔드 ---------------------------------------------------------------


class Provider:
    name = NONE
    label = ""

    def available(self):
        return True

    def requirement(self):
        return ""

    def translate(self, text, source, target):
        raise NotImplementedError


class NoneProvider(Provider):
    name = NONE
    label = "번역하지 않음"

    def translate(self, text, source, target):
        return text


class ArgosProvider(Provider):
    """argostranslate — 완전 오프라인, pip 설치만으로 동작 (GPU 불필요)."""

    name = "argos"
    label = "argostranslate (오프라인)"

    def requirement(self):
        return ("pip install argostranslate 후 언어팩 설치가 필요합니다.\n"
                "  python -c \"import argostranslate.package as p; p.update_package_index(); "
                "[p.install_from_path(x.download()) for x in p.get_available_packages() "
                "if x.from_code=='ko' and x.to_code=='en']\"")

    def available(self):
        try:
            import argostranslate.translate  # noqa: F401

            return True
        except Exception:
            return False

    def translate(self, text, source, target):
        import argostranslate.translate as argos

        result = argos.translate(text, source, target)
        if not result or result.strip() == text.strip():
            installed = {(lang.code) for lang in argos.get_installed_languages()}
            if source not in installed or target not in installed:
                raise RuntimeError("argostranslate 에 %s→%s 언어팩이 없습니다.\n%s"
                                   % (source, target, self.requirement()))
        return result


class TransformersProvider(Provider):
    """Helsinki-NLP opus-mt 계열 로컬 번역 모델. 오프라인이고 품질이 괜찮다."""

    name = "transformers"
    label = "transformers opus-mt (로컬 모델)"

    def requirement(self):
        return ("pip install transformers sentencepiece 가 필요합니다. "
                "모델은 처음 실행할 때 자동으로 내려받습니다 "
                "(환경변수 YAHWA_TRANSLATE_MODEL 로 모델 지정 가능).")

    def available(self):
        try:
            import transformers  # noqa: F401

            return True
        except Exception:
            return False

    def model_name(self, source, target):
        return os.environ.get("YAHWA_TRANSLATE_MODEL") or \
            "Helsinki-NLP/opus-mt-%s-%s" % (source, target)

    def translate(self, text, source, target):
        from transformers import pipeline

        name = self.model_name(source, target)
        if name not in _PIPELINES:
            try:
                _PIPELINES[name] = pipeline("translation", model=name)
            except Exception as error:
                raise RuntimeError("번역 모델 '%s' 을(를) 불러오지 못했습니다: %s\n%s"
                                   % (name, error, self.requirement()))
        output = _PIPELINES[name](text, max_length=512)
        if isinstance(output, list) and output:
            return output[0].get("translation_text", text)
        return text


class OllamaProvider(Provider):
    """로컬 Ollama LLM 으로 번역. 문맥을 살려서 번역 품질이 제일 자연스럽다."""

    name = "ollama"
    label = "Ollama (로컬 LLM)"

    def requirement(self):
        return ("Ollama 가 실행 중이어야 합니다. 기본 주소 http://127.0.0.1:11434 "
                "(환경변수 OLLAMA_HOST, 모델은 YAHWA_OLLAMA_MODEL 로 변경).")

    def available(self):
        """실제로 떠 있는지 짧게 확인한다 — auto 가 죽은 Ollama 를 고르면 안 된다."""
        host = self.host()
        if host not in _OLLAMA_PROBE:
            try:
                request = urllib.request.Request(host + "/api/tags", method="GET")
                with _urlopen(request, 1.5):
                    _OLLAMA_PROBE[host] = True
            except Exception:
                _OLLAMA_PROBE[host] = False
        return _OLLAMA_PROBE[host]

    def host(self):
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        return host if "://" in host else "http://" + host

    def model(self):
        return os.environ.get("YAHWA_OLLAMA_MODEL", "qwen2.5:7b")

    def translate(self, text, source, target):
        instruction = (
            "You translate image/video generation prompts from %s to %s.\n"
            "Rules: output ONLY the translation, no quotes, no explanation. "
            "Keep it as a comma-separated visual description. "
            "Leave any token shaped like XQZ<number>XQZ exactly as it is.\n\n"
            "Prompt: %s" % (source, target, text))
        payload = {"model": self.model(), "prompt": instruction, "stream": False,
                   "options": {"temperature": 0.1}}
        data = _post_json(self.host() + "/api/generate", payload, {}, timeout=120)
        result = (data.get("response") or "").strip()
        if not result:
            raise RuntimeError("Ollama 가 빈 응답을 돌려줬습니다. 모델 '%s' 이(가) 설치돼 있는지 "
                               "확인하세요 (ollama pull %s)." % (self.model(), self.model()))
        return result


class DeepLProvider(Provider):
    name = "deepl"
    label = "DeepL API (환경변수 DEEPL_API_KEY)"

    def requirement(self):
        return "환경변수 DEEPL_API_KEY 를 설정하세요."

    def key(self):
        return os.environ.get("DEEPL_API_KEY", "").strip()

    def available(self):
        return bool(self.key())

    def translate(self, text, source, target):
        key = self.key()
        if not key:
            raise RuntimeError(self.requirement())
        host = "api-free.deepl.com" if key.endswith(":fx") else "api.deepl.com"
        data = _post_json(
            "https://%s/v2/translate" % host,
            {"text": text, "source_lang": source.upper(), "target_lang": target.upper()},
            {"Authorization": "DeepL-Auth-Key " + key}, form=True)
        translations = data.get("translations") or []
        if not translations:
            raise RuntimeError("DeepL 응답에 번역문이 없습니다: %s" % str(data)[:200])
        return translations[0].get("text", text)


class PapagoProvider(Provider):
    name = "papago"
    label = "네이버 파파고 (환경변수 PAPAGO_CLIENT_ID/SECRET)"

    def requirement(self):
        return "환경변수 PAPAGO_CLIENT_ID 와 PAPAGO_CLIENT_SECRET 을 설정하세요."

    def credentials(self):
        return (os.environ.get("PAPAGO_CLIENT_ID", "").strip(),
                os.environ.get("PAPAGO_CLIENT_SECRET", "").strip())

    def available(self):
        return all(self.credentials())

    def translate(self, text, source, target):
        client_id, client_secret = self.credentials()
        if not (client_id and client_secret):
            raise RuntimeError(self.requirement())
        data = _post_json(
            "https://openapi.naver.com/v1/papago/n2mt",
            {"source": source, "target": target, "text": text},
            {"X-Naver-Client-Id": client_id, "X-Naver-Client-Secret": client_secret},
            form=True)
        result = ((data.get("message") or {}).get("result") or {}).get("translatedText")
        if not result:
            raise RuntimeError("파파고 응답에 번역문이 없습니다: %s" % str(data)[:200])
        return result


PROVIDERS = [NoneProvider(), ArgosProvider(), TransformersProvider(),
             OllamaProvider(), DeepLProvider(), PapagoProvider()]

# auto 가 시도하는 순서 — 오프라인/무료 우선
AUTO_ORDER = ("argos", "transformers", "ollama", "deepl", "papago")


def provider_names():
    return [AUTO] + [provider.name for provider in PROVIDERS]


def get_provider(name):
    for provider in PROVIDERS:
        if provider.name == name:
            return provider
    raise RuntimeError("알 수 없는 번역 백엔드: %s (가능한 값: %s)"
                       % (name, ", ".join(provider_names())))


def resolve_auto():
    """설치/설정된 백엔드 중 첫 번째. 없으면 None."""
    for name in AUTO_ORDER:
        provider = get_provider(name)
        if provider.available():
            return provider
    return None


def _cache_put(key, value):
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = value


def clear_cache():
    _CACHE.clear()
    _OLLAMA_PROBE.clear()


def translate(text, provider=AUTO, source="ko", target="en", glossary="",
              only_if_hangul=True, use_cache=True):
    """프롬프트를 번역한다. 번역이 필요 없거나 불가능하면 원문을 그대로 돌려준다."""
    text = text or ""
    if not text.strip() or source == target:
        return text
    if only_if_hangul and source == "ko" and not contains_hangul(text):
        return text  # 이미 영어면 건드리지 않는다

    if provider == AUTO:
        chosen = resolve_auto()
        if chosen is None:
            raise RuntimeError(
                "쓸 수 있는 번역 백엔드가 없습니다. 아래 중 하나를 준비하세요.\n" +
                "\n".join("  - %s: %s" % (p.label, p.requirement())
                          for p in PROVIDERS if p.name != NONE))
    else:
        chosen = get_provider(provider)
        if not chosen.available():
            raise RuntimeError("번역 백엔드 '%s' 를 쓸 수 없습니다. %s"
                               % (chosen.name, chosen.requirement()))

    if chosen.name == NONE:
        return text

    terms = parse_glossary(glossary)
    key = (chosen.name, source, target, text, tuple(sorted(terms.items())))
    if use_cache and key in _CACHE:
        return _CACHE[key]

    protected, mapping = protect_terms(text, terms)
    translated = chosen.translate(protected, source, target) or ""
    result = restore_terms(translated, mapping).strip() or text

    if use_cache:
        _cache_put(key, result)
    return result
