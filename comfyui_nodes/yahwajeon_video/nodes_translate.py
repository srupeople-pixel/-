"""프롬프트 번역 노드."""

from . import translate as translate_mod

CATEGORY = "야화전/동영상"


class YahwaPromptTranslate:
    """한글 프롬프트를 텍스트 인코더가 알아듣는 언어로 번역한다."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": ""}),
                "provider": (translate_mod.provider_names(), {"default": translate_mod.AUTO}),
                "source_lang": (list(translate_mod.LANGUAGES), {"default": "ko"}),
                "target_lang": (list(translate_mod.LANGUAGES), {"default": "en"}),
                "only_if_hangul": ("BOOLEAN", {"default": True,
                                               "tooltip": "영어로만 쓴 프롬프트는 건드리지 않음"}),
            },
            "optional": {
                "glossary": ("STRING", {"multiline": True, "default": "",
                                        "tooltip": "한 줄에 하나씩 '한글=english'. "
                                                   "고유명사가 번역되어 뭉개지는 걸 막는다"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "original")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, text, provider, source_lang, target_lang, only_if_hangul, glossary=""):
        translated = translate_mod.translate(
            text, provider=provider, source=source_lang, target=target_lang,
            glossary=glossary, only_if_hangul=only_if_hangul)
        return (translated, text)
