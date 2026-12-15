"""프롬프트 번역 테스트 — HTTP 는 가짜 응답으로 갈아끼워 검증한다."""

import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import fake_comfy  # noqa: E402
from yahwajeon_video import translate as tr  # noqa: E402
from yahwajeon_video.nodes_i2v import SOURCE_DIFFUSION, YahwaImageToVideo  # noqa: E402
from yahwajeon_video.nodes_translate import YahwaPromptTranslate  # noqa: E402

# 패치하기 전의 진짜 탐지 로직 (테스트에서 되돌릴 때 쓴다)
REAL_OLLAMA_AVAILABLE = tr.OllamaProvider.available


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class HttpRecorder:
    """_urlopen 을 대체해 요청을 기록하고 미리 정한 응답을 돌려준다."""

    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        return FakeResponse(json.dumps(self.payload).encode("utf-8"))

    @property
    def last(self):
        return self.requests[-1]

    def last_body(self):
        return self.last.data.decode("utf-8")


class TranslateTestCase(unittest.TestCase):
    def setUp(self):
        tr.clear_cache()
        self.addCleanup(tr.clear_cache)
        self._env = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(self._env)))
        for key in ("DEEPL_API_KEY", "PAPAGO_CLIENT_ID", "PAPAGO_CLIENT_SECRET",
                    "OLLAMA_HOST", "YAHWA_OLLAMA_MODEL", "YAHWA_TRANSLATE_MODEL"):
            os.environ.pop(key, None)
        # 테스트 머신에 Ollama 가 떠 있든 아니든 결과가 흔들리지 않게 고정
        self.set_ollama_available(False)

    def set_ollama_available(self, flag):
        original = tr.OllamaProvider.available
        tr.OllamaProvider.available = lambda self: flag
        self.addCleanup(lambda: setattr(tr.OllamaProvider, "available", original))

    def use_real_ollama_probe(self):
        """진짜 탐지 로직을 되살린다."""
        original = tr.OllamaProvider.available
        tr.OllamaProvider.available = REAL_OLLAMA_AVAILABLE
        self.addCleanup(lambda: setattr(tr.OllamaProvider, "available", original))
        tr.clear_cache()

    def patch_http(self, payload):
        recorder = HttpRecorder(payload)
        original = tr._urlopen
        tr._urlopen = recorder
        self.addCleanup(lambda: setattr(tr, "_urlopen", original))
        return recorder


class TestHangulDetection(TranslateTestCase):
    def test_detects_hangul(self):
        self.assertTrue(tr.contains_hangul("고양이가 걷는다"))
        self.assertTrue(tr.contains_hangul("cinematic, 고양이"))
        self.assertTrue(tr.contains_hangul("ㄱㄴㄷ"))  # 자모만 있어도

    def test_plain_english_is_not_hangul(self):
        self.assertFalse(tr.contains_hangul("a cat walking, cinematic"))
        self.assertFalse(tr.contains_hangul(""))
        self.assertFalse(tr.contains_hangul(None))


class TestGlossary(TranslateTestCase):
    def test_parses_all_separators(self):
        terms = tr.parse_glossary("야화전=Yahwajeon\n구미호 -> Gumiho\n도깨비: Dokkaebi\n\n# 주석\n")
        self.assertEqual(terms, {"야화전": "Yahwajeon", "구미호": "Gumiho", "도깨비": "Dokkaebi"})

    def test_ignores_malformed_lines(self):
        self.assertEqual(tr.parse_glossary("= 빈키\n값없음=\n그냥문장\n"), {})

    def test_protect_and_restore_roundtrip(self):
        terms = {"야화전": "Yahwajeon"}
        protected, mapping = tr.protect_terms("야화전의 구미호", terms)
        self.assertNotIn("야화전", protected)
        self.assertEqual(tr.restore_terms(protected, mapping), "Yahwajeon의 구미호")

    def test_longer_terms_win(self):
        terms = {"구미호": "Gumiho", "구미호 전설": "Gumiho legend"}
        protected, mapping = tr.protect_terms("구미호 전설 이야기", terms)
        self.assertEqual(tr.restore_terms(protected, mapping), "Gumiho legend 이야기")

    def test_restore_survives_case_and_spacing_damage(self):
        # 기계번역이 자리표시자를 소문자로 바꾸거나 공백을 끼워 넣어도 복원된다
        self.assertEqual(tr.restore_terms("a xqz0xqz walks", {"0": "Gumiho"}), "a Gumiho walks")
        self.assertEqual(tr.restore_terms("a XQZ 0 XQZ walks", {"0": "Gumiho"}), "a Gumiho walks")

    def test_unknown_placeholder_is_left_alone(self):
        self.assertEqual(tr.restore_terms("XQZ9XQZ", {"0": "x"}), "XQZ9XQZ")


class TestOllamaProbe(TranslateTestCase):
    def test_auto_skips_ollama_when_not_running(self):
        self.use_real_ollama_probe()

        def refuse(request, timeout):
            raise OSError("connection refused")

        original = tr._urlopen
        tr._urlopen = refuse
        self.addCleanup(lambda: setattr(tr, "_urlopen", original))

        self.assertFalse(tr.OllamaProvider().available())
        with self.assertRaises(RuntimeError) as ctx:
            tr.translate("고양이", provider="auto")
        self.assertIn("Ollama", str(ctx.exception))  # 안내만 하고 고르지는 않는다

    def test_probe_result_is_cached(self):
        self.use_real_ollama_probe()
        recorder = self.patch_http({"models": []})
        provider = tr.OllamaProvider()
        self.assertTrue(provider.available())
        self.assertTrue(provider.available())
        self.assertEqual(len(recorder.requests), 1)
        self.assertTrue(recorder.last.full_url.endswith("/api/tags"))


class TestDispatch(TranslateTestCase):
    def test_none_provider_passes_through(self):
        self.assertEqual(tr.translate("고양이", provider="none"), "고양이")

    def test_english_prompt_is_untouched(self):
        recorder = self.patch_http({})
        self.assertEqual(tr.translate("a cat walking", provider="deepl"), "a cat walking")
        self.assertEqual(recorder.requests, [])  # API 호출조차 안 한다

    def test_blank_and_same_language(self):
        self.assertEqual(tr.translate("   ", provider="deepl"), "   ")
        self.assertEqual(tr.translate("고양이", provider="deepl", source="ko", target="ko"), "고양이")

    def test_unknown_provider_lists_options(self):
        with self.assertRaises(RuntimeError) as ctx:
            tr.translate("고양이", provider="papagoo")
        self.assertIn("papago", str(ctx.exception))

    def test_unavailable_provider_explains_requirement(self):
        with self.assertRaises(RuntimeError) as ctx:
            tr.translate("고양이", provider="deepl")
        self.assertIn("DEEPL_API_KEY", str(ctx.exception))

    def test_auto_picks_first_available(self):
        os.environ["PAPAGO_CLIENT_ID"] = "id"
        os.environ["PAPAGO_CLIENT_SECRET"] = "secret"
        recorder = self.patch_http({"message": {"result": {"translatedText": "a cat"}}})
        self.assertEqual(tr.translate("고양이", provider="auto"), "a cat")
        self.assertIn("papago", recorder.last.full_url)

    def test_auto_prefers_earlier_backend(self):
        os.environ["DEEPL_API_KEY"] = "key:fx"
        os.environ["PAPAGO_CLIENT_ID"] = "id"
        os.environ["PAPAGO_CLIENT_SECRET"] = "secret"
        recorder = self.patch_http({"translations": [{"text": "a cat"}]})
        tr.translate("고양이", provider="auto")
        self.assertIn("deepl", recorder.last.full_url)  # deepl 이 papago 보다 앞

    def test_auto_without_any_backend_lists_all(self):
        with self.assertRaises(RuntimeError) as ctx:
            tr.translate("고양이", provider="auto")
        message = str(ctx.exception)
        for expected in ("argos", "transformers", "Ollama", "DEEPL_API_KEY", "PAPAGO_CLIENT_ID"):
            self.assertIn(expected, message)

    def test_cache_avoids_second_call(self):
        os.environ["DEEPL_API_KEY"] = "key:fx"
        recorder = self.patch_http({"translations": [{"text": "a cat"}]})
        self.assertEqual(tr.translate("고양이", provider="deepl"), "a cat")
        self.assertEqual(tr.translate("고양이", provider="deepl"), "a cat")
        self.assertEqual(len(recorder.requests), 1)

        tr.clear_cache()
        tr.translate("고양이", provider="deepl")
        self.assertEqual(len(recorder.requests), 2)


class TestDeepL(TranslateTestCase):
    def test_request_shape_and_free_endpoint(self):
        os.environ["DEEPL_API_KEY"] = "abc:fx"
        recorder = self.patch_http({"translations": [{"text": "a walking cat"}]})
        self.assertEqual(tr.translate("걷는 고양이", provider="deepl"), "a walking cat")

        request = recorder.last
        self.assertEqual(request.full_url, "https://api-free.deepl.com/v2/translate")
        self.assertEqual(request.headers["Authorization"], "DeepL-Auth-Key abc:fx")
        body = recorder.last_body()
        self.assertIn("source_lang=KO", body)
        self.assertIn("target_lang=EN", body)

    def test_pro_endpoint_for_pro_key(self):
        os.environ["DEEPL_API_KEY"] = "abc"
        recorder = self.patch_http({"translations": [{"text": "x"}]})
        tr.translate("고양이", provider="deepl")
        self.assertEqual(recorder.last.full_url, "https://api.deepl.com/v2/translate")

    def test_empty_response_is_reported(self):
        os.environ["DEEPL_API_KEY"] = "abc:fx"
        self.patch_http({"translations": []})
        with self.assertRaises(RuntimeError) as ctx:
            tr.translate("고양이", provider="deepl")
        self.assertIn("DeepL", str(ctx.exception))


class TestPapago(TranslateTestCase):
    def test_request_shape(self):
        os.environ["PAPAGO_CLIENT_ID"] = "cid"
        os.environ["PAPAGO_CLIENT_SECRET"] = "csec"
        recorder = self.patch_http({"message": {"result": {"translatedText": "a cat"}}})
        self.assertEqual(tr.translate("고양이", provider="papago"), "a cat")

        request = recorder.last
        self.assertEqual(request.headers["X-naver-client-id"], "cid")
        self.assertEqual(request.headers["X-naver-client-secret"], "csec")
        self.assertIn("source=ko", recorder.last_body())

    def test_missing_secret_is_reported(self):
        os.environ["PAPAGO_CLIENT_ID"] = "cid"
        with self.assertRaises(RuntimeError) as ctx:
            tr.translate("고양이", provider="papago")
        self.assertIn("PAPAGO_CLIENT_SECRET", str(ctx.exception))


class TestOllama(TranslateTestCase):
    def setUp(self):
        super().setUp()
        self.set_ollama_available(True)

    def test_request_shape_and_defaults(self):
        recorder = self.patch_http({"response": "  a walking cat  "})
        self.assertEqual(tr.translate("걷는 고양이", provider="ollama"), "a walking cat")

        self.assertEqual(recorder.last.full_url, "http://127.0.0.1:11434/api/generate")
        body = json.loads(recorder.last_body())
        self.assertEqual(body["model"], "qwen2.5:7b")
        self.assertFalse(body["stream"])
        self.assertIn("걷는 고양이", body["prompt"])
        self.assertIn("XQZ", body["prompt"])  # 자리표시자를 건드리지 말라는 지시 포함

    def test_host_and_model_from_env(self):
        os.environ["OLLAMA_HOST"] = "192.168.0.5:9999"
        os.environ["YAHWA_OLLAMA_MODEL"] = "gemma3:12b"
        recorder = self.patch_http({"response": "a cat"})
        tr.translate("고양이", provider="ollama")
        self.assertEqual(recorder.last.full_url, "http://192.168.0.5:9999/api/generate")
        self.assertEqual(json.loads(recorder.last_body())["model"], "gemma3:12b")

    def test_empty_response_suggests_pull(self):
        self.patch_http({"response": "   "})
        with self.assertRaises(RuntimeError) as ctx:
            tr.translate("고양이", provider="ollama")
        self.assertIn("ollama pull", str(ctx.exception))


class TestGlossaryThroughTranslation(TranslateTestCase):
    def test_terms_survive_the_round_trip(self):
        os.environ["DEEPL_API_KEY"] = "k:fx"

        def respond(request, timeout):
            body = request.data.decode("utf-8")
            self.assertIn("XQZ0XQZ", body)  # 고유명사는 번역기에 노출되지 않는다
            self.assertNotIn("%EC%95%BC", body)
            return FakeResponse(json.dumps(
                {"translations": [{"text": "a fox of xqz0xqz"}]}).encode("utf-8"))

        original = tr._urlopen
        tr._urlopen = respond
        self.addCleanup(lambda: setattr(tr, "_urlopen", original))
        result = tr.translate("야화전의 여우", provider="deepl", glossary="야화전=Yahwajeon")
        self.assertEqual(result, "a fox of Yahwajeon")


class TestTranslateNode(TranslateTestCase):
    def test_returns_translation_and_original(self):
        os.environ["DEEPL_API_KEY"] = "k:fx"
        self.patch_http({"translations": [{"text": "a cat"}]})
        text, original = YahwaPromptTranslate().run(
            "고양이", "deepl", "ko", "en", True, glossary="")
        self.assertEqual((text, original), ("a cat", "고양이"))

    def test_provider_list_includes_auto_and_none(self):
        providers = YahwaPromptTranslate.INPUT_TYPES()["required"]["provider"][0]
        self.assertEqual(providers[0], "auto")
        self.assertIn("none", providers)
        self.assertIn("ollama", providers)


class TestI2VIntegration(TranslateTestCase):
    def setUp(self):
        super().setUp()
        fake_comfy.install()
        self.addCleanup(fake_comfy.uninstall)
        self.node = YahwaImageToVideo()

    def args(self, **overrides):
        import numpy as np

        args = dict(
            model_source=SOURCE_DIFFUSION, unet_name="u", weight_dtype="default", clip_name="c", clip_type="wan",
            vae_name="v", prompt="걷는 고양이", negative_prompt="흐릿함",
            width=64, height=64, duration=1.0, fps=8.0, snap_length_4n1=True,
            noise_seed=0, steps=10, cfg=6.0, sampler_name="euler", scheduler="normal",
            denoise=1.0, i2v_method="auto", first_frame=np.zeros((1, 8, 8, 3), np.float32),
            clip_vision_name="none")
        args.update(overrides)
        return args

    def encoded_texts(self):
        return [call["text"] for call in fake_comfy.calls_of("CLIPTextEncode")]

    def test_off_by_default_keeps_korean(self):
        self.node.generate(**self.args())
        self.assertEqual(self.encoded_texts(), ["걷는 고양이", "흐릿함"])

    def test_translates_before_encoding(self):
        os.environ["DEEPL_API_KEY"] = "k:fx"
        self.patch_http({"translations": [{"text": "a walking cat"}]})
        self.node.generate(**self.args(translate_prompt="deepl"))
        self.assertEqual(self.encoded_texts(), ["a walking cat", "a walking cat"])

    def test_english_negative_is_not_sent_to_api(self):
        os.environ["DEEPL_API_KEY"] = "k:fx"
        recorder = self.patch_http({"translations": [{"text": "a walking cat"}]})
        self.node.generate(**self.args(translate_prompt="deepl", negative_prompt="blurry"))
        self.assertEqual(len(recorder.requests), 1)  # 한글이 있는 쪽만 번역
        self.assertEqual(self.encoded_texts(), ["a walking cat", "blurry"])

    def test_glossary_reaches_the_translator(self):
        os.environ["DEEPL_API_KEY"] = "k:fx"
        recorder = self.patch_http({"translations": [{"text": "xqz0xqz walks"}]})
        self.node.generate(**self.args(prompt="야화전 걷는다", negative_prompt="",
                                       translate_prompt="deepl",
                                       translate_glossary="야화전=Yahwajeon"))
        self.assertIn("XQZ0XQZ", recorder.last_body())
        self.assertEqual(self.encoded_texts()[0], "Yahwajeon walks")

    def test_option_list_has_off_and_no_none(self):
        options = YahwaImageToVideo.INPUT_TYPES()["optional"]["translate_prompt"][0]
        self.assertEqual(options[0], "off")
        self.assertIn("auto", options)
        self.assertNotIn("none", options)  # off 와 중복이라 뺀다


if __name__ == "__main__":
    unittest.main(verbosity=2)
