"""빌트인 노드 호출/출력 해석 테스트.

ComfyUI 는 버전마다 노드 반환값 모양이 다르다. V3 스키마 노드는 RETURN_TYPES 가
없거나 NodeOutput 객체를 돌려주기도 하는데, 그래도 출력을 찾아낼 수 있어야 한다.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import fake_comfy  # noqa: E402
from yahwajeon_video import builtin  # noqa: E402

LATENT = {"samples": "tensor"}
POSITIVE = [["cond_tensor", {"pooled_output": 1}]]
NEGATIVE = [["neg_tensor", {}]]


class NodeOutput:
    """comfy_api V3 의 NodeOutput 을 흉내 낸다."""

    def __init__(self, *values):
        self.result = tuple(values)


class TestNormalizeResult(unittest.TestCase):
    def test_plain_tuple(self):
        self.assertEqual(builtin.normalize_result(("a", "b")), ("a", "b"))

    def test_single_value_is_wrapped(self):
        self.assertEqual(builtin.normalize_result(LATENT), (LATENT,))

    def test_list_becomes_tuple(self):
        self.assertEqual(builtin.normalize_result(["a"]), ("a",))

    def test_ui_only_dict(self):
        self.assertEqual(builtin.normalize_result({"ui": {"images": []}}), ())

    def test_output_node_dict(self):
        self.assertEqual(builtin.normalize_result({"ui": {}, "result": ("a",)}), ("a",))

    def test_v3_node_output_object(self):
        self.assertEqual(builtin.normalize_result(NodeOutput("a", LATENT)), ("a", LATENT))

    def test_nested_wrappers(self):
        self.assertEqual(builtin.normalize_result({"result": NodeOutput("a")}), ("a",))

    def test_conditioning_list_is_not_unwrapped(self):
        # CONDITIONING 은 리스트라서, 실수로 펼쳐 버리면 안 된다
        self.assertEqual(builtin.normalize_result((POSITIVE, LATENT)), (POSITIVE, LATENT))


class TestOutputsByType(unittest.TestCase):
    def make(self, return_types):
        attrs = {} if return_types is None else {"RETURN_TYPES": return_types}
        return type("Node", (object,), attrs)

    def test_uses_return_types(self):
        node = self.make(("CONDITIONING", "CONDITIONING", "LATENT"))
        result = (POSITIVE, NEGATIVE, LATENT)
        self.assertEqual(builtin.outputs_by_type(node, result, "LATENT"), [LATENT])
        self.assertEqual(builtin.outputs_by_type(node, result, "CONDITIONING"),
                         [POSITIVE, NEGATIVE])

    def test_falls_back_to_value_shape_without_return_types(self):
        node = self.make(None)  # V3 스키마처럼 RETURN_TYPES 가 없는 경우
        result = (POSITIVE, NEGATIVE, LATENT)
        self.assertEqual(builtin.outputs_by_type(node, result, "LATENT"), [LATENT])
        self.assertEqual(builtin.outputs_by_type(node, result, "CONDITIONING"),
                         [POSITIVE, NEGATIVE])

    def test_falls_back_when_return_types_is_empty(self):
        node = self.make(())
        self.assertEqual(builtin.outputs_by_type(node, (LATENT,), "LATENT"), [LATENT])

    def test_shape_probe_keeps_order(self):
        node = self.make(None)
        self.assertEqual(builtin.outputs_by_type(node, (LATENT, POSITIVE, NEGATIVE),
                                                 "CONDITIONING"), [POSITIVE, NEGATIVE])

    def test_positional_fallback_for_opaque_types(self):
        node = self.make(None)  # MODEL/CLIP/VAE 는 모양으로 구분할 수 없다
        result = ("model_obj", "clip_obj", "vae_obj")
        self.assertEqual(builtin.outputs_by_type(node, result, "MODEL", 0), ["model_obj"])
        self.assertEqual(builtin.outputs_by_type(node, result, "VAE", 2), ["vae_obj"])

    def test_positional_fallback_is_not_used_when_type_matches(self):
        node = self.make(("VAE", "MODEL"))
        result = ("vae_obj", "model_obj")
        self.assertEqual(builtin.outputs_by_type(node, result, "MODEL", 0), ["model_obj"])

    def test_out_of_range_fallback_is_ignored(self):
        node = self.make(None)
        self.assertEqual(builtin.outputs_by_type(node, ("only",), "VAE", 5), [])

    def test_missing_type_returns_empty(self):
        node = self.make(("MODEL",))
        self.assertEqual(builtin.outputs_by_type(node, ("model_obj",), "LATENT"), [])


class TestCallNodeNormalizes(unittest.TestCase):
    def setUp(self):
        self.mappings = fake_comfy.install()
        self.addCleanup(fake_comfy.uninstall)

    def test_v3_style_node_is_read_correctly(self):
        node = self.mappings["WanImageToVideo"]
        node.run = lambda self, **kw: NodeOutput(POSITIVE, NEGATIVE, LATENT)
        delattr(node, "RETURN_TYPES")  # V3 스키마처럼 RETURN_TYPES 도 없다고 가정
        self.addCleanup(lambda: setattr(node, "RETURN_TYPES",
                                        ("CONDITIONING", "CONDITIONING", "LATENT")))

        node_cls, out = builtin.call_node("WanImageToVideo", {
            "positive": POSITIVE, "negative": NEGATIVE, "vae": "vae_obj"})
        self.assertEqual(out, (POSITIVE, NEGATIVE, LATENT))
        self.assertEqual(builtin.outputs_by_type(node_cls, out, "LATENT"), [LATENT])


if __name__ == "__main__":
    unittest.main(verbosity=2)


class FakeTensor(object):
    """shape 만 흉내 내는 가짜 텐서."""

    def __init__(self, *shape):
        self.shape = shape


class TestCallFailureDiagnostics(unittest.TestCase):
    """빌트인 노드가 터졌을 때 '어느 노드가, 어떤 입력으로, 어디서' 를 남겨야 한다."""

    def setUp(self):
        self.mappings = fake_comfy.install()
        self.addCleanup(fake_comfy.uninstall)

    def pool(self, **extra):
        """WanImageToVideo 가 실행 단계까지 가도록 필수 입력을 채운 pool."""
        base = {"positive": POSITIVE, "negative": NEGATIVE, "vae": "vae_obj"}
        base.update(extra)
        return base

    def _boom(self, exc):
        node = self.mappings["WanImageToVideo"]

        def run(self, **kwargs):
            raise exc

        node.run = run  # install() 이 테스트마다 클래스를 새로 만들어 뒷정리 불필요
        return node

    def test_failure_names_node_purpose_and_original_error(self):
        self._boom(ValueError("too many values to unpack (expected 4)"))
        with self.assertRaises(RuntimeError) as caught:
            builtin.call_node("WanImageToVideo", {
                "positive": POSITIVE, "negative": NEGATIVE, "vae": "vae_obj",
                "start_image": FakeTensor(1, 720, 1280, 3)}, "이미지 조건부(i2v)")
        message = str(caught.exception)
        self.assertIn("WanImageToVideo", message)
        self.assertIn("이미지 조건부(i2v)", message)
        self.assertIn("ValueError", message)
        self.assertIn("too many values to unpack (expected 4)", message)

    def test_failure_reports_where_it_was_raised(self):
        self._boom(ValueError("boom"))
        with self.assertRaises(RuntimeError) as caught:
            builtin.call_node("WanImageToVideo", self.pool())
        self.assertIn("위치: test_builtin.py:", str(caught.exception))

    def test_failure_lists_inputs_with_tensor_shapes(self):
        self._boom(RuntimeError("bad"))
        with self.assertRaises(RuntimeError) as caught:
            builtin.call_node("WanImageToVideo", self.pool(
                start_image=FakeTensor(1, 720, 1280, 3), length=81))
        message = str(caught.exception)
        self.assertIn("start_image=FakeTensor(1, 720, 1280, 3)", message)
        self.assertIn("length=81", message)

    def test_shape_errors_get_a_model_mismatch_hint(self):
        self._boom(ValueError("too many values to unpack (expected 4)"))
        with self.assertRaises(RuntimeError) as caught:
            builtin.call_node("WanImageToVideo", self.pool())
        self.assertIn("i2v_method_override", str(caught.exception))

    def test_unrelated_errors_get_no_hint(self):
        self._boom(RuntimeError("파일을 열 수 없습니다"))
        with self.assertRaises(RuntimeError) as caught:
            builtin.call_node("WanImageToVideo", self.pool())
        self.assertNotIn("힌트", str(caught.exception))

    def test_cancel_and_oom_are_not_swallowed(self):
        for class_name in ("InterruptProcessingException", "OutOfMemoryError"):
            exc_type = type(class_name, (Exception,), {})
            self._boom(exc_type("stop"))
            with self.assertRaises(exc_type):
                builtin.call_node("WanImageToVideo", self.pool())

    def test_latent_inputs_are_summarized_with_shape(self):
        self.assertEqual(builtin.describe_value({"samples": FakeTensor(1, 16, 21, 60, 104)}),
                         "LATENT(1, 16, 21, 60, 104)")
        self.assertEqual(builtin.describe_value(None), "None")
        self.assertEqual(builtin.describe_value([1, 2, 3]), "list[3]")


class TestDiscoverI2VNodes(unittest.TestCase):
    """이름을 모르는 i2v 노드도 모양으로 찾아내야 한다 (MiniMax 등 새 아키텍처)."""

    def setUp(self):
        self.mappings = fake_comfy.install()
        self.addCleanup(fake_comfy.uninstall)

    def add(self, name, required, optional=None, return_types=("LATENT",)):
        node = type(name, (object,), {
            "INPUT_TYPES": classmethod(lambda cls, r=required, o=optional: {
                "required": dict(r), "optional": dict(o or {})}),
            "RETURN_TYPES": tuple(return_types),
            "FUNCTION": "run",
            "run": lambda self, **kw: tuple("x" for _ in return_types),
        })
        self.mappings[name] = node
        return node

    def test_unknown_image_plus_vae_node_is_found(self):
        self.add("MiniMaxH3ImageToVideo",
                 {"positive": fake_comfy.ANY, "negative": fake_comfy.ANY,
                  "vae": fake_comfy.ANY, "start_image": fake_comfy.ANY},
                 return_types=("CONDITIONING", "CONDITIONING", "LATENT"))
        self.assertIn("MiniMaxH3ImageToVideo", builtin.discover_i2v_nodes())

    def test_known_nodes_are_excluded(self):
        found = builtin.discover_i2v_nodes(("WanImageToVideo", "LTXVImgToVideo"))
        self.assertNotIn("WanImageToVideo", found)
        self.assertNotIn("LTXVImgToVideo", found)

    def test_vae_encode_shaped_nodes_are_not_i2v(self):
        self.add("VAEEncode", {"pixels": fake_comfy.ANY, "vae": fake_comfy.ANY})
        self.assertNotIn("VAEEncode", builtin.discover_i2v_nodes())

    def test_nodes_without_vae_are_not_i2v(self):
        self.add("ImageScale", {"image": fake_comfy.ANY, "width": fake_comfy.INT, "height": fake_comfy.INT},
                 return_types=("IMAGE",))
        self.assertNotIn("ImageScale", builtin.discover_i2v_nodes())

    def test_v3_node_without_return_types_is_found_by_conditioning_inputs(self):
        node = self.add("NewArchImageToVideo",
                        {"positive": fake_comfy.ANY, "negative": fake_comfy.ANY,
                         "vae": fake_comfy.ANY, "image": fake_comfy.ANY})
        delattr(node, "RETURN_TYPES")
        self.assertIn("NewArchImageToVideo", builtin.discover_i2v_nodes())

    def test_broken_input_types_do_not_crash_discovery(self):
        def explode(cls):
            raise RuntimeError("이 노드는 INPUT_TYPES 가 깨졌다")

        self.mappings["BrokenNode"] = type("BrokenNode", (object,), {
            "INPUT_TYPES": classmethod(explode), "RETURN_TYPES": ("LATENT",)})
        self.assertNotIn("BrokenNode", builtin.discover_i2v_nodes())


class TestWrongFileTypeHints(unittest.TestCase):
    """엉뚱한 폴더에 든 파일을 골랐을 때 무엇을 어디로 옮기라고 알려줘야 한다."""

    def setUp(self):
        self.mappings = fake_comfy.install()
        self.addCleanup(fake_comfy.uninstall)

    def test_lora_selected_as_vae(self):
        # 실제 버그: LoRA 인 DWD_Ultraframe.safetensors 가 models\vae 에 있어서
        # vae_name 드롭다운에 떴고, 불러오다 "VAE is invalid: None" 로 터졌다
        node = self.mappings["VAELoader"]

        def run(self, **kwargs):
            raise RuntimeError("ERROR: VAE is invalid: None\n\n"
                               "If the VAE is from a checkpoint loader node ...")

        node.run = run
        with self.assertRaises(RuntimeError) as caught:
            builtin.call_node("VAELoader", {"vae_name": "DWD_Ultraframe.safetensors"},
                              "VAE 로드")
        message = str(caught.exception)
        self.assertIn("DWD_Ultraframe.safetensors", message)
        self.assertIn("VAE 가 아닙니다", message)
        self.assertIn("models\\loras", message)
        self.assertNotIn("모양(shape) 오류", message)  # 엉뚱한 힌트가 붙으면 안 된다

    def test_wrong_file_as_text_encoder(self):
        self.assertIn("텍스트 인코더 가 아닙니다",
                      builtin._mismatch_hint("ERROR: clip input is invalid: None"))

    def test_unrecognised_model_file(self):
        hint = builtin._mismatch_hint("ERROR: Could not detect model type of: foo.safetensors")
        self.assertIn("알아보지 못했습니다", hint)

    def test_only_one_hint_is_attached(self):
        # "VAE is invalid" 와 "size" 가 같이 있어도 VAE 힌트 하나만
        hint = builtin._mismatch_hint("ERROR: VAE is invalid: None (size mismatch)")
        self.assertIn("VAE 가 아닙니다", hint)
        self.assertNotIn("모양(shape) 오류", hint)

    def test_plain_errors_get_no_hint(self):
        self.assertEqual(builtin._mismatch_hint("파일을 찾을 수 없습니다"), "")
