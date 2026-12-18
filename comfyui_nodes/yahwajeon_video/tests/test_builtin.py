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
