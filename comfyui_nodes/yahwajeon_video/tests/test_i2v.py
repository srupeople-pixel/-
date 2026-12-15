"""Image to Video 노드 테스트 — 가짜 ComfyUI 위에서 실행 경로를 검증한다.

실행: python3 comfyui_nodes/yahwajeon_video/tests/test_i2v.py
"""

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import fake_comfy  # noqa: E402
from yahwajeon_video.nodes_i2v import TEXT_TO_VIDEO, YahwaImageToVideo  # noqa: E402

IMAGE = np.zeros((1, 64, 48, 3), dtype=np.float32)
LAST = np.ones((1, 64, 48, 3), dtype=np.float32)


def base_args(**overrides):
    args = dict(
        unet_name="wan2.1_i2v_14B.safetensors", weight_dtype="default",
        clip_name="umt5_xxl.safetensors", clip_type="wan",
        vae_name="wan_2.1_vae.safetensors",
        prompt="고양이가 걷는다", negative_prompt="흐릿함",
        width=0, height=0, duration=2.0, fps=16.0, snap_length_4n1=True,
        noise_seed=1234, steps=20, cfg=6.0, sampler_name="euler",
        scheduler="normal", denoise=1.0, i2v_method="auto",
        first_frame=IMAGE, clip_vision_name="clip_vision_h.safetensors",
    )
    args.update(overrides)
    return args


class I2VTestCase(unittest.TestCase):
    def setUp(self):
        self.mappings = fake_comfy.install()
        self.addCleanup(fake_comfy.uninstall)
        self.node = YahwaImageToVideo()

    def run_node(self, **overrides):
        return self.node.generate(**base_args(**overrides))

    def only_call(self, name):
        calls = fake_comfy.calls_of(name)
        self.assertEqual(len(calls), 1, "%s 호출 횟수: %d" % (name, len(calls)))
        return calls[0]


class TestInputTypes(I2VTestCase):
    def test_dropdowns_come_from_model_folders(self):
        spec = YahwaImageToVideo.INPUT_TYPES()
        required, optional = spec["required"], spec["optional"]

        # 모델 이름이 하드코딩돼 있지 않고 폴더에서 읽혀야 한다
        self.assertIn("wan2.1_i2v_14B.safetensors", required["unet_name"][0])
        self.assertIn("legacy_unet.safetensors", required["unet_name"][0])  # unet 폴더도 합침
        self.assertIn("umt5_xxl.safetensors", required["clip_name"][0])
        self.assertIn("wan_2.1_vae.safetensors", required["vae_name"][0])
        self.assertEqual(optional["lora_name"][0][0], "none")
        self.assertIn("speedup_lora.safetensors", optional["lora_name"][0])
        self.assertIn("clip_vision_h.safetensors", optional["clip_vision_name"][0])

    def test_clip_types_and_samplers_from_runtime(self):
        required = YahwaImageToVideo.INPUT_TYPES()["required"]
        self.assertEqual(set(required["clip_type"][0]),
                         {"stable_diffusion", "wan", "hunyuan_video", "ltxv", "cosmos"})
        self.assertIn("uni_pc", required["sampler_name"][0])
        self.assertIn("karras", required["scheduler"][0])

    def test_method_list_only_shows_installed(self):
        methods = YahwaImageToVideo.INPUT_TYPES()["required"]["i2v_method"][0]
        self.assertEqual(methods[0], "auto")
        self.assertIn("WanImageToVideo", methods)
        self.assertIn(TEXT_TO_VIDEO, methods)
        self.assertNotIn("WanAnimateToVideo", methods)  # 가짜 ComfyUI 에 없음

    def test_method_list_adapts_to_install(self):
        fake_comfy.install(exclude=("WanImageToVideo", "WanFirstLastFrameToVideo"))
        methods = YahwaImageToVideo.INPUT_TYPES()["required"]["i2v_method"][0]
        self.assertNotIn("WanImageToVideo", methods)
        self.assertIn("HunyuanImageToVideo", methods)

    def test_survives_empty_model_folders(self):
        import folder_paths

        folder_paths.get_filename_list = lambda key: []
        required = YahwaImageToVideo.INPUT_TYPES()["required"]
        self.assertEqual(len(required["unet_name"][0]), 1)  # 안내 문구 하나


class TestLengthAndSize(I2VTestCase):
    def test_length_snaps_to_4n_plus_1(self):
        self.assertEqual(YahwaImageToVideo._resolve_length(5.0, 16.0, True), 81)
        self.assertEqual(YahwaImageToVideo._resolve_length(5.0, 16.0, False), 80)
        self.assertEqual(YahwaImageToVideo._resolve_length(1.0, 24.0, True), 25)
        self.assertEqual(YahwaImageToVideo._resolve_length(0.1, 1.0, True), 1)

    def test_size_falls_back_to_first_frame(self):
        self.assertEqual(YahwaImageToVideo._resolve_size(0, 0, IMAGE), (48, 64))
        self.assertEqual(YahwaImageToVideo._resolve_size(320, 0, IMAGE), (320, 64))
        self.assertEqual(YahwaImageToVideo._resolve_size(320, 192, None), (320, 192))

    def test_size_without_image_is_a_clear_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            YahwaImageToVideo._resolve_size(0, 0, None)
        self.assertIn("first_frame", str(ctx.exception))

    def test_length_reaches_the_i2v_node(self):
        self.run_node(duration=2.0, fps=16.0)
        self.assertEqual(self.only_call("WanImageToVideo")["length"], 33)
        self.assertEqual(self.only_call("WanImageToVideo")["width"], 48)
        self.assertEqual(self.only_call("WanImageToVideo")["height"], 64)


class TestPipeline(I2VTestCase):
    def test_wan_image_to_video_end_to_end(self):
        video, frames, latent = self.run_node()

        self.assertIsNone(video)  # 가짜 환경엔 VIDEO API 가 없다 → None 으로 안전하게
        self.assertEqual(frames, "IMAGE:decoded")
        self.assertEqual(latent, "LATENT:sampled")

        self.assertEqual(self.only_call("UNETLoader")["unet_name"], "wan2.1_i2v_14B.safetensors")
        self.assertEqual(self.only_call("VAELoader")["vae_name"], "wan_2.1_vae.safetensors")
        self.assertEqual(self.only_call("CLIPLoader")["type"], "wan")

        i2v = self.only_call("WanImageToVideo")
        self.assertIs(i2v["start_image"], IMAGE)
        self.assertEqual(i2v["clip_vision_output"], "VISION_OUT")
        self.assertEqual(i2v["batch_size"], 1)

        sampler = self.only_call("KSampler")
        self.assertEqual(sampler["positive"], "COND:wan_pos")
        self.assertEqual(sampler["negative"], "COND:wan_neg")
        self.assertEqual(sampler["latent_image"], "LATENT:wan")
        self.assertEqual(sampler["seed"], 1234)
        self.assertEqual(sampler["model"], "UNETLoader:MODEL")
        self.assertNotIn("noise_seed", sampler)  # 노드가 선언한 입력만 넘어간다

        decode = self.only_call("VAEDecode")
        self.assertEqual(decode["samples"], "LATENT:sampled")

    def test_prompts_are_encoded_separately(self):
        self.run_node()
        texts = [call["text"] for call in fake_comfy.calls_of("CLIPTextEncode")]
        self.assertEqual(texts, ["고양이가 걷는다", "흐릿함"])

    def test_auto_picks_first_last_frame_node(self):
        self.run_node(last_frame=LAST)
        self.assertFalse(fake_comfy.called("WanImageToVideo"))
        call = self.only_call("WanFirstLastFrameToVideo")
        self.assertIs(call["start_image"], IMAGE)
        self.assertIs(call["end_image"], LAST)
        self.assertEqual(call["clip_vision_start_image"], "VISION_OUT")
        self.assertEqual(call["clip_vision_end_image"], "VISION_OUT")

    def test_auto_skips_first_last_node_without_last_frame(self):
        self.run_node(last_frame=None)
        self.assertTrue(fake_comfy.called("WanImageToVideo"))
        self.assertFalse(fake_comfy.called("WanFirstLastFrameToVideo"))

    def test_hunyuan_single_conditioning_keeps_negative(self):
        self.run_node(clip_type="hunyuan_video")
        call = self.only_call("HunyuanImageToVideo")
        self.assertEqual(call["guidance_type"], "v1")  # 기본값 자동 주입
        self.assertNotIn("negative", call)

        sampler = self.only_call("KSampler")
        self.assertEqual(sampler["positive"], "COND:hunyuan")
        self.assertEqual(sampler["negative"], "COND:흐릿함")  # 텍스트 네거티브 유지
        self.assertEqual(sampler["latent_image"], "LATENT:hunyuan")

    def test_cosmos_latent_only_keeps_both_conditionings(self):
        self.run_node(clip_type="cosmos")
        self.only_call("CosmosImageToVideoLatent")
        sampler = self.only_call("KSampler")
        self.assertEqual(sampler["positive"], "COND:고양이가 걷는다")
        self.assertEqual(sampler["negative"], "COND:흐릿함")
        self.assertEqual(sampler["latent_image"], "LATENT:cosmos")

    def test_svd_gets_its_own_input_names(self):
        self.run_node(i2v_method="SVD_img2vid_Conditioning")
        call = self.only_call("SVD_img2vid_Conditioning")
        self.assertIs(call["init_image"], IMAGE)              # start_image 가 아니라 init_image
        self.assertEqual(call["video_frames"], 33)            # length 가 아니라 video_frames
        self.assertEqual(call["clip_vision"], "CLIPVisionLoader:CLIP_VISION")  # 모델 자체
        self.assertEqual(call["fps"], 16)
        self.assertEqual(call["motion_bucket_id"], 1)         # 기본값 자동 주입

    def test_text_to_video_uses_empty_latent(self):
        self.run_node(first_frame=None, width=640, height=384)
        self.assertFalse(fake_comfy.called("WanImageToVideo"))
        call = self.only_call("EmptyHunyuanLatentVideo")
        self.assertEqual((call["width"], call["height"], call["length"]), (640, 384, 33))
        self.assertEqual(self.only_call("KSampler")["latent_image"], "LATENT:empty")

    def test_no_image_falls_back_even_when_method_selected(self):
        self.run_node(first_frame=None, width=640, height=384, i2v_method="WanImageToVideo")
        self.assertFalse(fake_comfy.called("WanImageToVideo"))
        self.assertTrue(fake_comfy.called("EmptyHunyuanLatentVideo"))


class TestOptionalParts(I2VTestCase):
    def test_lora_skipped_by_default(self):
        self.run_node()
        self.assertFalse(fake_comfy.called("LoraLoader"))

    def test_lora_applied_and_model_replaced(self):
        self.run_node(lora_name="speedup_lora.safetensors", lora_strength=0.8)
        call = self.only_call("LoraLoader")
        self.assertEqual(call["strength_model"], 0.8)
        self.assertEqual(call["strength_clip"], 0.8)
        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:lora")

    def test_zero_strength_lora_is_skipped(self):
        self.run_node(lora_name="speedup_lora.safetensors", lora_strength=0.0)
        self.assertFalse(fake_comfy.called("LoraLoader"))

    def test_dual_clip_loader_when_second_encoder_given(self):
        self.run_node(clip_name2="llava_llama3.safetensors", clip_type="hunyuan_video")
        self.assertFalse(fake_comfy.called("CLIPLoader"))
        call = self.only_call("DualCLIPLoader")
        self.assertEqual(call["clip_name1"], "umt5_xxl.safetensors")
        self.assertEqual(call["clip_name2"], "llava_llama3.safetensors")

    def test_clip_vision_model_loaded_once_for_both_frames(self):
        self.run_node(last_frame=LAST)
        self.assertEqual(len(fake_comfy.calls_of("CLIPVisionLoader")), 1)
        encodes = fake_comfy.calls_of("CLIPVisionEncode")
        self.assertEqual([call["image"] is IMAGE for call in encodes], [True, False])

    def test_clip_vision_skipped_when_none(self):
        self.run_node(clip_vision_name="none")
        self.assertFalse(fake_comfy.called("CLIPVisionLoader"))
        self.assertNotIn("clip_vision_output", self.only_call("WanImageToVideo"))

    def test_override_wins_over_dropdown(self):
        self.run_node(i2v_method="WanImageToVideo",
                      i2v_method_override="CosmosImageToVideoLatent")
        self.assertFalse(fake_comfy.called("WanImageToVideo"))
        self.assertTrue(fake_comfy.called("CosmosImageToVideoLatent"))


class TestErrors(I2VTestCase):
    def test_unknown_node_name_is_explained(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(i2v_method_override="NotARealNode")
        self.assertIn("NotARealNode", str(ctx.exception))

    def test_missing_builtin_is_explained(self):
        fake_comfy.install(exclude=("UNETLoader",))
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node()
        self.assertIn("UNETLoader", str(ctx.exception))

    def test_unfillable_required_input_is_reported(self):
        mappings = fake_comfy.install()
        mappings["WanImageToVideo"].INPUT_TYPES = classmethod(lambda cls: {
            "required": {"positive": ("*",), "mystery_input": ("*",)}, "optional": {}})
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(i2v_method="WanImageToVideo")
        self.assertIn("mystery_input", str(ctx.exception))

    def test_i2v_node_without_latent_is_reported(self):
        mappings = fake_comfy.install()
        mappings["WanImageToVideo"].RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(i2v_method="WanImageToVideo")
        self.assertIn("LATENT", str(ctx.exception))

    def test_no_empty_latent_node_is_reported(self):
        fake_comfy.install(exclude=("EmptyHunyuanLatentVideo",))
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(first_frame=None, width=640, height=384)
        self.assertIn("latent", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
