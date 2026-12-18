"""Image to Video 노드 테스트 — 가짜 ComfyUI 위에서 실행 경로를 검증한다.

실행: python3 comfyui_nodes/yahwajeon_video/tests/test_i2v.py
"""

import os
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import fake_comfy  # noqa: E402
from yahwajeon_video import builtin  # noqa: E402
from yahwajeon_video.nodes_i2v import (  # noqa: E402
    SOURCE_CHECKPOINT, SOURCE_CHECKPOINT_SVD, SOURCE_DIFFUSION,
    SOURCE_MINIMAX_H3, TARGET_FIRST_FRAME, TARGET_REFERENCE, TEXT_TO_VIDEO,
    YahwaImageToVideo, _empty_marker,
)

IMAGE = np.zeros((1, 64, 48, 3), dtype=np.float32)
LAST = np.ones((1, 64, 48, 3), dtype=np.float32)


def base_args(**overrides):
    args = dict(
        model_source=SOURCE_DIFFUSION, unet_name="wan2.1_i2v_14B.safetensors", weight_dtype="default",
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
        video, frames, latent, generated, audio = self.run_node()

        self.assertIsNone(video)  # 가짜 환경엔 VIDEO API 가 없다 → None 으로 안전하게
        self.assertEqual(frames, "IMAGE:decoded")
        self.assertEqual(latent, "LATENT:sampled")
        self.assertEqual(generated, "IMAGE:decoded")  # 그림 단계를 안 쓰면 프레임 그대로
        self.assertIsNone(audio)  # WAN 은 오디오를 만들지 않는다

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


class TestAutoFeasibility(I2VTestCase):
    """auto 는 '실행 가능한' 노드만 골라야 한다."""

    def test_stable_diffusion_clip_type_does_not_force_svd(self):
        # 실제 버그: clip_type 기본값(stable_diffusion) 때문에 SVD 가 뽑혀
        # clip_vision 이 없다고 실행이 터졌다
        self.run_node(clip_type="stable_diffusion", clip_vision_name="none")
        self.assertFalse(fake_comfy.called("SVD_img2vid_Conditioning"))
        self.assertTrue(fake_comfy.called("WanImageToVideo"))

    def test_svd_is_chosen_when_clip_vision_is_available(self):
        fake_comfy.install(exclude=("WanImageToVideo", "WanFirstLastFrameToVideo",
                                    "LTXVImgToVideo", "HunyuanImageToVideo",
                                    "CosmosImageToVideoLatent"))
        self.run_node(clip_vision_name="clip_vision_h.safetensors")
        self.assertTrue(fake_comfy.called("SVD_img2vid_Conditioning"))

    def test_unsatisfiable_candidates_are_skipped(self):
        # SVD 만 설치돼 있는데 clip_vision 이 없으면 고를 수 있는 게 없다
        fake_comfy.install(exclude=("WanImageToVideo", "WanFirstLastFrameToVideo",
                                    "LTXVImgToVideo", "HunyuanImageToVideo",
                                    "CosmosImageToVideoLatent"))
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(clip_vision_name="none")
        message = str(ctx.exception)

        self.assertIn("SVD_img2vid_Conditioning", message)
        self.assertIn("clip_vision", message)      # 무엇이 없는지
        self.assertIn("i2v_method_override", message)  # 어떻게 하라는지
        self.assertFalse(fake_comfy.called("SVD_img2vid_Conditioning"))

    def test_explicit_choice_is_still_honoured(self):
        # 직접 고르면 실행 가능 여부와 무관하게 그대로 시도한다 (에러는 그 노드가 낸다)
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(i2v_method="SVD_img2vid_Conditioning", clip_vision_name="none")
        self.assertIn("clip_vision", str(ctx.exception))

    def test_hint_order_still_wins_among_runnable(self):
        self.run_node(clip_type="ltxv")
        self.assertTrue(fake_comfy.called("LTXVImgToVideo"))
        self.assertFalse(fake_comfy.called("WanImageToVideo"))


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


class TestEmptyFolderGuard(I2VTestCase):
    """모델 폴더가 비었을 때 자리표시자가 파일명으로 넘어가면 안 된다."""

    def empty_folders(self):
        import folder_paths

        folder_paths.get_filename_list = lambda key: []

    def test_empty_text_encoder_is_explained_not_passed_through(self):
        marker = _empty_marker("text_encoders")
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(clip_name=marker)
        message = str(ctx.exception)

        self.assertIn("clip_name", message)
        self.assertIn("text_encoders", message)
        self.assertIn(SOURCE_CHECKPOINT, message)  # 대안도 알려 준다
        # CLIPLoader 까지 가지 않아야 한다 (ComfyUI 의 FileNotFoundError 방지)
        self.assertFalse(fake_comfy.called("CLIPLoader"))

    def test_empty_unet_is_explained(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(unet_name=_empty_marker("diffusion_models"))
        self.assertIn("diffusion_models", str(ctx.exception))
        self.assertFalse(fake_comfy.called("UNETLoader"))

    def test_empty_vae_is_explained(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(vae_name=_empty_marker("vae"))
        self.assertIn("vae_name", str(ctx.exception))
        self.assertFalse(fake_comfy.called("VAELoader"))

    def test_checkpoint_mode_ignores_empty_unet_and_clip(self):
        # 통합 체크포인트를 쓰면 비어 있는 분리형 칸은 아예 안 본다
        self.run_node(model_source=SOURCE_CHECKPOINT,
                      ckpt_name="ltx-2.5-merge.safetensors",
                      unet_name=_empty_marker("diffusion_models"),
                      clip_name=_empty_marker("text_encoders"),
                      vae_name=_empty_marker("vae"))
        self.assertTrue(fake_comfy.called("CheckpointLoaderSimple"))
        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:ckpt")

    def test_markers_appear_in_dropdowns_when_folders_empty(self):
        self.empty_folders()
        required = YahwaImageToVideo.INPUT_TYPES()["required"]
        self.assertEqual(required["unet_name"][0], [_empty_marker("diffusion_models")])
        self.assertEqual(required["clip_name"][0], [_empty_marker("text_encoders")])
        self.assertEqual(required["vae_name"][0], [_empty_marker("vae")])


class TestSocketInputs(I2VTestCase):
    """연결된 MODEL/CLIP/VAE 소켓이 드롭다운보다 우선한다."""

    def test_sockets_are_declared(self):
        optional = YahwaImageToVideo.INPUT_TYPES()["optional"]
        for name, expected in (("model", "MODEL"), ("clip", "CLIP"),
                               ("vae", "VAE"), ("clip_vision", "CLIP_VISION")):
            self.assertEqual(optional[name][0], expected, name)

    def test_connected_vae_skips_loader(self):
        self.run_node(vae="VAE:external")
        self.assertFalse(fake_comfy.called("VAELoader"))
        self.assertEqual(self.only_call("VAEDecode")["vae"], "VAE:external")
        self.assertEqual(self.only_call("WanImageToVideo")["vae"], "VAE:external")

    def test_connected_model_and_clip_skip_loaders(self):
        self.run_node(model="MODEL:external", clip="CLIP:external")
        self.assertFalse(fake_comfy.called("UNETLoader"))
        self.assertFalse(fake_comfy.called("CLIPLoader"))
        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:external")
        self.assertEqual(fake_comfy.calls_of("CLIPTextEncode")[0]["clip"], "CLIP:external")

    def test_sockets_bypass_empty_folder_guard(self):
        # 전부 연결했으면 드롭다운이 비어 있어도 실행된다
        self.run_node(model="MODEL:external", clip="CLIP:external", vae="VAE:external",
                      unet_name=_empty_marker("diffusion_models"),
                      clip_name=_empty_marker("text_encoders"),
                      vae_name=_empty_marker("vae"))
        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:external")

    def test_partial_sockets_still_load_the_rest(self):
        self.run_node(vae="VAE:external")
        self.assertTrue(fake_comfy.called("UNETLoader"))
        self.assertTrue(fake_comfy.called("CLIPLoader"))

    def test_connected_clip_vision_wins(self):
        self.run_node(clip_vision="CLIP_VISION:external",
                      clip_vision_name="clip_vision_h.safetensors")
        self.assertFalse(fake_comfy.called("CLIPVisionLoader"))
        self.assertEqual(self.only_call("CLIPVisionEncode")["clip_vision"],
                         "CLIP_VISION:external")

    def test_sockets_override_checkpoint(self):
        self.run_node(model_source=SOURCE_CHECKPOINT, ckpt_name="ltx-2.5-merge.safetensors",
                      model="MODEL:external", clip="CLIP:external", vae="VAE:external")
        self.assertFalse(fake_comfy.called("CheckpointLoaderSimple"))
        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:external")

    def test_checkpoint_fills_only_the_gaps(self):
        self.run_node(model_source=SOURCE_CHECKPOINT, ckpt_name="ltx-2.5-merge.safetensors",
                      vae="VAE:external")
        self.assertTrue(fake_comfy.called("CheckpointLoaderSimple"))
        self.assertEqual(self.only_call("VAEDecode")["vae"], "VAE:external")
        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:ckpt")

    def test_lora_applies_to_connected_model(self):
        self.run_node(model="MODEL:external", clip="CLIP:external",
                      lora_name="speedup_lora.safetensors")
        self.assertEqual(self.only_call("LoraLoader")["model"], "MODEL:external")


class TestCheckpointSource(I2VTestCase):
    def test_checkpoint_list_is_offered(self):
        optional = YahwaImageToVideo.INPUT_TYPES()["optional"]
        self.assertEqual(optional["ckpt_name"][0][0], "none")
        self.assertIn("ltx-2.5-merge.safetensors", optional["ckpt_name"][0])

        required = YahwaImageToVideo.INPUT_TYPES()["required"]
        self.assertEqual(required["model_source"][0][0], SOURCE_DIFFUSION)
        self.assertIn(SOURCE_CHECKPOINT, required["model_source"][0])

    def test_checkpoint_supplies_model_clip_vae(self):
        self.run_node(model_source=SOURCE_CHECKPOINT,
                      ckpt_name="ltx-2.5-merge.safetensors")

        self.assertEqual(self.only_call("CheckpointLoaderSimple")["ckpt_name"],
                         "ltx-2.5-merge.safetensors")
        # 분리형 로더는 하나도 불리면 안 된다
        self.assertFalse(fake_comfy.called("UNETLoader"))
        self.assertFalse(fake_comfy.called("CLIPLoader"))
        self.assertFalse(fake_comfy.called("VAELoader"))

        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:ckpt")
        self.assertEqual(self.only_call("VAEDecode")["vae"], "VAE:ckpt")
        # 체크포인트 내장 CLIP 으로 프롬프트가 인코딩된다
        self.assertEqual(fake_comfy.calls_of("CLIPTextEncode")[0]["clip"], "CLIP:ckpt")

    def test_checkpoint_without_name_is_explained(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(model_source=SOURCE_CHECKPOINT, ckpt_name="none")
        self.assertIn("ckpt_name", str(ctx.exception))

    def test_override_vae_uses_dropdown(self):
        self.run_node(model_source=SOURCE_CHECKPOINT,
                      ckpt_name="ltx-2.5-merge.safetensors", override_vae=True)
        self.assertTrue(fake_comfy.called("VAELoader"))
        self.assertEqual(self.only_call("VAEDecode")["vae"], "VAELoader:VAE")

    def test_override_clip_uses_dropdown(self):
        self.run_node(model_source=SOURCE_CHECKPOINT,
                      ckpt_name="ltx-2.5-merge.safetensors", override_clip=True)
        self.assertTrue(fake_comfy.called("CLIPLoader"))
        self.assertEqual(fake_comfy.calls_of("CLIPTextEncode")[0]["clip"], "CLIPLoader:CLIP")

    def test_lora_still_applies_on_checkpoint(self):
        self.run_node(model_source=SOURCE_CHECKPOINT,
                      ckpt_name="ltx-2.5-merge.safetensors",
                      lora_name="speedup_lora.safetensors", lora_strength=0.7)
        self.assertEqual(self.only_call("LoraLoader")["model"], "MODEL:ckpt")
        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:lora")


class TestSvdCheckpoint(I2VTestCase):
    def svd(self, **overrides):
        return self.run_node(model_source=SOURCE_CHECKPOINT_SVD,
                             ckpt_name="svd_xt.safetensors",
                             clip_vision_name="none", **overrides)

    def test_svd_checkpoint_drives_svd_node(self):
        self.svd()
        self.only_call("ImageOnlyCheckpointLoader")
        # 텍스트 인코더가 없으니 프롬프트 인코딩을 시도하지 않는다
        self.assertFalse(fake_comfy.called("CLIPTextEncode"))
        self.assertFalse(fake_comfy.called("CLIPLoader"))

        call = self.only_call("SVD_img2vid_Conditioning")
        self.assertEqual(call["clip_vision"], "CLIP_VISION:svd")  # 체크포인트 내장
        self.assertIs(call["init_image"], IMAGE)

        sampler = self.only_call("KSampler")
        self.assertEqual(sampler["model"], "MODEL:svd")
        self.assertEqual(sampler["positive"], "COND:svd_pos")
        self.assertEqual(sampler["negative"], "COND:svd_neg")

    def test_auto_picks_svd_even_with_wan_clip_type(self):
        self.svd(clip_type="wan")
        self.assertTrue(fake_comfy.called("SVD_img2vid_Conditioning"))
        self.assertFalse(fake_comfy.called("WanImageToVideo"))

    def test_lora_falls_back_to_model_only(self):
        self.svd(lora_name="speedup_lora.safetensors", lora_strength=0.5)
        self.assertFalse(fake_comfy.called("LoraLoader"))
        call = self.only_call("LoraLoaderModelOnly")
        self.assertEqual(call["strength_model"], 0.5)
        self.assertEqual(self.only_call("KSampler")["model"], "MODEL:lora_only")

    def test_method_without_conditioning_is_explained(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.svd(i2v_method="CosmosImageToVideoLatent")
        message = str(ctx.exception)
        self.assertIn("텍스트 인코더", message)
        self.assertIn("override_clip", message)

    def test_text_to_video_without_encoder_is_explained(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.svd(first_frame=None, width=256, height=256)
        self.assertIn("override_clip", str(ctx.exception))

    def test_override_clip_rescues_other_methods(self):
        self.svd(i2v_method="CosmosImageToVideoLatent", override_clip=True)
        self.assertTrue(fake_comfy.called("CLIPLoader"))
        self.assertEqual(self.only_call("KSampler")["positive"], "COND:고양이가 걷는다")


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


ALL_KNOWN_I2V = ("WanImageToVideo", "WanFirstLastFrameToVideo", "LTXVImgToVideo",
                 "HunyuanImageToVideo", "SVD_img2vid_Conditioning",
                 "CosmosImageToVideoLatent")


class TestUnknownArchitecture(I2VTestCase):
    """이름을 모르는 i2v 노드(MiniMax 등)도 모양만 맞으면 auto 가 써야 한다."""

    def add_minimax(self, mappings):
        name = "FutureArchImageToVideo"
        mappings[name] = type(name, (object,), {
            "INPUT_TYPES": classmethod(lambda cls: {
                "required": {"positive": fake_comfy.ANY, "negative": fake_comfy.ANY,
                             "vae": fake_comfy.ANY, "width": fake_comfy.INT,
                             "height": fake_comfy.INT, "length": fake_comfy.INT},
                "optional": {"start_image": fake_comfy.ANY}}),
            "RETURN_TYPES": ("CONDITIONING", "CONDITIONING", "LATENT"),
            "FUNCTION": "run",
            "run": lambda self, **kw: (fake_comfy.CALLS.append((name, kw))
                                       or ("COND:mm_pos", "COND:mm_neg", "LATENT:mm")),
        })
        return name

    def test_auto_falls_back_to_a_discovered_node(self):
        mappings = fake_comfy.install(exclude=ALL_KNOWN_I2V)
        name = self.add_minimax(mappings)
        self.run_node()
        self.assertTrue(fake_comfy.called(name))
        self.assertEqual(self.only_call("KSampler")["latent_image"], "LATENT:mm")

    def test_dropdown_does_not_scan_every_installed_node(self):
        # 실제 버그: 드롭다운을 만들 때 전체 노드의 INPUT_TYPES() 를 호출했더니
        # ComfyUI 가 UI 를 띄울 때마다 그걸 돌려 로딩이 멈췄다
        mappings = fake_comfy.install()
        name = self.add_minimax(mappings)
        asked = []
        for node_name, node_cls in list(mappings.items()):
            original = node_cls.INPUT_TYPES

            def spy(cls, _name=node_name, _original=original):
                asked.append(_name)
                return _original()

            node_cls.INPUT_TYPES = classmethod(spy)

        methods = YahwaImageToVideo.INPUT_TYPES()["required"]["i2v_method"][0]
        self.assertNotIn(name, methods)  # 모르는 노드는 override 로 쓴다
        self.assertEqual(asked, [], "드롭다운이 남의 노드 INPUT_TYPES 를 불렀다")

    def test_known_nodes_still_win_over_discovered_ones(self):
        mappings = fake_comfy.install()
        name = self.add_minimax(mappings)
        self.run_node(clip_type="wan")
        self.assertTrue(fake_comfy.called("WanImageToVideo"))
        self.assertFalse(fake_comfy.called(name))

    def test_builtin_failure_is_reported_with_inputs_and_location(self):
        # 실제 버그: 모델과 i2v 노드가 안 맞아 빌트인 안에서 ValueError 가 났는데
        # ComfyUI 는 "자체 코드에서 버그" 라고만 해 원인을 알 수 없었다
        mappings = fake_comfy.install()

        def explode(self, **kwargs):
            raise ValueError("too many values to unpack (expected 4)")

        mappings["WanImageToVideo"].run = explode
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(clip_type="wan")
        message = str(ctx.exception)
        self.assertIn("WanImageToVideo", message)
        self.assertIn("이미지 조건부(i2v)", message)
        self.assertIn("too many values to unpack (expected 4)", message)
        self.assertIn("test_i2v.py:", message)          # 어디서 터졌는지
        self.assertIn("start_image=ndarray(1, 64, 48, 3)", message)  # 무엇을 넘겼는지
        self.assertIn("i2v_method_override", message)   # 어떻게 하라는지


def fake_model(arch, channels, dimensions):
    """latent 형식을 선언하는 가짜 ModelPatcher (ComfyUI 모델과 같은 모양)."""
    inner = type("BaseModel", (object,), {})()
    inner.diffusion_model = type(arch, (object,), {})()
    inner.latent_format = type("LatentFormat", (object,), {
        "latent_channels": channels, "latent_dimensions": dimensions})()
    patcher = type("ModelPatcher", (object,), {})()
    patcher.model = inner
    return patcher


def video_latent(channels=16, frames=21, height=63, width=84):
    return {"samples": np.zeros((1, channels, frames, height, width), dtype=np.float32)}


class TestLatentFormatMatch(I2VTestCase):
    """모델이 선언한 latent 형식과 i2v 노드가 만든 latent 를 대조해야 한다."""

    def wan_returns(self, latent):
        self.mappings["WanImageToVideo"].run = (
            lambda node_self, **kw: ("COND:wan_pos", "COND:wan_neg", latent))

    def test_image_latent_model_has_no_usable_video_i2v_node(self):
        # 실제 버그: Moody-Moss-Mix 는 4차원 latent 모델인데 WanImageToVideo 가
        # 5차원 latent 를 만들어 KSampler 안에서 unpack 오류로 터졌다
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(model=fake_model("QwenImageTransformer2DModel", 16, 2))
        message = str(ctx.exception)
        self.assertIn("QwenImageTransformer2DModel", message)
        self.assertIn("이미지 latent", message)
        self.assertIn("i2v_method_override", message)
        self.assertFalse(fake_comfy.called("WanImageToVideo"))
        self.assertFalse(fake_comfy.called("KSampler"))

    def test_mismatch_is_caught_before_sampling(self):
        self.wan_returns(video_latent())
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(model=fake_model("ImageModel", 16, 2),
                          i2v_method="WanImageToVideo")
        message = str(ctx.exception)
        self.assertIn("차원 수가 다릅니다", message)
        self.assertIn("모델은 4차원", message)
        self.assertIn("5차원", message)
        self.assertFalse(fake_comfy.called("KSampler"), "검증 전에 샘플링하면 안 된다")

    def test_channel_mismatch_does_not_block(self):
        # 실제 버그: MiniMax H3 의 영상 latent 는 24채널인데 모델은 32채널로
        # 선언돼 있다(오디오까지 합친 값). 정상인데 막아 버렸다
        self.wan_returns(video_latent(channels=24))
        self.run_node(model=fake_model("MiniMaxH3Model", 32, 3),
                      i2v_method="WanImageToVideo")
        self.assertTrue(fake_comfy.called("KSampler"))

    def test_matching_latent_goes_through(self):
        latent = video_latent()
        self.wan_returns(latent)
        self.run_node(model=fake_model("WanModel", 16, 3))
        self.assertIs(self.only_call("KSampler")["latent_image"], latent)

    def test_unknown_latent_format_does_not_block(self):
        # latent_format 을 못 읽는 모델(외부 로더 등)이면 그냥 통과시킨다
        self.wan_returns(video_latent())
        self.run_node(model="MODEL:unknown")
        self.assertTrue(fake_comfy.called("KSampler"))


class TestArchHint(I2VTestCase):
    """clip_type 추측보다 모델이 알려주는 아키텍처 이름을 먼저 믿는다."""

    def test_arch_name_beats_clip_type(self):
        self.run_node(model=fake_model("LTXVTransformer3D", 128, 3),
                      clip_type="wan")
        self.assertTrue(fake_comfy.called("LTXVImgToVideo"))
        self.assertFalse(fake_comfy.called("WanImageToVideo"))

    def test_clip_type_still_used_when_arch_is_unknown(self):
        self.run_node(clip_type="ltxv")
        self.assertTrue(fake_comfy.called("LTXVImgToVideo"))

    def test_real_svd_model_still_gets_the_svd_node(self):
        # SVD 는 프레임을 배치 차원에 쌓아 4차원 latent 를 쓴다 — 이미지 모델과
        # 같은 랭크라서, 차원만 보고 거르면 SVD 가 통째로 막힌다
        fake_comfy.install(exclude=("WanImageToVideo", "WanFirstLastFrameToVideo",
                                    "LTXVImgToVideo", "HunyuanImageToVideo",
                                    "CosmosImageToVideoLatent"))
        self.run_node(model=fake_model("VideoUNet", 4, 2),
                      clip_vision_name="clip_vision_h.safetensors")
        self.assertTrue(fake_comfy.called("SVD_img2vid_Conditioning"))

    def test_svd_node_is_not_used_for_other_image_models(self):
        # 16채널 이미지 모델에 SVD(4채널 고정) 를 붙이면 안 된다
        fake_comfy.install(exclude=("WanImageToVideo", "WanFirstLastFrameToVideo",
                                    "LTXVImgToVideo", "HunyuanImageToVideo",
                                    "CosmosImageToVideoLatent"))
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(model=fake_model("QwenImageTransformer2DModel", 16, 2),
                          clip_vision_name="clip_vision_h.safetensors")
        self.assertIn("이미지 latent", str(ctx.exception))
        self.assertFalse(fake_comfy.called("SVD_img2vid_Conditioning"))

    def test_svd_node_is_not_used_for_video_models(self):
        self.run_node(model=fake_model("WanModel", 16, 3))
        self.assertFalse(fake_comfy.called("SVD_img2vid_Conditioning"))


def fake_vae(channels, dimensions, downscale=8):
    vae = type("VAE", (object,), {})()
    vae.latent_channels = channels
    vae.latent_dim = dimensions
    vae.downscale_ratio = downscale
    return vae


class TestVaeMatchesModel(I2VTestCase):
    """VAE 가 모델과 다르면 무거운 인코딩을 시작하기 전에 멈춰야 한다."""

    def test_channel_mismatch_only_warns(self):
        # 영상+오디오를 함께 만드는 모델은 채널 수가 다른 게 정상이다
        # (MiniMax H3: 모델 선언 32채널, 영상 VAE 24채널) — 막으면 안 된다
        self.run_node(model=fake_model("MiniMaxH3Model", 32, 3),
                      vae=fake_vae(24, 3, downscale=16))
        self.assertTrue(fake_comfy.called("WanImageToVideo"))
        self.assertTrue(fake_comfy.called("KSampler"))

    def test_dimension_mismatch_stops_before_anything_runs(self):
        # 이미지 VAE 를 영상 모델에 물리면 어떤 i2v 노드를 골라도 터진다
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(model=fake_model("WanModel", 16, 3), vae=fake_vae(16, 2))
        message = str(ctx.exception)
        self.assertIn("VAE 가 모델과 맞지 않습니다", message)
        self.assertIn("latent 차원 수", message)
        self.assertIn("이미지", message)
        self.assertIn("vae_name", message)
        self.assertFalse(fake_comfy.called("CLIPTextEncode"),
                         "VAE 가 틀렸는데 인코딩을 시작하면 안 된다")
        self.assertFalse(fake_comfy.called("WanImageToVideo"))

    def test_matching_vae_goes_through(self):
        self.run_node(model=fake_model("WanModel", 16, 3), vae=fake_vae(16, 3))
        self.assertTrue(fake_comfy.called("WanImageToVideo"))

    def test_unknown_vae_does_not_block(self):
        self.run_node(model=fake_model("WanModel", 16, 3), vae="VAE:unknown")
        self.assertTrue(fake_comfy.called("WanImageToVideo"))


class TestUnknownNodesNeedToMatchTheArch(I2VTestCase):
    """auto 가 '모양만 i2v 인' 아무 노드나 집으면 안 된다."""

    def add_node(self, mappings, name):
        mappings[name] = type(name, (object,), {
            "INPUT_TYPES": classmethod(lambda cls: {
                "required": {"vae": fake_comfy.ANY, "width": fake_comfy.INT,
                             "height": fake_comfy.INT, "length": fake_comfy.INT,
                             "batch_size": fake_comfy.INT},
                "optional": {"start_image": fake_comfy.ANY}}),
            "RETURN_TYPES": ("LATENT",),
            "FUNCTION": "run",
            "run": lambda self, _n=name, **kw: (fake_comfy.CALLS.append((_n, kw))
                                                or ("LATENT:" + _n,)),
        })

    def test_unrelated_node_is_not_picked(self):
        # 실제 버그: auto 가 상관없는 CosmosPredict2ImageToVideoLatent 를 집어
        # VAE 인코딩까지 돌린 뒤 모양 오류로 터졌다
        mappings = fake_comfy.install()
        self.add_node(mappings, "CosmosPredict2ImageToVideoLatent")
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(model=fake_model("QwenImageTransformer2DModel", 16, 2))
        self.assertIn("이미지 latent", str(ctx.exception))
        self.assertFalse(fake_comfy.called("CosmosPredict2ImageToVideoLatent"))

    def test_node_named_after_the_arch_is_picked(self):
        mappings = fake_comfy.install(exclude=ALL_KNOWN_I2V)
        self.add_node(mappings, "MiniMaxH3ImageToVideo")
        self.add_node(mappings, "SomeOtherArchImageToVideo")
        self.run_node(model=fake_model("MiniMaxH3", 16, 3))
        self.assertTrue(fake_comfy.called("MiniMaxH3ImageToVideo"))
        self.assertFalse(fake_comfy.called("SomeOtherArchImageToVideo"))

    def test_without_a_readable_arch_any_shaped_node_is_allowed(self):
        mappings = fake_comfy.install(exclude=ALL_KNOWN_I2V)
        self.add_node(mappings, "SomeArchImageToVideo")
        self.run_node()  # 모델을 소켓으로 안 넣으면 아키텍처를 읽을 수 없다
        self.assertTrue(fake_comfy.called("SomeArchImageToVideo"))


class TestMiniMaxH3(I2VTestCase):
    """MiniMaxH3ImageToVideo 는 ComfyUI 빌트인인데 KNOWN_I2V 에 빠져 있었다."""

    def test_it_is_offered_in_the_dropdown(self):
        fake_comfy.add_minimax_h3(fake_comfy.install())
        methods = YahwaImageToVideo.INPUT_TYPES()["required"]["i2v_method"][0]
        self.assertIn("MiniMaxH3ImageToVideo", methods)

    def test_arch_name_picks_it_over_wan(self):
        fake_comfy.add_minimax_h3(fake_comfy.install())
        self.run_node(model=fake_model("MiniMaxH3", 24, 3), clip_type="wan")
        self.assertTrue(fake_comfy.called("MiniMaxH3ImageToVideo"))
        self.assertFalse(fake_comfy.called("WanImageToVideo"))

    def test_first_and_last_frame_are_both_passed(self):
        fake_comfy.add_minimax_h3(fake_comfy.install())
        self.run_node(model=fake_model("MiniMaxH3", 24, 3),
                      i2v_method="MiniMaxH3ImageToVideo", last_frame=LAST)
        call = self.only_call("MiniMaxH3ImageToVideo")
        self.assertIs(call["start_image"], IMAGE)
        self.assertIs(call["end_image"], LAST)


REF_A = np.full((1, 64, 48, 3), 0.25, dtype=np.float32)
REF_B = np.full((1, 64, 48, 3), 0.5, dtype=np.float32)


class TestReferenceImages(I2VTestCase):
    """Ref2VA — 참조 이미지는 첫 프레임이 아니라 '이런 느낌으로' 라는 참고 자료다."""

    def setUp(self):
        super().setUp()
        fake_comfy.add_minimax_ref(self.mappings)

    def test_references_land_in_the_nodes_own_input_names(self):
        self.run_node(i2v_method="MiniMaxH3ReferenceToVideo",
                      reference_image=REF_A, reference_image2=REF_B)
        call = self.only_call("MiniMaxH3ReferenceToVideo")
        self.assertIs(call["reference_image"], REF_A)
        self.assertIs(call["reference_image_2"], REF_B)
        self.assertNotIn("reference_image2", call, "내 입력 이름을 그대로 넘기면 안 된다")

    def test_first_frame_is_not_used_as_a_reference(self):
        self.run_node(i2v_method="MiniMaxH3ReferenceToVideo", reference_image=REF_A)
        call = self.only_call("MiniMaxH3ReferenceToVideo")
        self.assertIs(call["reference_image"], REF_A)
        self.assertNotIn("reference_image_2", call)

    def test_nodes_without_reference_inputs_get_nothing(self):
        fake_comfy.add_minimax_h3(self.mappings)
        self.run_node(i2v_method="MiniMaxH3ImageToVideo", reference_image=REF_A)
        call = self.only_call("MiniMaxH3ImageToVideo")
        self.assertFalse([key for key in call if "ref" in key])
        self.assertIs(call["start_image"], IMAGE)

    def only_the_reference_node(self):
        """참조 노드 하나만 설치된 상태."""
        self.mappings = fake_comfy.add_minimax_ref(
            fake_comfy.install(exclude=ALL_KNOWN_I2V))
        return self.mappings

    def test_auto_can_pick_a_reference_only_node(self):
        # reference_image 가 필수인 노드는, 참조를 줘야 실행 가능 후보가 된다
        self.only_the_reference_node()
        self.run_node(reference_image=REF_A)
        self.assertTrue(fake_comfy.called("MiniMaxH3ReferenceToVideo"))

    def test_reference_only_node_is_skipped_without_references(self):
        self.only_the_reference_node()
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node()
        message = str(ctx.exception)
        self.assertIn("MiniMaxH3ReferenceToVideo", message)
        self.assertIn("reference_image", message)  # 무엇이 없는지


MOSS_ARGS = dict(
    image_unet_name="moss_image_sft.safetensors",
    image_clip_name="qwen3.5_9b.safetensors",
    image_clip_type="moss_image",
    image_vae_name="flux2-vae.safetensors",
)


class TestImageStage(I2VTestCase):
    """Moss 로 그림을 뽑아 그대로 영상 단계에 넘기는 '한방' 경로."""

    def setUp(self):
        super().setUp()
        fake_comfy.add_moss(self.mappings)

    def test_off_by_default(self):
        self.run_node()
        self.assertEqual(len(fake_comfy.calls_of("KSampler")), 1, "샘플링은 영상 한 번만")
        self.assertFalse(fake_comfy.called("EmptyMossImageLatent"))

    def test_generated_image_becomes_the_first_frame(self):
        _, _, _, generated, _ = self.run_node(
            first_frame=None, width=672, height=512, **MOSS_ARGS)
        self.assertEqual(generated, "IMAGE:decoded")
        self.assertEqual(self.only_call("WanImageToVideo")["start_image"], "IMAGE:decoded")
        self.assertEqual(len(fake_comfy.calls_of("KSampler")), 2, "그림 + 영상")

    def test_generated_image_can_go_to_the_reference_slot(self):
        fake_comfy.add_minimax_ref(self.mappings)
        self.run_node(width=672, height=512,
                      i2v_method="MiniMaxH3ReferenceToVideo",
                      image_target=TARGET_REFERENCE, **MOSS_ARGS)
        call = self.only_call("MiniMaxH3ReferenceToVideo")
        self.assertEqual(call["reference_image"], "IMAGE:decoded")
        self.assertIs(call.get("start_image"), None)  # 첫 프레임으로는 안 쓴다

    def test_image_stage_uses_its_own_model_clip_vae(self):
        self.run_node(width=672, height=512, **MOSS_ARGS)
        unets = [call["unet_name"] for call in fake_comfy.calls_of("UNETLoader")]
        self.assertIn("moss_image_sft.safetensors", unets)
        self.assertIn("wan2.1_i2v_14B.safetensors", unets)  # 영상 모델은 그대로
        self.assertIn("moss_image", [c["type"] for c in fake_comfy.calls_of("CLIPLoader")])

    def test_image_stage_uses_its_own_steps_and_cfg(self):
        self.run_node(width=672, height=512, image_steps=25, image_cfg=3.0,
                      steps=4, cfg=1.0, **MOSS_ARGS)
        samplers = fake_comfy.calls_of("KSampler")
        self.assertEqual((samplers[0]["steps"], samplers[0]["cfg"]), (25, 3.0))
        self.assertEqual((samplers[1]["steps"], samplers[1]["cfg"]), (4, 1.0))

    def test_model_specific_empty_latent_node_is_preferred(self):
        self.run_node(width=672, height=512,
                      image_model=fake_model("MossImage", 128, 2),
                      image_vae=fake_vae(128, 2, downscale=16),
                      image_clip="CLIP:moss")
        self.assertTrue(fake_comfy.called("EmptyMossImageLatent"))

    def test_size_is_snapped_to_16(self):
        self.run_node(width=670, height=510, **MOSS_ARGS)
        call = self.only_call("EmptyHunyuanLatentVideo")
        self.assertEqual((call["width"], call["height"]), (656, 496))

    def test_checkpoint_merge_works_as_the_image_model(self):
        self.run_node(width=672, height=512,
                      image_model_source=SOURCE_CHECKPOINT,
                      image_ckpt_name="ltx-2.5-merge.safetensors")
        self.assertEqual(self.only_call("CheckpointLoaderSimple")["ckpt_name"],
                         "ltx-2.5-merge.safetensors")
        self.assertEqual(len(fake_comfy.calls_of("KSampler")), 2)

    def test_image_prompt_falls_back_to_the_main_prompt(self):
        self.run_node(width=672, height=512, prompt="a cat", image_prompt="", **MOSS_ARGS)
        texts = [call["text"] for call in fake_comfy.calls_of("CLIPTextEncode")]
        self.assertEqual(texts.count("a cat"), 2)  # 그림용 + 영상용

    def test_image_prompt_overrides_when_given(self):
        self.run_node(width=672, height=512, prompt="a cat",
                      image_prompt="a dog portrait", **MOSS_ARGS)
        texts = [call["text"] for call in fake_comfy.calls_of("CLIPTextEncode")]
        self.assertIn("a dog portrait", texts)
        self.assertIn("a cat", texts)


class TestAudioStage(I2VTestCase):
    """MiniMax H3 류는 영상·오디오 latent 를 따로 내놓고 VAE 도 따로 쓴다."""

    def setUp(self):
        super().setUp()
        fake_comfy.add_av_nodes(self.mappings)

    def run_av(self, **overrides):
        return self.run_node(i2v_method="AVImageToVideo", **overrides)

    def test_video_latent_is_the_one_that_gets_sampled(self):
        self.run_av()
        self.assertEqual(self.only_call("KSampler")["latent_image"], "LATENT:av_video")

    def test_audio_is_decoded_with_its_own_vae(self):
        _, _, _, _, audio = self.run_av(audio_vae_name="wan_2.1_vae.safetensors")
        self.assertEqual(audio, "AUDIO:decoded")
        vaes = [call["vae_name"] for call in fake_comfy.calls_of("VAELoader")]
        self.assertIn("wan_2.1_vae.safetensors", vaes)
        self.assertEqual(self.only_call("VAEDecodeAudio")["samples"], "LATENT:av_audio")

    def test_audio_vae_socket_is_used_when_connected(self):
        _, _, _, _, audio = self.run_av(audio_vae="VAE:audio_socket")
        self.assertEqual(audio, "AUDIO:decoded")
        self.assertEqual(self.only_call("VAEDecodeAudio")["vae"], "VAE:audio_socket")

    def test_without_an_audio_vae_the_video_still_comes_out(self):
        _, frames, _, _, audio = self.run_av()
        self.assertEqual(frames, "IMAGE:decoded")
        self.assertIsNone(audio)
        self.assertFalse(fake_comfy.called("VAEDecodeAudio"))

    def test_video_only_nodes_produce_no_audio(self):
        _, _, _, _, audio = self.run_node(i2v_method="WanImageToVideo",
                                          audio_vae_name="wan_2.1_vae.safetensors")
        self.assertIsNone(audio)
        self.assertFalse(fake_comfy.called("VAEDecodeAudio"))


class TestMissingNodeMessage(I2VTestCase):
    """설치 안 된 노드를 고르면 버전과 대안을 같이 알려줘야 한다."""

    def test_explicit_method_that_is_not_installed(self):
        fake_comfy.install(exclude=("MiniMaxH3ImageToVideo",))
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(i2v_method="MiniMaxH3ImageToVideo")
        message = str(ctx.exception)
        self.assertIn("MiniMaxH3ImageToVideo", message)
        self.assertIn("찾을 수 없습니다", message)
        self.assertIn("WanImageToVideo", message)  # 지금 쓸 수 있는 것
        self.assertFalse(fake_comfy.called("UNETLoader"), "모델부터 불러오면 안 된다")

    def test_override_that_is_not_installed(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(i2v_method_override="SomePackNodeThatIsNotHere")
        message = str(ctx.exception)
        self.assertIn("SomePackNodeThatIsNotHere", message)
        self.assertIn("i2v_method_override", message)

    def test_version_is_reported_when_available(self):
        import sys
        import types
        module = types.ModuleType("comfyui_version")
        module.__version__ = "0.3.99"
        sys.modules["comfyui_version"] = module
        self.addCleanup(lambda: sys.modules.pop("comfyui_version", None))
        with self.assertRaises(RuntimeError) as ctx:
            self.run_node(i2v_method_override="NotInstalled")
        self.assertIn("0.3.99", str(ctx.exception))


class TestClipTakingI2VNodes(I2VTestCase):
    """어떤 i2v 노드는 conditioning 대신 clip 과 프롬프트를 직접 받는다."""

    def setUp(self):
        super().setUp()
        fake_comfy.add_minimax_h3(self.mappings)

    def test_clip_and_prompt_are_passed_through(self):
        # 실제 버그: pool 에 clip 이 없어서 "필요한 입력 clip 을 채울 수 없습니다" 로
        # 터졌고, auto 는 이 노드를 건너뛰고 엉뚱한 Wan 노드를 골랐다
        self.run_node(i2v_method="MiniMaxH3ImageToVideo", prompt="고양이가 걷는다")
        call = self.only_call("MiniMaxH3ImageToVideo")
        self.assertEqual(call["clip"], "CLIPLoader:CLIP")
        self.assertEqual(call["prompt"], "고양이가 걷는다")

    def test_auto_no_longer_skips_it(self):
        self.run_node(model=fake_model("MiniMaxH3Model", 32, 3))
        self.assertTrue(fake_comfy.called("MiniMaxH3ImageToVideo"))
        self.assertFalse(fake_comfy.called("WanImageToVideo"))


# 사용자의 실제 F:\...\models 구성. 프리셋이 여기서 올바른 파일을 집어야 한다.
REAL_FILES = {
    "diffusion_models": [
        "handtie_v2_core_turbo_int8_minmaxxed.safetensors",
        "Moody-Moss-Mix-V7.2_00001__clean-fp8.safetensors",
        "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    ],
    "unet": [],
    "text_encoders": [
        "Ultima_NSFW_Minimax_int8 convrot_Text_Encoder _Lv99_.safetensors",
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    ],
    "clip": [],
    "vae": [
        "minimax_h3_video_vae_int8_convrot.safetensors",
        "minimax_h3_audio_vae_fp32.safetensors",
        "ltx-2.5-video-vae-bf16.safetensors",
        "ltx-2.5-audio-vae-bf16.safetensors",
    ],
    "loras": ["DWD_Ultraframe.safetensors", "yxtslit_krea2_v4_s2000.safetensors"],
    "clip_vision": [],
    "checkpoints": [],
}

BLANK = {"unet_name": "none", "clip_name": "none",
         "vae_name": "none", "audio_vae_name": "none"}


class TestMinimaxPreset(I2VTestCase):
    """model_source = minimax_h3 — 파일과 i2v 노드를 알아서 맞춘다."""

    def use_real_files(self, **override):
        files = dict(REAL_FILES)
        files.update(override)
        patcher = mock.patch.dict(fake_comfy.FILES, files, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def resolve(self, names=None, clip_type="stable_diffusion"):
        return self.node._minimax_preset(dict(names or BLANK), clip_type)

    def test_picks_the_right_file_in_each_folder(self):
        self.use_real_files()
        names, _ = self.resolve()
        self.assertEqual(names["unet_name"],
                         "handtie_v2_core_turbo_int8_minmaxxed.safetensors")
        # Qwen 쪽을 우선한다 (둘 다 MiniMax 텍스트 인코더다)
        self.assertEqual(names["clip_name"],
                         "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
        self.assertEqual(names["vae_name"],
                         "minimax_h3_video_vae_int8_convrot.safetensors")
        self.assertEqual(names["audio_vae_name"],
                         "minimax_h3_audio_vae_fp32.safetensors")

    def test_ltx_files_are_not_mistaken_for_minimax(self):
        self.use_real_files()
        names, _ = self.resolve()
        for value in names.values():
            self.assertNotIn("ltx", value.lower())

    def test_keeps_an_explicit_minimax_choice(self):
        self.use_real_files()
        names, _ = self.resolve(dict(BLANK, clip_name=REAL_FILES["text_encoders"][0]))
        # 일부러 Ultima 쪽을 골랐으면 Qwen 으로 바꾸지 않는다
        self.assertEqual(names["clip_name"], REAL_FILES["text_encoders"][0])

    def test_replaces_a_non_minimax_choice(self):
        self.use_real_files()
        names, _ = self.resolve(dict(BLANK, vae_name="ltx-2.5-video-vae-bf16.safetensors"))
        self.assertEqual(names["vae_name"],
                         "minimax_h3_video_vae_int8_convrot.safetensors")

    def test_audio_vae_is_optional(self):
        self.use_real_files(vae=["minimax_h3_video_vae_int8_convrot.safetensors"])
        names, _ = self.resolve()
        self.assertEqual(names["audio_vae_name"], "none")
        self.assertEqual(names["vae_name"],
                         "minimax_h3_video_vae_int8_convrot.safetensors")

    def test_missing_main_model_names_the_folder(self):
        self.use_real_files(diffusion_models=["Moody-Moss-Mix-V7.2.safetensors"])
        with self.assertRaises(RuntimeError) as caught:
            self.resolve()
        message = str(caught.exception)
        self.assertIn("diffusion_models", message)
        self.assertIn("unet_name", message)
        self.assertIn("Moody-Moss-Mix-V7.2.safetensors", message)  # 거기 뭐가 있는지 보여 준다

    def test_switches_clip_type_when_one_matches(self):
        self.use_real_files()
        with mock.patch.object(builtin, "clip_types",
                               return_value=["stable_diffusion", "wan", "minimax_h3"]):
            _, clip_type = self.resolve(clip_type="stable_diffusion")
        self.assertEqual(clip_type, "minimax_h3")

    def test_keeps_clip_type_when_comfyui_has_none(self):
        self.use_real_files()
        with mock.patch.object(builtin, "clip_types",
                               return_value=["stable_diffusion", "wan"]):
            _, clip_type = self.resolve(clip_type="stable_diffusion")
        self.assertEqual(clip_type, "stable_diffusion")

    def test_preset_beats_wan_when_both_are_installed(self):
        """실제 버그: auto 가 MiniMax 를 두고 WanImageToVideo 를 골랐다."""
        self.use_real_files()
        fake_comfy.add_minimax_h3(self.mappings)
        self.assertIn("WanImageToVideo", self.mappings)  # 둘 다 설치된 상태
        self.run_node(model_source=SOURCE_MINIMAX_H3, **BLANK)
        self.assertTrue(fake_comfy.called("MiniMaxH3ImageToVideo"))
        self.assertFalse(fake_comfy.called("WanImageToVideo"))

    def test_preset_feeds_the_loaders_its_own_files(self):
        self.use_real_files()
        fake_comfy.add_minimax_h3(self.mappings)
        self.run_node(model_source=SOURCE_MINIMAX_H3, **BLANK)
        self.assertEqual(self.only_call("UNETLoader")["unet_name"],
                         "handtie_v2_core_turbo_int8_minmaxxed.safetensors")
        self.assertEqual(self.only_call("CLIPLoader")["clip_name"],
                         "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
        self.assertEqual(self.only_call("VAELoader")["vae_name"],
                         "minimax_h3_video_vae_int8_convrot.safetensors")

    def test_preset_without_a_minimax_node_says_so(self):
        self.use_real_files()
        self.assertNotIn("MiniMaxH3ImageToVideo", self.mappings)
        with self.assertRaises(RuntimeError) as caught:
            self.run_node(model_source=SOURCE_MINIMAX_H3, **BLANK)
        message = str(caught.exception)
        self.assertIn("MiniMax H3", message)
        self.assertIn("0.30.0", message)

    def test_explicit_method_still_wins_over_the_preset(self):
        self.use_real_files()
        fake_comfy.add_minimax_h3(self.mappings)
        self.run_node(model_source=SOURCE_MINIMAX_H3, i2v_method="WanImageToVideo", **BLANK)
        self.assertTrue(fake_comfy.called("WanImageToVideo"))
