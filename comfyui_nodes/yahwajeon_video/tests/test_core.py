"""ComfyUI 없이 동작을 검증하는 단위 테스트.

실행: python3 comfyui_nodes/yahwajeon_video/tests/test_core.py
"""

import os
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from yahwajeon_video import compat, decode, encode, imageops  # noqa: E402


def gradient(h, w):
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    return np.stack([np.broadcast_to(x, (h, w)),
                     np.broadcast_to(y, (h, w)),
                     np.full((h, w), 128.0)], axis=-1).astype(np.uint8)


class TestCompat(unittest.TestCase):
    def test_float_to_uint8(self):
        images = np.zeros((2, 4, 4, 3), dtype=np.float32)
        images[1] = 1.0
        frames = compat.images_to_frames(images)
        self.assertEqual(frames.shape, (2, 4, 4, 3))
        self.assertEqual(frames.dtype, np.uint8)
        self.assertEqual(frames[0].max(), 0)
        self.assertEqual(frames[1].min(), 255)

    def test_out_of_range_is_clipped(self):
        images = np.array([[[[-1.0, 2.0, 0.5]]]], dtype=np.float32)
        self.assertTrue(np.array_equal(compat.images_to_frames(images)[0, 0, 0],
                                       np.array([0, 255, 128], dtype=np.uint8)))

    def test_grayscale_and_rgba(self):
        gray = np.full((1, 2, 2, 1), 0.5, dtype=np.float32)
        self.assertEqual(compat.images_to_frames(gray).shape[-1], 3)

        rgba = np.ones((1, 1, 1, 4), dtype=np.float32)
        rgba[..., 3] = 0.0  # 완전 투명 -> 검정 위에 합성
        self.assertEqual(compat.images_to_frames(rgba)[0, 0, 0].tolist(), [0, 0, 0])

    def test_nearest_upscale_is_exact(self):
        frames = compat.images_to_frames(np.zeros((1, 2, 2, 3), dtype=np.float32), upscale=3)
        self.assertEqual(frames.shape, (1, 6, 6, 3))

    def test_roundtrip(self):
        frames = gradient(8, 8)[None]
        back = compat.images_to_frames(compat.frames_to_images(frames))
        self.assertTrue(np.array_equal(frames, back))

    def test_save_path_sanitizes_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1, name1, sub = compat.resolve_save_path("../../evil/clip", tmp, ".mp4")
            self.assertEqual(sub, "evil")
            self.assertTrue(os.path.abspath(p1).startswith(os.path.abspath(tmp)))
            self.assertEqual(name1, "clip_00001.mp4")
            open(p1, "wb").close()
            _, name2, _ = compat.resolve_save_path("evil/clip", tmp, ".mp4")
            self.assertEqual(name2, "clip_00002.mp4")


class TestImageOps(unittest.TestCase):
    def test_ken_burns_identity(self):
        src = gradient(32, 64)
        out = imageops.ken_burns(src, 1, 64, 32, zoom_start=1.0, zoom_end=1.0)
        self.assertEqual(out.shape, (1, 32, 64, 3))
        self.assertTrue(np.array_equal(out[0], src))

    def test_ken_burns_zoom_narrows_view(self):
        src = gradient(64, 64)
        out = imageops.ken_burns(src, 4, 32, 32, zoom_start=1.0, zoom_end=4.0)
        self.assertEqual(out.shape, (4, 32, 32, 3))
        # 확대될수록 중앙만 보이므로 가로 그라디언트의 폭(분산)이 줄어든다
        self.assertLess(out[-1][..., 0].std(), out[0][..., 0].std())

    def test_ken_burns_nearest_keeps_palette(self):
        src = np.zeros((8, 8, 3), dtype=np.uint8)
        src[::2, ::2] = 255
        out = imageops.ken_burns(src, 2, 16, 16, zoom_start=1.0, zoom_end=1.0,
                                 sampling="nearest")
        self.assertEqual(set(np.unique(out).tolist()), {0, 255})

    def test_easing_endpoints(self):
        for mode in imageops.EASINGS:
            self.assertAlmostEqual(float(imageops.ease(0.0, mode)), 0.0)
            self.assertAlmostEqual(float(imageops.ease(1.0, mode)), 1.0)

    def test_interpolate_counts(self):
        frames = np.stack([gradient(4, 4), gradient(4, 4)[::-1], gradient(4, 4)[:, ::-1]])
        self.assertEqual(len(imageops.blend_interpolate(frames, 1)), 3)
        self.assertEqual(len(imageops.blend_interpolate(frames, 3)), (3 - 1) * 3 + 1)
        self.assertEqual(len(imageops.blend_interpolate(frames, 3, loop=True)), 3 * 3)

    def test_interpolate_keeps_keyframes(self):
        a = np.zeros((4, 4, 3), dtype=np.uint8)
        b = np.full((4, 4, 3), 200, dtype=np.uint8)
        out = imageops.blend_interpolate(np.stack([a, b]), 4)
        self.assertTrue(np.array_equal(out[0], a))
        self.assertTrue(np.array_equal(out[-1], b))
        self.assertEqual(int(out[2].flat[0]), 100)  # 중간은 정확히 절반

    def test_pingpong(self):
        frames = np.stack([gradient(2, 2) * 0, gradient(2, 2), gradient(2, 2) // 2])
        out = imageops.pingpong(frames)
        self.assertEqual(len(out), 4)
        self.assertTrue(np.array_equal(out[3], frames[1]))

    def test_sprite_sheet_split(self):
        cells = [np.full((4, 4, 3), v, dtype=np.uint8) for v in (10, 20, 30, 40)]
        sheet = np.concatenate([np.concatenate(cells[:2], axis=1),
                                np.concatenate(cells[2:], axis=1)], axis=0)
        out = imageops.split_sprite_sheet(sheet, 2, 2)
        self.assertEqual(out.shape, (4, 4, 4, 3))
        self.assertEqual([int(f.flat[0]) for f in out], [10, 20, 30, 40])

        col = imageops.split_sprite_sheet(sheet, 2, 2, order="column_major")
        self.assertEqual([int(f.flat[0]) for f in col], [10, 30, 20, 40])

        rotated = imageops.split_sprite_sheet(sheet, 2, 2, start_index=1, frame_count=2)
        self.assertEqual([int(f.flat[0]) for f in rotated], [20, 30])

    def test_sprite_sheet_rejects_bad_grid(self):
        with self.assertRaises(ValueError):
            imageops.split_sprite_sheet(np.zeros((5, 5, 3), np.uint8), 2, 2)


class TestEncode(unittest.TestCase):
    def setUp(self):
        self.frames = np.stack([np.full((32, 64, 3), v, dtype=np.uint8)
                                for v in (40, 120, 200, 120)])
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_gif_and_webp(self):
        for fmt, ext in (("gif", ".gif"), ("webp", ".webp")):
            out = encode.encode(self.frames, self.path("clip" + ext), fmt=fmt, fps=10)
            self.assertTrue(os.path.getsize(out) > 0, fmt)

    def test_png_sequence(self):
        out = encode.encode(self.frames, self.path("seq"), fmt="png_sequence", fps=10)
        self.assertEqual(len(os.listdir(out)), len(self.frames))

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            encode.encode(np.zeros((0, 4, 4, 3), np.uint8), self.path("x.gif"), fmt="gif")

    def test_quality_to_crf(self):
        self.assertEqual(encode._quality_to_crf(100, 51), 0)
        self.assertEqual(encode._quality_to_crf(0, 51), 51)

    def test_wav_roundtrip(self):
        audio = {"waveform": np.zeros((1, 2, 100), dtype=np.float32), "sample_rate": 16000}
        audio["waveform"][0, 0, :] = 1.0
        path = encode.write_wav(audio, self.path("a.wav"))
        with wave.open(path) as fh:
            self.assertEqual(fh.getnchannels(), 2)
            self.assertEqual(fh.getframerate(), 16000)
            self.assertEqual(fh.getnframes(), 100)

    @unittest.skipIf(encode.find_ffmpeg() is None, "ffmpeg 없음")
    def test_mp4_roundtrip(self):
        out = encode.encode(self.frames, self.path("clip.mp4"), fmt="mp4", fps=8, quality=95)
        self.assertTrue(os.path.getsize(out) > 0)

        info = decode.probe(out)
        self.assertEqual((info["width"], info["height"]), (64, 32))
        self.assertAlmostEqual(info["fps"], 8.0, places=1)

        back = decode.decode_frames(out)
        self.assertEqual(len(back), len(self.frames))
        for original, restored in zip(self.frames, back):
            self.assertLess(abs(float(original.mean()) - float(restored.mean())), 6.0)

    @unittest.skipIf(encode.find_ffmpeg() is None, "ffmpeg 없음")
    def test_odd_dimensions_are_cropped_for_mp4(self):
        odd = np.full((4, 31, 63, 3), 100, dtype=np.uint8)
        out = encode.encode(odd, self.path("odd.mp4"), fmt="mp4", fps=8)
        info = decode.probe(out)
        self.assertEqual((info["width"], info["height"]), (62, 30))

    @unittest.skipIf(encode.find_ffmpeg() is None, "ffmpeg 없음")
    def test_decode_skip_and_stride(self):
        frames = np.stack([np.full((32, 64, 3), 10 * i, dtype=np.uint8) for i in range(10)])
        out = encode.encode(frames, self.path("ten.mp4"), fmt="mp4", fps=10, quality=100)
        self.assertEqual(len(decode.decode_frames(out, skip_first=4)), 6)
        self.assertEqual(len(decode.decode_frames(out, every_nth=2)), 5)
        self.assertEqual(len(decode.decode_frames(out, frame_cap=3)), 3)
        self.assertEqual(decode.decode_frames(out, force_width=16, force_height=16).shape[1:3],
                         (16, 16))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestInputTypesSafetyNet(unittest.TestCase):
    """INPUT_TYPES 가 터지면 ComfyUI 에서 노드가 통째로 사라진다 — 절대 터지면 안 된다."""

    def test_every_node_survives_a_broken_comfyui(self):
        import sys
        import types

        saved = {name: sys.modules.get(name)
                 for name in ("folder_paths", "comfy", "comfy.sd", "nodes")}

        def restore():
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        self.addCleanup(restore)

        def explode(*args, **kwargs):
            raise KeyError("이 폴더 키는 더 이상 없습니다")

        folder_paths = types.ModuleType("folder_paths")
        folder_paths.get_filename_list = explode
        folder_paths.get_input_directory = explode
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        comfy_sd = types.ModuleType("comfy.sd")
        comfy_sd.CLIPType = "Enum 이 아님"   # 0.49 에서 바뀌었다고 가정
        comfy.sd = comfy_sd
        nodes = types.ModuleType("nodes")
        nodes.NODE_CLASS_MAPPINGS = {}
        for name, module in (("folder_paths", folder_paths), ("comfy", comfy),
                             ("comfy.sd", comfy_sd), ("nodes", nodes)):
            sys.modules[name] = module

        import yahwajeon_video
        for node_name, node_cls in yahwajeon_video.NODE_CLASS_MAPPINGS.items():
            spec = node_cls.INPUT_TYPES()
            self.assertIsInstance(spec, dict, node_name)
            self.assertIn("required", spec, node_name)
