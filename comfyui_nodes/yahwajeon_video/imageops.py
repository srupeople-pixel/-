"""프레임 생성/가공 연산 (전부 numpy, ComfyUI 없이도 동작)."""

import numpy as np

EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out")
SAMPLING = ("bilinear", "nearest")
ORDERS = ("row_major", "column_major")


def ease(t, mode="linear"):
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    if mode == "ease_in":
        return t * t
    if mode == "ease_out":
        return 1.0 - (1.0 - t) ** 2
    if mode == "ease_in_out":
        return t * t * (3.0 - 2.0 * t)
    return t


def sample_rect(image, x0, y0, crop_w, crop_h, out_w, out_h, sampling="bilinear"):
    """원본 image(uint8 [H,W,3])에서 사각형을 떼어 out_w x out_h 로 리샘플."""
    src_h, src_w = image.shape[:2]
    # 가로/세로 각 1픽셀짜리 출력에서도 0 나눗셈이 안 나도록 처리
    xs = x0 + (np.arange(out_w) + 0.5) * (crop_w / out_w) - 0.5
    ys = y0 + (np.arange(out_h) + 0.5) * (crop_h / out_h) - 0.5
    xs = np.clip(xs, 0.0, src_w - 1.0)
    ys = np.clip(ys, 0.0, src_h - 1.0)

    if sampling == "nearest":
        xi = np.rint(xs).astype(np.int64)
        yi = np.rint(ys).astype(np.int64)
        return image[yi][:, xi]

    src = image.astype(np.float32)
    x0i = np.floor(xs).astype(np.int64)
    y0i = np.floor(ys).astype(np.int64)
    x1i = np.minimum(x0i + 1, src_w - 1)
    y1i = np.minimum(y0i + 1, src_h - 1)
    wx = (xs - x0i).astype(np.float32)[None, :, None]
    wy = (ys - y0i).astype(np.float32)[:, None, None]

    top = src[y0i][:, x0i] * (1.0 - wx) + src[y0i][:, x1i] * wx
    bot = src[y1i][:, x0i] * (1.0 - wx) + src[y1i][:, x1i] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def ken_burns(image, frames, out_w, out_h,
              zoom_start=1.0, zoom_end=1.2,
              center_start=(0.5, 0.5), center_end=(0.5, 0.5),
              easing="linear", sampling="bilinear"):
    """정지 이미지 한 장에서 팬/줌 동영상 프레임을 만든다.

    zoom 1.0 = 출력 비율에 맞춰 원본에 들어가는 가장 큰 영역, 값이 클수록 확대.
    center 는 원본 기준 정규화 좌표(0~1).
    """
    frames = max(1, int(frames))
    src_h, src_w = image.shape[:2]
    out_aspect = out_w / out_h

    # 출력 비율에 맞는 최대 크롭(=zoom 1.0 기준)
    if src_w / src_h > out_aspect:
        base_h = float(src_h)
        base_w = base_h * out_aspect
    else:
        base_w = float(src_w)
        base_h = base_w / out_aspect

    ts = ease(np.linspace(0.0, 1.0, frames) if frames > 1 else np.zeros(1), easing)
    out = np.empty((frames, out_h, out_w, image.shape[2]), dtype=np.uint8)

    for i, t in enumerate(ts):
        zoom = max(1e-3, zoom_start + (zoom_end - zoom_start) * t)
        crop_w = min(base_w / zoom, float(src_w))
        crop_h = min(base_h / zoom, float(src_h))
        cx = (center_start[0] + (center_end[0] - center_start[0]) * t) * src_w
        cy = (center_start[1] + (center_end[1] - center_start[1]) * t) * src_h
        x0 = float(np.clip(cx - crop_w / 2.0, 0.0, max(0.0, src_w - crop_w)))
        y0 = float(np.clip(cy - crop_h / 2.0, 0.0, max(0.0, src_h - crop_h)))
        out[i] = sample_rect(image, x0, y0, crop_w, crop_h, out_w, out_h, sampling)
    return out


def blend_interpolate(frames, multiplier, loop=False):
    """프레임 사이를 선형 블렌딩해 fps 를 올린다 (광학 흐름 아님, 가벼운 보간)."""
    multiplier = max(1, int(multiplier))
    frames = np.asarray(frames)
    if multiplier == 1 or len(frames) < 2:
        return frames.copy()

    pairs = list(zip(range(len(frames)), range(1, len(frames))))
    if loop:
        pairs.append((len(frames) - 1, 0))

    out = []
    src = frames.astype(np.float32)
    for a, b in pairs:
        for k in range(multiplier):
            w = k / multiplier
            if w == 0.0:
                out.append(frames[a])
            else:
                out.append(np.clip(src[a] * (1.0 - w) + src[b] * w + 0.5, 0, 255).astype(np.uint8))
    if not loop:
        out.append(frames[-1])
    return np.stack(out)


def pingpong(frames):
    """재생 후 역재생을 붙여 끊김 없이 반복되게 만든다."""
    frames = np.asarray(frames)
    if len(frames) < 3:
        return frames.copy()
    return np.concatenate([frames, frames[-2:0:-1]])


def split_sprite_sheet(image, columns, rows, frame_count=0,
                       start_index=0, order="row_major"):
    """스프라이트 시트를 애니메이션 프레임 배치로 자른다."""
    columns = max(1, int(columns))
    rows = max(1, int(rows))
    src_h, src_w = image.shape[:2]
    if src_w % columns or src_h % rows:
        raise ValueError(
            "시트 크기 %dx%d 가 %d열 %d행으로 나누어떨어지지 않습니다." % (src_w, src_h, columns, rows))

    fw, fh = src_w // columns, src_h // rows
    cells = []
    if order == "column_major":
        for c in range(columns):
            for r in range(rows):
                cells.append((r, c))
    else:
        for r in range(rows):
            for c in range(columns):
                cells.append((r, c))

    start_index = int(start_index) % len(cells)
    cells = cells[start_index:] + cells[:start_index]
    total = len(cells) if frame_count <= 0 else min(int(frame_count), len(cells))
    cells = cells[:total]

    out = np.empty((total, fh, fw, image.shape[2]), dtype=image.dtype)
    for i, (r, c) in enumerate(cells):
        out[i] = image[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw]
    return out
