# 야화전 동영상 노드 (ComfyUI)

ComfyUI에서 **IMAGE 배치 → 동영상 파일**을 만들고, 그 소스가 될 프레임을 뽑아내는 커스텀 노드 팩.
AnimateDiff·SVD·WAN 같은 영상 모델이 뱉은 프레임을 mp4로 떨구는 마지막 단계부터,
정지 이미지 한 장이나 스프라이트 시트에서 영상을 만드는 것까지 커버한다.

## 설치

```bash
cd ComfyUI/custom_nodes
ln -s /경로/-/comfyui_nodes/yahwajeon_video .   # 또는 폴더째 복사
```

ComfyUI를 재시작하면 노드 검색창에 **야화전/동영상** 카테고리가 생긴다.

ffmpeg가 필요하다 (`mp4`, `webm`, 고품질 `gif`, 동영상 불러오기).

```bash
sudo apt install ffmpeg        # Linux
brew install ffmpeg            # macOS
pip install imageio-ffmpeg     # 시스템 설치가 불가할 때 (번들 ffmpeg 자동 탐색)
```

ffmpeg가 없어도 `gif` / `webp` / `png_sequence` 는 Pillow로 저장된다.
경로를 직접 지정하려면 환경변수 `YAHWA_FFMPEG`, `YAHWA_FFPROBE` 를 쓴다.

## 노드

| 노드 | 하는 일 | 입력 → 출력 |
|---|---|---|
| **동영상으로 저장** `YahwaVideoCombine` | 프레임을 mp4/webm/gif/webp/png 시퀀스로 인코딩 | IMAGE (+AUDIO) → 파일 경로, 프레임 수 |
| **동영상 불러오기** `YahwaLoadVideo` | 동영상을 프레임 배치로 디코딩 | 파일 → IMAGE, 프레임 수, fps |
| **이미지 → 팬/줌 영상** `YahwaKenBurns` | 정지 이미지 한 장에서 켄번즈 영상 생성 | IMAGE → IMAGE 배치 |
| **프레임 보간** `YahwaFrameInterpolate` | 프레임 사이를 블렌딩해 부드럽게 | IMAGE → IMAGE 배치 |
| **스프라이트 시트 → 프레임** `YahwaSpriteSheetToFrames` | 시트를 애니메이션 프레임으로 분할 | IMAGE → IMAGE 배치 |

### 동영상으로 저장 — 주요 옵션

- `format` — `mp4`(libx264) / `webm`(VP9) / `gif` / `webp` / `png_sequence`
- `quality` — 0~100, 코덱별 CRF로 변환 (100이 최고 화질)
- `nearest_upscale` — 정수배 확대. **픽셀아트 필수**: 16px 스프라이트도 뭉개지지 않고 커진다
- `pingpong` — 정주행 뒤 역주행을 붙여 끊김 없이 반복
- `loop_count` — gif/webp 반복 횟수 (0 = 무한)
- `dither` — gif 디더링. 픽셀아트는 `none` 권장
- `save_to_output` — 끄면 `temp/`에 저장 (실험용)
- `audio` — mp4/webm에 한해 선택 입력. ComfyUI AUDIO를 그대로 받는다

알파 채널(RGBA)은 검정 위에 합성해서 버린다 — mp4/webm이 투명도를 담지 못하기 때문.
`yuv420p`는 홀수 해상도를 못 받아 mp4/webm은 폭·높이를 짝수로 1px 잘라낸다.

### 자주 쓰는 연결

```
[영상 모델/KSampler] ─ IMAGE ─▶ 프레임 보간(x2) ─▶ 동영상으로 저장 (mp4, 24fps)

[이미지 1장] ─▶ 이미지 → 팬/줌 영상 (48프레임, zoom 1.0→1.3) ─▶ 동영상으로 저장

[스프라이트 시트] ─▶ 스프라이트 시트 → 프레임 (4열 1행) ─▶
                     동영상으로 저장 (gif, 8fps, nearest_upscale 4, pingpong)
```

마지막 줄이 야화전 몬스터 스프라이트 애니메이션을 GIF로 뽑는 용도다.

### 이미지 → 팬/줌 영상

`zoom` 1.0은 출력 비율에 맞춰 원본에 들어가는 최대 영역이고, 값이 클수록 확대된다.
`center_*`는 원본 기준 0~1 정규화 좌표라 `0.3,0.3 → 0.7,0.7`이면 좌상단에서 우하단으로 패닝한다.
크롭 영역은 항상 원본 안쪽으로 클램프되므로 가장자리가 비는 일은 없다.
픽셀아트는 `sampling`을 `nearest`로 둬야 도트가 살아난다.

### 프레임 보간

광학 흐름이 아니라 **선형 블렌딩**이다. 가볍고 의존성이 없는 대신 큰 움직임에서는 잔상이 생긴다.
원본 프레임은 그대로 보존되고 사이에만 블렌딩 프레임이 끼어든다.
`loop`를 켜면 마지막→첫 프레임 구간도 이어 붙여 반복 재생이 매끄러워진다.

## 테스트

```bash
python3 comfyui_nodes/yahwajeon_video/tests/test_core.py
```

ComfyUI도 torch도 없이 돌아간다 (영상 로직은 전부 numpy). ffmpeg가 없으면 관련 테스트만 건너뛴다.

## 구조

```
yahwajeon_video/
├── __init__.py        NODE_CLASS_MAPPINGS (ComfyUI 진입점)
├── compat.py          torch 텐서 ↔ numpy, 저장 경로 처리
├── imageops.py        켄번즈 / 보간 / 핑퐁 / 시트 분할 (numpy)
├── encode.py          프레임 → 동영상 파일
├── decode.py          동영상 파일 → 프레임
├── nodes_video.py     저장 / 불러오기 노드
├── nodes_frames.py    프레임 생성 노드
└── tests/test_core.py
```

ComfyUI 의존성은 `compat.py` 한 곳에만 있어서, 나머지 모듈은 일반 파이썬에서도 그대로 쓸 수 있다.
