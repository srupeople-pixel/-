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
| **Image to Video** `YahwaImageToVideo` | 모델을 직접 꽂아 i2v 영상 생성 (올인원). 분리형·통합 체크포인트 모두 | IMAGE + 모델 → VIDEO, IMAGE, LATENT |
| **프롬프트 번역** `YahwaPromptTranslate` | 한글 프롬프트를 영어로 번역 | STRING → STRING |
| **동영상으로 저장** `YahwaVideoCombine` | 프레임을 mp4/webm/gif/webp/png 시퀀스로 인코딩 | IMAGE (+AUDIO) → 파일 경로, 프레임 수 |
| **동영상 불러오기** `YahwaLoadVideo` | 동영상을 프레임 배치로 디코딩 | 파일 → IMAGE, 프레임 수, fps |
| **이미지 → 팬/줌 영상** `YahwaKenBurns` | 정지 이미지 한 장에서 켄번즈 영상 생성 | IMAGE → IMAGE 배치 |
| **프레임 보간** `YahwaFrameInterpolate` | 프레임 사이를 블렌딩해 부드럽게 | IMAGE → IMAGE 배치 |
| **스프라이트 시트 → 프레임** `YahwaSpriteSheetToFrames` | 시트를 애니메이션 프레임으로 분할 | IMAGE → IMAGE 배치 |

### Image to Video — 모델 직접 지정

화면의 MiniMax 전용 노드처럼 한 노드 안에서 다 끝내되, **특정 모델에 고정되지 않는다.**
`unet_name` / `clip_name` / `vae_name` / `lora_name` / `clip_vision_name` 드롭다운은
ComfyUI의 `models/` 폴더를 그대로 읽어 오므로, 넣어 둔 모델이 전부 뜬다.

#### 메인 모델 — 분리형 / 통합 체크포인트 둘 다

`model_source` 로 고른다.

| model_source | 쓰는 로더 | 필요한 것 |
|---|---|---|
| `diffusion_model` (기본) | UNETLoader + CLIPLoader + VAELoader | `unet_name`, `clip_name`, `vae_name` |
| `minimax_h3` | 위와 같음 (파일은 자동 선택) | 없음 — 폴더에서 알아서 찾는다 |
| `checkpoint` | CheckpointLoaderSimple | `ckpt_name` 하나면 끝 (MODEL/CLIP/VAE 내장) |
| `checkpoint_svd` | ImageOnlyCheckpointLoader | `ckpt_name`. SVD 전용, CLIP Vision도 내장 |

##### `minimax_h3` 프리셋

MiniMax H3는 파일이 넷(본체·텍스트 인코더·영상 VAE·오디오 VAE)이라 하나만 어긋나도
엉뚱한 데서 터진다. 이 모드로 두면 네 칸을 전부 폴더에서 찾아 채운다.

| 채우는 칸 | 보는 폴더 | 고르는 규칙 |
|---|---|---|
| `unet_name` | `diffusion_models` | 이름에 `minimax` 또는 `minmax`. `fl2va`/`ref2va` 우선 |
| `clip_name` | `text_encoders` | 같은 조건에 `qwen` 우선 |
| `vae_name` | `vae` | 같은 조건, `audio` 든 건 제외 |
| `audio_vae_name` | `vae` | 같은 조건, `video` 든 건 제외 (없으면 건너뜀) |

`minmax` 까지 보는 건 파인튠 이름이 제각각이라서다 —
`handtie_v2_core_turbo_int8_minmaxxed.safetensors` 같은 것도 잡힌다.

덧붙여:

- `clip_type` 도 ComfyUI가 제공하는 것 중 minimax 용으로 바꾼다 (없으면 그대로 둔다).
- `i2v_method` 가 `auto` 면 **MiniMax 계열 노드로 고정한다.** `auto` 가 `WanImageToVideo`
  같은 걸 집어서 몇 분 돌리고 모양 오류로 터지는 일이 없어진다.
- 이미 MiniMax 파일을 직접 골라 놨으면 **그건 건드리지 않는다.** MiniMax 파일이 여러 개일 때
  일부러 고른 걸 말없이 바꾸면 안 되기 때문이다.
- 바꾼 건 전부 콘솔에 찍는다: `[야화전] minimax_h3 프리셋: unet_name = ... (고르신 '...' 대신)`.
- `i2v_method` 를 직접 고르면 그게 프리셋보다 우선한다.

폴더에 MiniMax 파일이 없으면 모델을 올리기 **전에** 어느 폴더에 뭐가 없는지,
지금 그 폴더엔 뭐가 들었는지 적어서 멈춘다.

Civitai의 **Checkpoint / Checkpoint Merge** 는 `checkpoint` 모드로 그대로 쓸 수 있다.
체크포인트에 든 걸 바꿔 끼우고 싶으면:

- `override_vae` — 내장 VAE 대신 `vae_name` 사용
- `override_clip` — 내장 텍스트 인코더 대신 `clip_name` 사용 (내장 CLIP이 없으면 자동으로 켜진다)

`checkpoint_svd` 는 텍스트 인코더가 아예 없는 SVD 체크포인트용이다. 프롬프트 인코딩을
건너뛰고 conditioning 을 `SVD_img2vid_Conditioning` 이 만들며, LoRA도 `LoraLoaderModelOnly`
로 모델에만 걸린다. 다른 i2v 방식을 쓰려면 `override_clip` 을 켜야 한다.

#### 외부 로더를 꽂고 싶을 때

`model` / `clip` / `vae` / `clip_vision` **소켓 입력**이 있다. 연결하면 드롭다운보다 우선한다.

```
[Load Diffusion Model] ─MODEL─▶ model
[Load CLIP]            ─CLIP──▶ clip      [Image to Video]
[Load VAE]             ─VAE───▶ vae
```

일부만 연결해도 된다 — 연결 안 된 것만 드롭다운에서 불러온다.
전용 로더가 따로 있는 모델이나, 로더 뒤에 패치 노드를 끼워야 하는 경우에 쓴다.

#### 그림 생성 단계 — 한 노드에서 그림까지 (선택)

영상 모델과 **별도의 그림 모델**(Moss 등)을 같은 노드에 물려, 첫 프레임이나 참조
이미지를 그 자리에서 만들어 쓸 수 있다. `image_unet_name`이나 `image_ckpt_name`을
고르면 켜지고, 아무것도 안 고르면 이 단계는 통째로 건너뛴다.

| 입력 | 설명 |
|---|---|
| `image_model_source` | 그림 모델이 분리형인지 통합 체크포인트인지 |
| `image_ckpt_name` / `image_unet_name` | 그림 모델. 둘 중 하나를 고르면 단계가 켜진다 |
| `image_clip_name`, `image_clip_type` | 그림용 텍스트 인코더 (Moss는 Qwen3.5-9B / `moss_image`) |
| `image_vae_name` | 그림용 VAE (Moss는 `flux2-vae`) |
| `image_prompt` | 비우면 위 `prompt`를 그대로 쓴다 |
| `image_steps`, `image_cfg` | 그림 단계 전용 (Moss 권장 25 / 3.0) |
| `image_target` | 만든 그림을 **첫 프레임**으로 쓸지(FL2VA) **참조**로 쓸지(Ref2VA) |
| `image_model`, `image_clip`, `image_vae` | 외부 로더를 쓸 때의 소켓 입력 |

출력 `generated_image`로 만든 그림을 바로 확인할 수 있다 (단계를 안 쓰면 프레임과 동일).

빈 latent 노드는 모델마다 채널 수와 패킹이 달라서, **아키텍처 이름이 겹치는
전용 노드를 먼저** 찾아 쓰고 (`MossImage` → `EmptyMossImageLatent` 류) 없으면
알려진 목록으로 떨어진다. 그림 크기는 16의 배수로 스냅한다 (MOSS 계열 요구사항).

#### 나머지 입력

| 입력 | 설명 |
|---|---|
| `unet_name` | `models/diffusion_models` + `models/unet` 전부 |
| `weight_dtype` | `default` / `fp8_e4m3fn` / `fp8_e4m3fn_fast` / `fp8_e5m2` |
| `clip_name`, `clip_name2` | 텍스트 인코더. 두 번째를 넣으면 자동으로 DualCLIPLoader 사용 |
| `clip_type` | 설치된 ComfyUI가 아는 CLIP 타입 전부 (wan, hunyuan_video, ltxv, cosmos, ...) |
| `vae_name`, `clip_vision_name` | VAE / CLIP Vision (WAN·SVD 계열 i2v에 필요) |
| `lora_name`, `lora_strength` | 선택. `none`이거나 강도 0이면 건너뜀 |
| `first_frame`, `last_frame` | 둘 다 선택. 끝 프레임을 주면 first↔last 보간 노드로 자동 전환 |
| `reference_image`~`3` | 선택. 참조(Ref2VA)용 — 첫 프레임이 아니라 "이런 인물/느낌으로"라는 참고 자료 |
| `duration`, `fps`, `snap_length_4n1` | 프레임 수 = duration × fps, 4n+1로 스냅 |
| `width`, `height` | 0이면 `first_frame` 크기를 그대로 사용 |
| `i2v_method` | `auto` + **설치돼 있는** i2v 노드 목록 + text_to_video |
| `i2v_method_override` | 목록에 없는 커스텀 i2v 노드 이름을 직접 입력 |

출력은 `VIDEO`, `frames`(IMAGE), `latent`.

**어떻게 모델 비종속이 되는가.** 아키텍처마다 이미지 조건부 노드가 다르고
(`WanImageToVideo`, `LTXVImgToVideo`, `HunyuanImageToVideo`, `SVD_img2vid_Conditioning`,
`CosmosImageToVideoLatent` ...) 입력 이름도 제각각이다
(`start_image` vs `init_image` vs `image`, `length` vs `video_frames`).
이 노드는 쓸 만한 값을 전부 모아 두고, 대상 노드가 **선언한 INPUT_TYPES에 맞는 것만** 골라 넘긴다.
출력도 RETURN_TYPES 기준으로 읽기 때문에, 조건부 출력이 하나든(Hunyuan)
없든(Cosmos) 알아서 나머지를 유지한다. 그래서 ComfyUI에 새 아키텍처가 추가돼도
이 팩을 고칠 필요 없이 `i2v_method` 드롭다운에 바로 나타난다.

`auto`는 **모델이 스스로 알려주는 값**을 먼저 믿는다. ComfyUI 모델은
`latent_format`에 채널 수와 차원 수(이미지 = 2, 영상 = 3)를, `diffusion_model`
클래스 이름에 아키텍처를 들고 있다. 그래서 `auto`는

1. 아키텍처 이름으로 후보를 정렬하고 (`WanModel` → Wan\*, `LTXVTransformer3D` → LTXV\*),
2. latent 형식이 모델과 **다른** 노드는 후보에서 뺀 뒤
   (SVD는 프레임을 배치 차원에 쌓아 4차원 latent를 쓰므로 영상 모델에는 안 쓴다),
3. 남은 후보가 **지금 가진 입력으로 실제 호출 가능한지** 확인한다.

`clip_type`은 아키텍처를 못 읽을 때의 보조 수단일 뿐이다.
추정이 틀리면 드롭다운에서 직접 고르면 된다.

**참조 이미지(Ref2VA)**는 노드마다 입력 이름이 제각각이라
(`reference_image`, `reference_image_2`, `ref_images` ...) 그 노드가 선언한 IMAGE
입력 중 이름에 `ref`가 든 것을 찾아 순서대로 꽂는다. 참조 입력이 없는 노드
(FL2VA 계열)에는 아무것도 넘기지 않는다. 참조가 **필수**인 노드는 참조를 연결해야
`auto` 후보가 된다.

모르는 노드는 **아키텍처 이름이 겹칠 때만** `auto` 후보가 된다
(`MiniMaxH3` ↔ `MiniMaxH3ImageToVideo`). 모양만 i2v인 아무 노드나 집으면
상관없는 걸 돌려 시간만 버린다.

모델을 불러온 직후, 인코딩을 시작하기 전에 **VAE가 모델과 맞는지** 먼저 본다.
latent 채널 수나 차원 수가 다르면 어떤 i2v 노드를 골라도 전부 터지므로, 그 자리에서
모델은 몇 채널이고 VAE는 몇 채널인지 알려 주고 멈춘다.

샘플링 직전에 i2v 노드가 만든 latent를 모델이 선언한 형식과 한 번 더 대조한다.
어긋나면 KSampler 안에서 `unpack` 같은 모양 오류로 터지는데 그 메시지로는 원인을
알 수 없어서, 그 전에 **무엇이 몇 차원·몇 채널로 다른지** 알려 주고 멈춘다.
`first_frame`을 연결하지 않으면 text-to-video로 떨어져 빈 latent로 생성한다.

**이름을 모르는 i2v 노드도 찾아낸다.** 위 목록에 없는 노드라도, 설치된 노드 중
*이미지 입력 + `vae` 입력을 받고 LATENT를 돌려주는* 모양이면 `auto`가 후보로 본다
(아는 노드가 항상 먼저). 그래서 MiniMax처럼 이 팩이 모르는 아키텍처의 전용 노드도
설치만 돼 있으면 `auto`가 집어낸다.

이 탐지는 **실행할 때만** 한다. 드롭다운(`INPUT_TYPES`)에서 전체 노드를 훑으면
ComfyUI가 UI를 띄울 때마다 그걸 돌려 로딩이 멈추기 때문이다. 그래서 모르는 노드는
드롭다운에는 안 뜨고, 직접 지정하려면 `i2v_method_override`에 이름을 적으면 된다.

**빌트인 노드가 터지면 원인을 같이 보여 준다.** ComfyUI는 커스텀 노드 안에서 난
예외를 "자체 코드에서 버그가 발생했습니다"로만 띄워 원인을 알 수 없다. 이 팩은
우리가 호출한 빌트인 노드가 실패하면 **어느 노드가 / 원래 예외가 뭐였고 / 어느
파일 몇 번째 줄에서 / 어떤 입력(텐서는 shape까지)을 넘겼는지**를 메시지에 담는다.
`unpack`·`shape` 류 오류에는 "모델과 i2v 노드가 안 맞는다"는 힌트도 붙인다.
실행 취소와 VRAM 부족 예외는 ComfyUI가 직접 처리하도록 그대로 올려보낸다.

#### 영상 + 오디오를 함께 만드는 모델

MiniMax H3처럼 한 번에 영상과 오디오를 만드는 모델은 i2v 노드가 **LATENT를 두 개**
내놓는다 (영상 24채널 / 오디오 32채널). 이 노드는 첫 번째를 영상으로 샘플링하고,
남은 것이 있으면 `audio_vae_name`(또는 `audio_vae` 소켓)의 VAE로 따로 디코딩해
`audio` 출력으로 내보낸다. `VAEDecodeAudio`가 있으면 그걸 쓰고 없으면 `VAEDecode`로
떨어진다. 오디오 VAE를 안 고르면 영상만 나오고 조용히 건너뛴다.

그 `audio` 출력을 **동영상으로 저장** 노드의 `audio` 입력에 꽂으면 소리가 들어간
mp4/webm이 된다.

VAE 채널 수가 모델 선언값과 달라도 **막지 않는다** — 영상·오디오를 함께 쓰는 모델은
다른 게 정상이기 때문이다 (콘솔에 참고 메시지만 남긴다). 반면 latent **차원 수**가
다르면(이미지 VAE ↔ 영상 모델) 확실한 불일치라서 그 자리에서 멈춘다.

### 한글 프롬프트

영상 모델의 텍스트 인코더는 대부분 영어로 학습돼 있다.
한글을 그대로 넣으면 무시되거나 엉뚱하게 해석되므로, **인코딩 직전에 영어로 번역**하는 게 확실하다.
(WAN의 UMT5처럼 다국어 인코더는 한글을 어느 정도 알아듣기도 하지만, 영어보다 결과가 불안정하다.)

**Image to Video** 노드의 `translate_prompt` 를 `off` 외의 값으로 두면 프롬프트와
네거티브를 번역한 뒤 인코딩한다. 따로 쓰고 싶으면 **프롬프트 번역** 노드를 CLIPTextEncode 앞에 끼우면 된다.
**영어로만 쓴 프롬프트는 번역기를 거치지 않고 그대로 통과**하므로 켜 두고 섞어 써도 된다.

| 백엔드 | 준비물 | 비고 |
|---|---|---|
| `argos` | `pip install argostranslate` + 언어팩 | 완전 오프라인, 키 불필요, GPU 불필요 |
| `transformers` | `pip install transformers sentencepiece` | 오프라인. opus-mt 모델 자동 다운로드 |
| `ollama` | Ollama 실행 중 | 로컬 LLM. 문맥을 살려 번역 품질이 가장 자연스럽다 |
| `deepl` | 환경변수 `DEEPL_API_KEY` | 무료 키(`:fx`)면 free 엔드포인트 자동 선택 |
| `papago` | 환경변수 `PAPAGO_CLIENT_ID`, `PAPAGO_CLIENT_SECRET` | 네이버 파파고 |
| `auto` | — | 위 순서대로 **실제로 쓸 수 있는** 것을 고름 |

**API 키는 환경변수로만 읽는다.** 노드 입력으로 받으면 워크플로 JSON에 키가 그대로 저장돼
공유할 때 새어 나가기 때문이다. `auto`는 Ollama가 정말 떠 있는지 짧게 확인한 뒤 고른다.

환경변수 몇 가지 더: `YAHWA_TRANSLATE_MODEL`(opus-mt 모델명),
`OLLAMA_HOST`(기본 `http://127.0.0.1:11434`), `YAHWA_OLLAMA_MODEL`(기본 `qwen2.5:7b`).

#### 용어집

고유명사가 번역되며 뭉개지는 걸 막는다. 한 줄에 하나씩 `한글=english`:

```
야화전=Yahwajeon
구미호=nine-tailed fox
도깨비=Dokkaebi
```

용어는 번역기에 보내기 전에 자리표시자로 바뀌었다가 번역 후 영어 값으로 복원된다.
기계번역이 자리표시자의 대소문자를 바꾸거나 공백을 끼워 넣어도 복원된다.
번역 결과는 캐시되므로 같은 프롬프트로 여러 번 돌려도 API를 다시 부르지 않는다.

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
[이미지] ─▶ Image to Video (unet/clip/vae 직접 선택) ─ VIDEO ─▶ 저장
                                                   └ frames ─▶ 동영상으로 저장 (mp4)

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
python3 comfyui_nodes/yahwajeon_video/tests/run_all.py
```

ComfyUI도 torch도 없이 돌아간다. 영상 로직은 전부 numpy고,
Image to Video 노드는 `tests/fake_comfy.py`가 흉내 낸 가짜 ComfyUI 위에서
"어떤 빌트인 노드를 어떤 인자로 호출했는지"를 검증한다.
ffmpeg가 없으면 인코딩 관련 테스트만 건너뛴다.

## 구조

```
yahwajeon_video/
├── __init__.py        NODE_CLASS_MAPPINGS (ComfyUI 진입점)
├── compat.py          torch 텐서 ↔ numpy, 저장 경로, VIDEO 타입
├── builtin.py         빌트인 노드 탐색 + 인자 자동 매칭 (모델 비종속의 핵심)
├── nodes_i2v.py       Image to Video 올인원 노드
├── translate.py       프롬프트 번역 백엔드 (argos/transformers/ollama/deepl/papago)
├── nodes_translate.py 프롬프트 번역 노드
├── imageops.py        켄번즈 / 보간 / 핑퐁 / 시트 분할 (numpy)
├── encode.py          프레임 → 동영상 파일
├── decode.py          동영상 파일 → 프레임
├── nodes_video.py     저장 / 불러오기 노드
├── nodes_frames.py    프레임 생성 노드
└── tests/test_core.py
```

ComfyUI 의존성은 `compat.py` 한 곳에만 있어서, 나머지 모듈은 일반 파이썬에서도 그대로 쓸 수 있다.
