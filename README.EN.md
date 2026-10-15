# Video Watermark Pipeline

[简体中文](README.md) · [繁體中文](README.zh-HK.md) · [English](README.EN.md)

## Contents

1. [Overview](#overview)
2. [Network architecture, embedding and extraction](#network)
3. [Shot detection and segmentation](#segments)
4. [Watermark packet](#packet)
5. [Three-layer watermark](#layers)
6. [Quick start](#quick-start)
7. [Configuration reference](#configuration)
8. [Training data, objective and historical curves](#training)
9. [Measured results](#results)
10. [Comparison gallery](#gallery)

<a id="overview"></a>

## Overview

This project adds **invisible watermarks to video**. Text, business identifiers or binary data are encoded and embedded into video pixels using a neural network that predicts amplitude-constrained RGB residuals. It supports carrying content identifiers, source references or tracking information in distributed videos, with capacity analysis, embedding, extraction, distortion testing and original-versus-watermarked comparisons. It does not draw visible text or logos; perceptibility still depends on content and measured quality.

**The neural embedding unit is a continuous frame segment within one shot.** Every video is decoded frame by frame and processed by **PySceneDetect AdaptiveDetector** to find shot transitions and produce `[start,end)` intervals. A separate planner then creates 50–200-frame units inside each shot. Long shots are split into 200-frame units; tails of at least 50 frames are retained, while shorter tails keep their original image content. Units never combine frames across shots. Even single-shot videos pass through detection. Shot detection finds boundaries; segment planning limits unit length.

Each unit carries a full 512-coded-bit packet containing headers, CRC and RS redundancy. By default the same message is repeated in all eligible units, with up to 303 secret bits. The network predicts residuals at 360P, propagates a flow-aligned temporal state through the segment, and applies the residuals at native resolution. A compute chunk of 1 does not make the method single-frame: state persists across chunks and resets at unit boundaries. Unmarked frames are still encoded into the output video and are not guaranteed byte-identical to the input.

Extraction does not require the original video. RGB and high-frequency features produce per-frame bit predictions, which are aggregated over candidate time windows before RS/CRC checks and message reconstruction. The receiver detects shots and can search sliding windows to accommodate boundary changes.

Optional MP4 metadata and private UUID container layers store directly readable copies of the same message. Both are plaintext, removable and potentially lost during transcoding; they supplement the pixel watermark. The protocol provides no encryption, signatures or authentication. Outputs include the watermarked video, optional side-by-side comparison, extraction records and evaluation reports. Implementation, configuration and measured limitations follow below.

<a id="network"></a>

## Network architecture, embedding and extraction

The model contains an **embedder and an extractor**. V4 replaces the message mapping in the V3 backbone with a local mapping; see repository-level `vwm/shot_v4.py` and `vwm/shot_v3.py`. It predicts learned residuals, rather than drawing text or directly adding a raw bit grid.

```mermaid
flowchart LR
  A[Text or bits] --> B[Packet plus CRC and RS: 512 bits]
  B --> C[Local message field: 4×8×16 to 32×8×16]
  V[Video] --> S[Shot detection and 50 to 200 frame segments]
  S --> E[360P image encoder]
  C --> E
  E --> T[Spatial attention and flow-aligned temporal state]
  T --> R[Skip-connected decoder predicts RGB residual]
  R --> W[Native texture mask and fade and MSE limit]
  W --> O[Add to original frames and encode]
  O --> X[RGB and high-frequency extractor]
  X --> Y[512 logits per frame and temporal aggregation]
  Y --> Z[RS correction and CRC check and reassembly]
```

### Neural network layers and tensor shapes

The diagrams below describe the actual video watermark network architecture, separately from the application workflow. Shapes use NCHW. B is the number of frames in one compute chunk (currently 1), T is the complete segment/window length, and H/W are native frame dimensions. The embedder example is 16:9 at 360×640; other aspect ratios use width max(8, round(W×360/H/2)×2). The extractor stays at native resolution.

```mermaid
flowchart TB
 subgraph E["Embedder: learned RGB residual"]
  X["RGB x: B×3×360×640"] --> S1["s1: C(3,48,2) + R(48) → B×48×180×320"]
  S1 --> S2["s2: C(48,96,2) + R(96) → B×96×90×160"]
  S2 --> S3["s3: C(96,192,2) + R(192) → B×192×45×80"]
  M["bits: 512 → signed → 1×4×8×16"] --> LM["Conv1×1 4→32 / SiLU / Conv1×1 32→32"]
  LM --> MF["Bilinear + broadcast → B×32×45×80"]
  S3 --> CAT["Concat: B×224×45×80"]
  MF --> CAT
  CAT --> I["C(224,256,1) + R(256)×2 → B×256×45×80"]
  I --> AT["Pool4×8 → B×32×256 / LayerNorm / MHA 8 heads"]
  AT --> ADD["Reshape + bilinear + feature residual add"]
  I --> ADD
  ADD --> ST["Flow warp + learned gate → B×256×45×80"]
  PREV["Previous state: 1×256×45×80; flow + reliability"] --> ST
  ST --> D2["Upsample + s2 + message: 384 channels / C(384,128,1) + R(128)"]
  S2 --> D2
  MF --> D2
  D2 --> D1["Upsample + s1: 176 channels / C(176,64,1) + R(64)"]
  S1 --> D1
  D1 --> HEAD["Conv3×3 64→3 → upsample / subtract AvgPool31 / tanh"]
  D1 --> AMP["Conv3×3 64→1 → upsample / 0.1 + 0.9 sigmoid"]
  HEAD --> OUT["0.025 × tanh(raw) × amplitude: B×3×360×640"]
  AMP --> OUT
 end
```

```mermaid
flowchart TB
 subgraph D["Extractor: native-resolution RGB to 512 logits"]
  X["RGB: B×3×H×W"] --> HI["RGB − AvgPool17: B×3×H×W"]
  X --> CAT["Concat RGB + high-pass: B×6×H×W"]
  HI --> CAT
  CAT --> N1["C(6,48,2) + R(48) → B×48×H1×W1"]
  N1 --> N2["C(48,96,2) + R(96) → B×96×H2×W2"]
  N2 --> N3["C(96,192,2) + R(192) → B×192×H3×W3"]
  N3 --> N4["C(192,256,2) + R(256)×2 → B×256×H4×W4"]
  N4 --> RED["Conv1×1 256→4 / AdaptiveAvgPool8×16 / Flatten → B×512"]
  RED --> ALL["Concatenate all chunks → T×512"]
  ALL --> TEMP["Transpose → 1×512×T / depthwise Conv1d k3 p1 / transpose + residual → T×512"]
  TEMP --> CONF["Linear512→512 / softmax over T → T×512"]
  TEMP --> ID["Identity: T×512 logits"]
  CONF --> SUM["Weighted sum over T → 512 logits / threshold 0 → 512 bits"]
  ID --> SUM
 end
```

| Module | Input | Layers / operation | Output |
|---|---|---|---|
| message | 512 → 1×4×8×16 | Conv2d(4,32,1) → SiLU → Conv2d(32,32,1) | 1×32×8×16 |
| s1 | B×3×360×640 | C(3,48,2) → R(48) | B×48×180×320 |
| s2 | B×48×180×320 | C(48,96,2) → R(96) | B×96×90×160 |
| s3 | B×96×90×160 | C(96,192,2) → R(192) | B×192×45×80 |
| inject + body | B×224×45×80 | C(224,256,1) → R(256) → R(256) | B×256×45×80 |
| attention | B×256×45×80 | AdaptiveAvgPool(4,8) → tokens → LayerNorm(256) → MHA(256,8) | B×32×256 → B×256×45×80 |
| gate / state | 1×512×45×80 | Conv2d(512,256,1) → sigmoid; warp / mask / FPS gate | 1×256×45×80 |
| d2 | B×384×90×160 | C(384,128,1) → R(128) | B×128×90×160 |
| d1 | B×176×180×320 | C(176,64,1) → R(64) | B×64×180×320 |
| head | B×64×180×320 | Conv2d(64,3,3,p=1) → bilinear → high-pass31 → tanh | B×3×360×640 |
| strength | B×64×180×320 | Conv2d(64,1,3,p=1) → bilinear → sigmoid | B×1×360×640 |
| extractor.net[0:2] | B×6×H×W | C(6,48,2) → R(48) | B×48×H1×W1 |
| extractor.net[2:4] | B×48×H1×W1 | C(48,96,2) → R(96) | B×96×H2×W2 |
| extractor.net[4:6] | B×96×H2×W2 | C(96,192,2) → R(192) | B×192×H3×W3 |
| extractor.net[6:9] | B×192×H3×W3 | C(192,256,2) → R(256) → R(256) | B×256×H4×W4 |
| extractor.reduce | B×256×H4×W4 | Conv2d(256,4,1) | B×4×H4×W4 |
| pool + flatten | B×4×H4×W4 | AdaptiveAvgPool(8,16) → Flatten | B×512 |
| temporal | 1×512×T | Conv1d(512,512,k=3,p=1,groups=512) + residual | 1×512×T |
| confidence | T×512 | Linear(512,512) → Softmax(dim=0) | T×512 |
| bits + aggregation | T×512 | Identity; sum(confidence × logits, dim=0) | 512 |

The gate runs sequentially per frame: concatenate current and warped previous 256-channel state, then g=sigmoid(gate)^(30/fps)×reliability×valid; state=(1−g)×current+g×aligned. The first frame initializes the state directly. Flow is a non-neural Farneback input with 2 channels and reliability has 1 channel; both are resized to the bottleneck. State persists across compute chunks and resets at segment boundaries. The d2 concatenation is 256+96+32=384 channels; d1 is 128+48=176. After the neural residual, native-size interpolation, texture masking, fade envelope, MSE limiting and RGB addition produce T×3×H×W. These are deterministic operations outside the learned decoder. Parameters: embedder 5,274,468; extractor 4,155,124; total 9,429,592.

**Embedding:** map 512 bits to ±1 and reshape to 4×8×16. Two 1×1 convolutions (4→32→32, SiLU between them) create a local message field. Three stride-2 RGB convolution/residual stages use 48→96→192 channels. Message concatenation is projected to 256 channels, followed by residual blocks and 8-head attention over pooled 4×8 tokens. Farneback flow, estimated at height at most 180, aligns the previous state; reliability masks and learned gates fuse it with current features.

A skip-connected decoder (128→64 channels) predicts RGB residuals and strength. Low-frequency suppression and tanh bound the residual; it is upsampled to native size, weighted by texture and an approximately0.15s segment-edge fade, then only scaled down to a whole-segment MSE budget before addition and [0,1] clipping. The configured38dB budget is before encoding, not a guarantee for every encoded frame. Networks use BF16; residual processing and aggregation use FP32. Chunk=1 controls compute batches, while state spans the segment and resets at segment boundaries.

**Extraction:** concatenate native-resolution RGB with its high-pass component (`RGB−17×17 mean filter`) into 6 channels. Four stride-2 convolution/residual stages (48→96→192→256) feed a 1×1 projection to 4 channels, then adaptive 8×16 pooling produces 512 per-frame logits in the same ordering as the message field. A depthwise temporal Conv1d (kernel 3) residual and learned per-bit confidence softmax across time aggregate the entire candidate window. Threshold logits at 0, then apply RS, CRC, protocol checks and reassembly.

<a id="segments"></a>

## Shot detection and segmentation

Every video, including a single-shot video, is decoded through PyAV and passed through PySceneDetect AdaptiveDetector first. Defaults: adaptive_threshold=3, min_content_val=15, window_width=2, min_scene_len=1, downscale=2. Intervals are zero-based `[start,end)`. Each shot is handled independently: 50–200 frames form one unit; longer shots split at 200; tails≥50 are retained, tails<50 remain in the output without embedding. No cross-shot joining. Examples: 49→no unit ; 250→200+50 ; 449→200+200 with 49 unchanged frames.

By default every eligible unit repeats the same complete message, at most 303 secret bits. With `repeat_message=false`, successive units carry successive packets and unused units remain unmarked. Receiver fallback windows may cross detected cuts to handle false detections; this does not permit cross-shot embedding at the sender.

<a id="packet"></a>

## Watermark packet:

A packet is a protocol data frame, not one video image frame. A whole segment carries one packet.

| Field | Bits | Meaning |
|---|---:|---|
| Magic |12| Default 0xA73 |
| Encoding |4|0=Data,1=UTF-8,2=GBK,3=ASCII,4=UTF-16LE without BOM|
| Message ID |16|Short BLAKE2s digest of encoding, bit length and content; not a signature|
| Packet index |8|Zero-based|
| Packet count |8|1–255|
| Data |304|Message fragment and final terminator/padding|
| CRC32 |32|Covers the first 44 bytes|
| RS parity |128|16 parity bytes; shortened RS(64,48), GF(256)|
| **Total** |**512**|**16 header + 336 payload area + 32 CRC + 128 RS**|

Append one `1` terminator to the entire message, then zero-pad to a multiple of 304 bits. No separate length field is stored. Removing padding and the terminator after reassembly preserves original trailing zeros: one packet carries at most 303 secret bits, N packets at most 304N−1. Fields use MSB-first/network byte order, except UTF-16 text bytes are LE. RS corrects up to 8 unknown erroneous bytes, not arbitrary 128 bit errors. CRC/ECC provide error checking/correction, not encryption or authentication.

File layers use UTF-8 JSON rather than 512-bit packets: version, message_id, encoding, text, bits. The UUID box contains a 4-byte size, 4-byte `uuid` type, 16-byte fixed UUID and the same JSON. Both store the complete message; the combined embedding entry still enforces neural-layer capacity.

<a id="layers"></a>

## Three-layer watermark

1. Neural residual embedding in video pixels: 512 coded bits, with a payload of 303 secret bits per segment. The maximum video payload capacity is `304*N-1`, where N is the number of video segments.
2. MP4 `vwm_payload` metadata: embeds secret information in video metadata, including the version, identifier, text and exact bit string.
3. Custom UUID container: embeds secret information in the binary video file, appended to the end to preserve media offsets; no raw text is inserted before the file header.

The two file-layer embedding switches are independent. Extraction always checks both layers and explicitly reports conflicts. `file_layers.json` is not included in neural accuracy.

```text
Pipeline/
  pipeline.py  run.sh  config.yaml  requirements.txt
  weights/     core/   training/    configs/
  tools/       tests/  docs/        test_dataset/
```

<a id="quick-start"></a>

## Quick start

Python 3.11+, PyTorch, PyAV/FFmpeg, OpenCV, PySceneDetect, Reed-Solomon. Linux/CUDA tested; CPU supported. Set `VWM_BASE_PYTHON` to your existing PyTorch Python before running setup. Install dependencies from `requirements.txt`; keep the repository-level `vwm/` package alongside `Pipeline/`.

```bash
cd Pipeline
./setup.sh
./run.sh embed input.mp4 --bits 101001 --comparison --output demo
./run.sh extract demo/watermarked.mp4 --output recovered
./run.sh extract demo/watermarked.mp4 --file-only --output file-recovered
./run_tests.sh
```

```yaml
model:
  checkpoint: weights/final_weights.pt
file_watermark:
  metadata: true
  uuid: true
```

<a id="configuration"></a>

## Configuration reference

The filename is lowercase `config.yaml`. Values below reflect the current configuration. `model.checkpoint`, `output.folder` and `testing.valid_folder` resolve relative to the selected YAML directory; CLI paths resolve relative to the working directory. Example: `./run.sh --config config.yaml --device cpu embed input.mp4 --bits 101001`.

Model settings such as 360P, BF16, flow, fading and the 38dB budget come from the checkpoint config, not arbitrary overrides in this YAML. File-layer switches control embedding only; extraction still checks both layers. `extract --file-only` skips the neural model. Configuration changes do not rerun tests or update published accuracy.

### `model`

| Key | Current value | Meaning |
|---|---|---|
| `model.checkpoint` | `weights/final_weights.pt` | Checkpoint file; strict model loading, path relative to this YAML. |
| `model.device` | `auto` | auto/cpu/cuda; auto selects CPU if CUDA is unavailable, other non-desktop compute processes exist, or probing fails. |
| `model.chunk_frames` | `1` | Frames per compute chunk; must match checkpoint chunk (currently 1), not segment length. |
| `model.cpu_threads` | `4` | PyTorch CPU thread count. |
| `model.cuda_memory_fraction` | `0.8` | PyTorch CUDA allocator fraction in (0,1]; not a total system-memory limit. |

### `scene`

| Key | Current value | Meaning |
|---|---|---|
| `scene.detector` | `adaptive` | adaptive uses AdaptiveDetector; content is supported. Keep adaptive for current training parity; no fade detector. |
| `scene.threshold` | `27.0` | Content difference threshold used only by the content detector. |
| `scene.adaptive_threshold` | `3.0` | Adaptive cut threshold relative to the local baseline. |
| `scene.min_content_val` | `15.0` | Minimum content difference for an adaptive cut. |
| `scene.window_width` | `2` | Adaptive local baseline window half-width in frames. |
| `scene.min_scene_len` | `1` | Detector minimum shot length; loader requires 1. Short shots are filtered later by planning. |
| `scene.downscale` | `2` | Detection-only downscale factor; 2 approximately halves both dimensions, without changing output resolution. |

### `embedding`

| Key | Current value | Meaning |
|---|---|---|
| `embedding.min_frames` | `50` | Inclusive minimum after guards, currently 50; retain the validated 50–200 range. |
| `embedding.max_frames` | `200` | Inclusive maximum frames per embedding unit, currently 200. |
| `embedding.multiple_per_long_shot` | `true` | true splits long shots; false uses only the first max_frames frames of each long shot. |
| `embedding.embed_tail` | `true` | Retain a sufficiently long tail after splitting a long shot; shorter tails are never embedded. |
| `embedding.boundary_guard_frames` | `0` | Nonnegative guard frames excluded at each end of each shot, reducing eligible intervals. |
| `embedding.repeat_message` | `true` | true repeats the same message across multiple embedding segments in one video, up to 303 secret bits; false embeds different information in different segments, up to 255 segments and 304N−1 bits in total. |
| `embedding.default_encoding` | `UTF-8` | Default text encoding: UTF-8, GBK, ASCII or UTF-16; --encoding overrides it. |

### `protocol`

| Key | Current value | Meaning |
|---|---|---|
| `protocol.magic` | `0xA73` (2675) | 12-bit protocol marker; sender and receiver must agree. Not a password or key. |

### `extraction`

| Key | Current value | Meaning |
|---|---|---|
| `extraction.sliding_fallback` | `true` | Add offset and global sliding windows beyond planned windows; may cross detected cuts, extraction only. |
| `extraction.window_lengths` | `[50, 100, 150, 200]` | Sliding-window lengths; min/max are also included and out-of-range lengths are excluded. |
| `extraction.stride_frames` | `25` | Global sliding-window stride; smaller values increase candidates and runtime. |
| `extraction.boundary_offsets` | `[-10, -5, 5, 10]` | Frame offsets shifting both ends of planned windows to search boundary deviations. |
| `extraction.max_candidates` | `20000` | Maximum candidate windows; exceeding this raises an error rather than silently truncating. |
| `extraction.min_confirmations` | `1` | Confirmation windows required per identical packet index/content; overlapping windows are not independent evidence. |

### `output`

| Key | Current value | Meaning |
|---|---|---|
| `output.folder` | `test_dataset/output` | Parent output directory when --output is absent, relative to this YAML. |
| `output.crf` | `18` | Watermarked video H.264 CRF, default 18; lower typically improves quality and increases size. |
| `output.preset` | `fast` | H.264 encoder speed preset, default fast. |
| `output.preserve_audio` | `true` | Copy source audio streams without re-encoding when enabled. |

### `testing`

| Key | Current value | Meaning |
|---|---|---|
| `testing.valid_folder` | `test_dataset/valid` | Recursive test input directory, relative to this YAML; --valid overrides it. |
| `testing.text` | `视频水印 Pipeline test.` | Default test message; does not replace the required message argument of ordinary embed. |
| `testing.encoding` | `UTF-8` | Text encoding for test messages. |
| `testing.bits` | `null` | When non-null, a 0/1 string overriding testing.text. |
| `testing.fill_capacity` | `false` | Test-only: fill capacity with reproducible random Data, overriding text/bits; ordinary embed is unaffected. |
| `testing.random_seed` | `20261008` | Capacity-fill seed combined with each relative video path to derive per-video random bits. |
| `testing.reencode_crf` | `23` | H.264 CRF for reencoding, also used for reencoding the half-resolution variant. |
| `testing.half_crf` | `18` | Initial encoding CRF after resizing both dimensions to 50%. |
| `testing.negative_control` | `true` | Extract from unmarked originals to record false message acceptance. |

### `file_watermark`

| Key | Current value | Meaning |
|---|---|---|
| `file_watermark.metadata` | `true` | Enable plaintext JSON embedding in MP4 vwm_payload metadata. |
| `file_watermark.uuid` | `true` | Enable private UUID box embedding via a legal appended box, not a raw prefix before the file header. |

<a id="training"></a>

## Training data, objective and historical curves

| Stage | Training data | Eligible source frames / epoch | Epochs / steps | Frame exposures | Learning rate |
|---|---|---:|---:|---:|---:|
| From scratch | 200 REDS sequences, 100 frames each; separate 40 validation/30 test sequences |20,000|40 / 8,000|800,000|1e-4|
| Multi-domain fine-tune |770 train videos,757 eligible,879 segments|102,210|3 / 2,637|306,630|1e-5|

Fine-tune training segments: sfv_hdr 507, hunyuan_i2v 40, reds 240, synthesis 92. The 13 videos without eligible segments remain in the manifest. Fine-tune test has 99 videos, 98 eligible, 123 segments; epoch validation uses 10 videos/12 segments selected from that same test set. Validation and final test overlap. Repeated frame exposures are not additional independent data.

Fine-tuning starts at the earlier run's epoch 35, not epoch 40; these are not one continuous 43-epoch run. The model has 9,429,592 parameters: 5,274,468 embedder and4,155,124 extractor.

### Training objective

```text
L = BCE + lambda * (0.03*MSE + 0.15*LOW + 0.03*FLAT + 0.10*FLOW + 0.002*SCREEN + 0.02*GAIN) / 10^(-38/10)
```

BCE supervises 512 coded-bit logits after attacks. MSE measures RGB residual energy; LOW penalizes residuals pooled at scales 8/16/32; FLAT penalizes smooth regions more strongly. FLOW measures flow-aligned residual differences, SCREEN fixed-coordinate differences, and GAIN changes in residual RMS. Temporal terms scale by (fps/30)^2. Scratch curriculum lambda takes 0/0.25/0.5/0.75/1; fine-tuning fixes it at 1. Quantization/codec attacks use straight-through estimation; gradient norm is clipped to 5. Metadata and UUID have no neural loss; no GAN or LPIPS objective is used.

### Training logs

Mean loss from fine-tune epoch 1 to 3: 0.29012→0.16842; BCE: 0.22742→0.10037; training 512-coded-bit accuracy: 91.39%→96.50%; PSNR: 43.86→43.42 dB. Accuracy improves alongside changes in quality; training accuracy is not secret-payload accuracy.

![scratch_training](docs/training_history/scratch_training.png)

![finetune_training](docs/training_history/finetune_training.png)

![quality_loss_components](docs/training_history/quality_loss_components.png)

![validation_quality](docs/training_history/validation_quality.png)

<a id="results"></a>

## Measured results

Each test video receives its own reproducible random 303-bit message, repeated in every eligible segment.

Secret-payload accuracy is scored using known sender windows: RS correction is attempted first; if it fails, the raw payload is scored, and CRC failure does not zero the score. Blind exact-message success and file-layer reading are reported separately. Encoded is H.264 CRF18; Reencoded adds CRF23; Half scales both dimensions to 50% and encodes at CRF18; Half+reencoded adds another CRF23 encoding. These definitions differ from training tensor distortions.

| Video | Encoded | Reencoded | Half | Half + reencoded | PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| -219zzTflXE.mp4 | 100.0000% | 100.0000% | 88.1188% | 83.1683% | 38.31 |
| 009.mp4 | 100.0000% | 100.0000% | 100.0000% | 96.6997% | 39.95 |
| 019_r2v_00001_.mp4 | 100.0000% | 100.0000% | 92.5193% | 88.5589% | 40.68 |
| 026.mp4 | 100.0000% | 100.0000% | 100.0000% | 92.0792% | 39.46 |
| 047_t2v_00001_.mp4 | 100.0000% | 100.0000% | 99.3399% | 93.3993% | 41.62 |
| 048_t2v_00001_.mp4 | 95.4895% | 95.2695% | 87.6788% | 85.5886% | 38.75 |
| SDR_Animal_01ld.mp4 | 95.0495% | 95.8746% | 94.3894% | 93.3993% | 38.42 |
| SDR_Cooking_47s5.mp4 | 95.0495% | 95.7096% | 96.0396% | 96.0396% | 39.08 |
| **Weighted total** | 98.1078% | 98.2178% | 94.1034% | 90.4950% | — |

PSNR compares decoded original and watermarked videos over all frames, including unmodified frames. Temporal quality gates were not measured in this run; the historical full test did not pass every temporal gate either. Metadata and UUID embedding is plaintext and unsigned; it can be modified or removed and may be lost during transcoding. It does not guarantee authenticity or general robustness.

<a id="gallery"></a>

## Comparison gallery

Left: original. Right: encoded watermarked video. Click a preview to open/download the MP4. GitHub inline playback depends on hosting; relative repository links are not guaranteed to play inline.

### -219zzTflXE.mp4

[![-219zzTflXE.mp4](test_dataset/output/release_20261015_113145/000_-219zzTflXE/preview.jpg)](test_dataset/output/release_20261015_113145/000_-219zzTflXE/embed/comparison.mp4)

[MP4](test_dataset/output/release_20261015_113145/000_-219zzTflXE/embed/comparison.mp4)

### 009.mp4

[![009.mp4](test_dataset/output/release_20261015_113145/001_009/preview.jpg)](test_dataset/output/release_20261015_113145/001_009/embed/comparison.mp4)

[MP4](test_dataset/output/release_20261015_113145/001_009/embed/comparison.mp4)

### 019_r2v_00001_.mp4

[![019_r2v_00001_.mp4](test_dataset/output/release_20261015_113145/002_019_r2v_00001_/preview.jpg)](test_dataset/output/release_20261015_113145/002_019_r2v_00001_/embed/comparison.mp4)

[MP4](test_dataset/output/release_20261015_113145/002_019_r2v_00001_/embed/comparison.mp4)

### 026.mp4

[![026.mp4](test_dataset/output/release_20261015_113145/003_026/preview.jpg)](test_dataset/output/release_20261015_113145/003_026/embed/comparison.mp4)

[MP4](test_dataset/output/release_20261015_113145/003_026/embed/comparison.mp4)

### 047_t2v_00001_.mp4

[![047_t2v_00001_.mp4](test_dataset/output/release_20261015_113145/004_047_t2v_00001_/preview.jpg)](test_dataset/output/release_20261015_113145/004_047_t2v_00001_/embed/comparison.mp4)

[MP4](test_dataset/output/release_20261015_113145/004_047_t2v_00001_/embed/comparison.mp4)

### 048_t2v_00001_.mp4

[![048_t2v_00001_.mp4](test_dataset/output/release_20261015_113145/005_048_t2v_00001_/preview.jpg)](test_dataset/output/release_20261015_113145/005_048_t2v_00001_/embed/comparison.mp4)

[MP4](test_dataset/output/release_20261015_113145/005_048_t2v_00001_/embed/comparison.mp4)

### SDR_Animal_01ld.mp4

[![SDR_Animal_01ld.mp4](test_dataset/output/release_20261015_113145/006_SDR_Animal_01ld/preview.jpg)](test_dataset/output/release_20261015_113145/006_SDR_Animal_01ld/embed/comparison.mp4)

[MP4](test_dataset/output/release_20261015_113145/006_SDR_Animal_01ld/embed/comparison.mp4)

### SDR_Cooking_47s5.mp4

[![SDR_Cooking_47s5.mp4](test_dataset/output/release_20261015_113145/007_SDR_Cooking_47s5/preview.jpg)](test_dataset/output/release_20261015_113145/007_SDR_Cooking_47s5/embed/comparison.mp4)

[MP4](test_dataset/output/release_20261015_113145/007_SDR_Cooking_47s5/embed/comparison.mp4)
