# 视频水印 Pipeline

[简体中文](README.md) · [繁體中文](README.zh-HK.md) · [English](README.EN.md)

## 目录

1. [项目介绍](#overview)
2. [网络架构与嵌入提取](#network)
3. [视频镜头与切片](#segments)
4. [嵌入数据帧](#packet)
5. [三层水印](#layers)
6. [快速开始](#quick-start)
7. [配置项说明](#configuration)
8. [训练数据量、损失与历史曲线](#training)
9. [实测结果](#results)
10. [对比视频展示](#gallery)

<a id="overview"></a>

## 项目介绍

本项目用于给视频添加**不可见水印**：将文本、业务编号或二进制信息编码后，通过神经网络生成幅度受约束的 RGB 残差，嵌入视频画面。它适合为分发视频携带内容标识、来源编号或追踪信息，并提供嵌入、容量分析、消息提取、扰动测试和原始/水印视频对比输出。画面不叠加可见文字或 Logo；可见性仍需结合内容和画质指标检查，不能保证所有视频都完全无感。

**网络的嵌入单位是一段连续、属于同一镜头的帧片段**, 系统先逐帧解码每个视频，使用 **PySceneDetect AdaptiveDetector** 检测镜头切换，得到 `[start,end)` 镜头区间，再在每个镜头内规划50–200帧的嵌入单元。长镜头默认按200帧切分；尾段达到50帧才嵌入，不足50帧保留原始画面内容，不跨镜头拼接。即使是一镜到底的视频，也先经过镜头检测。PySceneDetect负责找切换边界，后续分段器负责限制单元长度，二者不是同一个步骤。

每个单元承载完整的512编码比特包（包含协议头、CRC和RS纠错）；默认在各合格单元重复同一消息，最多303秘密比特。网络在360P生成残差，结合光流对齐状态在片段内逐帧传播信息，再将残差应用到原生分辨率画面。计算chunk=1并不代表只使用一帧：时序状态跨chunk保留，在单元边界重置。未嵌入帧仍经过输出视频编码，因此不承诺与输入逐字节相同。

提取时无需原始视频：从水印视频的RGB和高频分量预测逐帧比特，再对候选时间窗口聚合并进行RS/CRC校验与消息重组。接收端先检测镜头，并可滑窗搜索以应对边界变化。

除画面层外，还可独立开启MP4元数据和私有UUID容器两层，保存可直接读取的同一消息。这两层为明文、可移除，转码可能丢失，不替代画面水印；当前协议也不提供加密、签名或身份认证。项目输出包括水印视频、可选左右对比视频、提取记录和评估报告。下文提供实现细节、配置说明与实测边界。

<a id="network"></a>

## 网络架构与嵌入提取

模型由**嵌入网络与提取网络**组成。V4在V3骨干上使用局部消息映射；具体实现见仓库根目录`vwm/shot_v4.py`和`vwm/shot_v3.py`。不是将文本直接画在图像上，也不是把原始比特网格直接加到画面。

```mermaid
flowchart LR
  A[文本或比特串] --> B[分包与CRC及RS编码: 512 bit]
  B --> C[局部消息映射: 4×8×16 → 32×8×16]
  V[原始视频] --> S[镜头检测与50至200帧分段]
  S --> E[360P图像编码器]
  C --> E
  E --> T[空间注意力与光流对齐时序状态]
  T --> R[跳跃连接解码器生成RGB残差]
  R --> W[原生尺寸纹理掩码与淡入淡出及MSE限制]
  W --> O[原帧加残差并编码输出]
  O --> X[RGB与高频分量提取网络]
  X --> Y[逐帧512 logits与时序加权聚合]
  Y --> Z[RS纠错与CRC检查及消息重组]
```

### 神经网络层级架构与张量维度

以下两张图独立展示实际视频水印网络架构，区别于业务流程图。维度采用 NCHW；B 为一次计算的帧数（当前 chunk=1），T 为完整片段/候选窗口帧数，H/W 为原生画面高宽。嵌入图以 16:9 的 360×640 为例；其他比例的宽度为 max(8, round(W×360/H/2)×2)。提取网络直接处理原生尺寸。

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

| 模块 | 输入维度 | 层 / 运算 | 输出维度 |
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

门控逐帧执行：当前特征与光流对齐的上一帧状态各256通道，拼接后计算 g=sigmoid(gate)^(30/fps)×可靠性掩码×有效性掩码；state=(1−g)×current+g×aligned。第一帧直接初始化状态。光流是非神经网络 Farneback 计算的2通道输入，可靠性为1通道，均缩放至瓶颈尺寸；状态跨计算 chunk 连续，在片段边界重置。d2 拼接通道为256+96+32=384，d1为128+48=176。网络残差经过原生尺寸上采样、纹理掩码、淡入淡出、MSE限幅和原帧相加后输出 T×3×H×W；这些是解码器之外的确定性运算。参数量：嵌入网络5,274,468，提取网络4,155,124，合计9,429,592。

**嵌入网络:** 512比特映射至±1，重排为4×8×16，通过两个1×1卷积（4→32→32，中间SiLU）得到局部消息场。RGB编码器由三阶段步长2卷积和残差块组成，通道48→96→192；拼接消息场后投影到256通道，经过残差块及8头注意力（4×8池化token）。Farneback光流在最高180像素高度估计运动，结合可靠性掩码对齐上一帧状态，以学习门控融合当前特征。

解码器融合跳跃连接和消息特征，通道128→64，预测RGB残差与强度图；抑制低频偏移后，以`tanh`限制幅值。残差放大到原生尺寸，再乘纹理掩码与约0.15秒的单元边缘淡入淡出包络，按整个单元的MSE预算只缩小、不放大残差，最后与原帧相加并裁剪到[0,1]。当前预算对应编码前38 dB，不保证编码后每帧都达到38 dB。BF16用于网络，残差处理和聚合使用FP32；chunk=1只控制计算批次，时序状态在整个单元内连续，在单元边界重置。

**提取网络:** 原生尺寸RGB与`RGB−17×17均值滤波`高频分量拼成6通道，经过四阶段步长2卷积和残差块（48→96→192→256）。1×1卷积输出4通道，自适应池化至8×16，按与消息相同的顺序得到每帧512个logits。整个候选窗口通过逐通道时序Conv1d（核3）残差连接、可学习置信度沿时间softmax加权，得到512个最终logits，以0为阈值判比特，再执行RS、CRC、协议校验和重组。

<a id="segments"></a>

## 视频镜头与切片

每个视频（包括一镜到底）都先用PyAV逐帧解码，交给PySceneDetect AdaptiveDetector。默认adaptive_threshold=3、min_content_val=15、window_width=2、min_scene_len=1、downscale=2，镜头区间使用零基半开区间`[start,end)`。然后独立处理每个镜头：50–200帧直接作为单元；长镜头按200帧切分；尾段≥50帧保留，<50帧不嵌入但仍保留在输出视频中。禁止跨镜头合并。例：49→无单元，250→200+50，449→200+200，最后49帧保持原画面。

默认每个合格单元重复同一完整消息，容量303秘密比特。关闭`repeat_message`后，按单元依次分包，剩余单元不嵌入。接收端额外滑窗可跨检测边界以应对误切，仅用于提取搜索，不改变发送端不跨镜头嵌入的规则。

<a id="packet"></a>

## 嵌入数据帧：

这里的“数据帧”是水印协议包，不是单张视频图像帧；一个包由整个视频单元共同承载。

| 字段 | 比特 | 说明 |
|---|---:|---|
| Magic | 12 | 默认0xA73 |
| 编码标记 | 4 | 0=Data，1=UTF-8，2=GBK，3=ASCII，4=UTF-16LE无BOM |
| 消息ID | 16 | 对编码、位长及内容计算BLAKE2s短摘要；不是安全签名 |
| 分包索引 | 8 | 从0开始 |
| 分包总数 | 8 | 1–255 |
| 数据区 | 304 | 消息片段及最终结束位/补零 |
| CRC32 | 32 | 覆盖前44字节 |
| RS校验 | 128 | 16校验字节，缩短RS(64,48)，GF(256) |
| **合计** | **512** | **16头部 + 336载荷区 + 32 CRC + 128 RS** |

整条消息末尾只添加一个`1`结束位，再补0至304比特的整数倍；不单独存储长度，重组后去掉补零和结束位，因此单包最多303秘密比特，N包最多304N−1比特。协议按MSB-first/大端排列（UTF-16文本本身为LE）；RS可纠正最多8个未知位置的错误字节，并非任意128个比特错误。CRC/ECC是纠错检错，不提供加密或身份认证。

文件层不复用512比特包：元数据保存UTF-8 JSON（version、message_id、encoding、text、bits）；UUID box由4字节大小、4字节`uuid`类型、16字节固定UUID和相同JSON组成。两层均保留完整消息，不受单个box的512比特限制；当前联合嵌入入口仍受画面层容量约束。

<a id="layers"></a>

## 三层水印

1. 画面网络残差嵌入层：512编码比特，每片段载荷为303秘密比特，视频最大载荷容量为`304*N-1`, N 为视频分段数量。
2. MP4 `vwm_payload`元数据层：在视频元数据内加入秘密信息，版本、编号、文本及精确比特串。
3. 自定义UUID容器层：在视频二进制文件内嵌入秘密信息，追加到视频文件末尾以保留媒体偏移，不在文件头前插入裸文本。

两个文件层嵌入开关独立；提取总是检查两层，冲突明确报告。`file_layers.json`不计入网络精度。

```text
Pipeline/
  pipeline.py  run.sh  config.yaml  requirements.txt
  weights/     core/   training/    configs/
  tools/       tests/  docs/        test_dataset/
```

<a id="quick-start"></a>

## 快速开始

依赖Python 3.11+、PyTorch、PyAV/FFmpeg、OpenCV、PySceneDetect和Reed-Solomon。已验证Linux/CUDA，也支持CPU。安装前将VWM_BASE_PYTHON设为已有PyTorch环境的Python；依赖见requirements.txt，仓库根目录的vwm/必须与Pipeline/并列保留。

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

## 配置项说明

实际文件名为小写 `config.yaml`。以下为当前配置值，三个路径项 `model.checkpoint`、`output.folder`、`testing.valid_folder` 相对所选YAML文件目录解析；命令行路径相对当前工作目录。可用 `./run.sh --config config.yaml --device cpu embed input.mp4 --bits 101001` 选择配置并覆盖设备。

360P、BF16、光流、淡入淡出和38dB预算等模型设置来自checkpoint内的config，不是本YAML可任意覆盖的参数。两个文件层开关仅控制嵌入，提取仍检查两层；`extract --file-only`跳过神经网络。修改配置不会自动重测或刷新已发表的精度。

### `model`

| 配置项 | 当前值 | 说明 |
|---|---|---|
| `model.checkpoint` | `weights/final_weights.pt` | 网络权重文件；严格加载模型参数，路径相对本YAML。 |
| `model.device` | `auto` | auto/cpu/cuda；auto在无CUDA、存在其他非桌面计算进程或查询失败时选择CPU。 |
| `model.chunk_frames` | `1` | 计算批次帧数，必须与checkpoint内chunk一致；当前为1，不能作为片段长度调整。 |
| `model.cpu_threads` | `4` | PyTorch CPU线程数。 |
| `model.cuda_memory_fraction` | `0.8` | CUDA运行时PyTorch分配器比例上限，范围(0,1]；不是系统总内存上限。 |

### `scene`

| 配置项 | 当前值 | 说明 |
|---|---|---|
| `scene.detector` | `adaptive` | adaptive默认使用AdaptiveDetector；可选content；当前训练对齐配置应保留adaptive，不检测渐变淡入淡出。 |
| `scene.threshold` | `27.0` | 仅content检测器使用的内容差异阈值。 |
| `scene.adaptive_threshold` | `3.0` | 相对于局部基线的镜头切换阈值。 |
| `scene.min_content_val` | `15.0` | AdaptiveDetector判定切换所需最低内容差异。 |
| `scene.window_width` | `2` | AdaptiveDetector局部基线窗口半宽（帧）。 |
| `scene.min_scene_len` | `1` | 检测器最短镜头长度，加载器要求固定1；短镜头在后续规划过滤。 |
| `scene.downscale` | `2` | 仅检测图像的缩小倍数，2表示宽高各约一半，不改变输出分辨率。 |

### `embedding`

| 配置项 | 当前值 | 说明 |
|---|---|---|
| `embedding.min_frames` | `50` | 边界保护后最少帧数（含），当前50；保留已验证的50–200范围。 |
| `embedding.max_frames` | `200` | 每个嵌入单元最多帧数（含），当前200。 |
| `embedding.multiple_per_long_shot` | `true` | true对长镜头连续切分；false每个长镜头只取开头至多max_frames帧。 |
| `embedding.embed_tail` | `true` | 长镜头多段切分后，是否保留达到min_frames的尾段；不足最小值仍不嵌入。 |
| `embedding.boundary_guard_frames` | `0` | 每个镜头两端各排除的帧数，非负；缩减可嵌入区间。 |
| `embedding.repeat_message` | `true` | true为在同一视频多嵌入片段中重复嵌入同一消息，最多303秘密比特；false为在不同嵌入片段中嵌入不同信息，最多255段，总容量304N−1比特。 |
| `embedding.default_encoding` | `UTF-8` | 嵌入文本默认编码；可用UTF-8、GBK、ASCII、UTF-16，命令行--encoding可覆盖。 |

### `protocol`

| 配置项 | 当前值 | 说明 |
|---|---|---|
| `protocol.magic` | `0xA73` (2675) | 12比特协议标记，发送与接收必须一致，不是密码或密钥。 |

### `extraction`

| 配置项 | 当前值 | 说明 |
|---|---|---|
| `extraction.sliding_fallback` | `true` | 在规划窗口之外增加偏移窗口与全局滑窗搜索；可跨检测边界，仅影响提取。 |
| `extraction.window_lengths` | `[50, 100, 150, 200]` | 滑窗候选长度列表；自动加入min/max，过滤范围外长度。 |
| `extraction.stride_frames` | `25` | 全局滑窗步长，越小候选越多、耗时越长。 |
| `extraction.boundary_offsets` | `[-10, -5, 5, 10]` | 规划窗口起止同时平移的帧偏移，用于边界偏差搜索。 |
| `extraction.max_candidates` | `20000` | 最大候选窗口数；超过时抛错，不是静默截断。 |
| `extraction.min_confirmations` | `1` | 每个相同索引/内容分包所需的确认窗口数；重叠窗口不是独立证据。 |

### `output`

| 配置项 | 当前值 | 说明 |
|---|---|---|
| `output.folder` | `test_dataset/output` | 未显式指定--output时的输出父目录，相对本YAML。 |
| `output.crf` | `18` | 水印视频H.264 CRF，默认18；更低通常画质更高、文件更大。 |
| `output.preset` | `fast` | H.264编码速度预设，默认fast。 |
| `output.preserve_audio` | `true` | 是否复制原音轨，不重新编码音频。 |

### `testing`

| 配置项 | 当前值 | 说明 |
|---|---|---|
| `testing.valid_folder` | `test_dataset/valid` | 测试输入目录，递归发现支持的视频，相对本YAML；--valid可覆盖。 |
| `testing.text` | `视频水印 Pipeline test.` | 测试默认嵌入文本；不替代普通embed的必填消息参数。 |
| `testing.encoding` | `UTF-8` | 测试文本编码。 |
| `testing.bits` | `null` | 非null时使用0/1比特串并覆盖testing.text。 |
| `testing.fill_capacity` | `false` | 测试专用：按视频容量生成可复现随机Data，覆盖text/bits；不改变普通嵌入。 |
| `testing.random_seed` | `20261008` | 容量填充测试的种子，与视频相对路径共同派生各视频随机序列。 |
| `testing.reencode_crf` | `23` | 再编码扰动的H.264 CRF，也用于half之后的再次编码。 |
| `testing.half_crf` | `18` | 宽高各50%缩放后首次编码的CRF。 |
| `testing.negative_control` | `true` | 对未嵌入原视频执行提取，记录误接受消息情况。 |

### `file_watermark`

| 配置项 | 当前值 | 说明 |
|---|---|---|
| `file_watermark.metadata` | `true` | 开启MP4 vwm_payload明文JSON嵌入。 |
| `file_watermark.uuid` | `true` | 开启私有UUID box嵌入，合法追加容器，不在文件头前插裸文本。 |

<a id="training"></a>

## 训练数据量、损失与历史曲线

| 阶段 | 训练数据 | 合格源帧/轮 | 轮数 / 步数 | 累计帧次 | 学习率 |
|---|---|---:|---:|---:|---:|
| 从零训练 | 200个REDS序列，每序列100帧；另有40验证/30测试序列 | 20,000 | 40 / 8,000 | 800,000 | 1e-4 |
| 四域微调 | 770个训练视频，757个可嵌入，879片段 | 102,210 | 3 / 2,637 | 306,630 | 1e-5 |

微调训练片段：sfv_hdr 507、hunyuan_i2v 40、reds 240、synthesis 92。13个无合格片段视频仍保留在清单中。微调test共99视频，其中98个可嵌入、123段；逐轮验证10视频12段来自同一test集合，最终test与验证重叠。源帧数量不等于重复训练帧次。

微调从旧run的epoch35开始，并非epoch40；两次训练不拼成连续43轮。模型参数共9,429,592（嵌入5,274,468，提取4,155,124）。

### 损失函数

```text
L = BCE + lambda * (0.03*MSE + 0.15*LOW + 0.03*FLAT + 0.10*FLOW + 0.002*SCREEN + 0.02*GAIN) / 10^(-38/10)
```

BCE作用于扰动后512编码比特的logits。MSE约束RGB残差，LOW约束8/16/32尺度的低频残差，FLAT加强平坦区域惩罚；FLOW约束光流对齐残差，SCREEN约束固定屏幕坐标帧差，GAIN约束残差RMS幅度变化。三项时间损失乘(fps/30)^2。旧训练lambda随课程取0/0.25/0.5/0.75/1，微调固定1；量化与编码攻击使用STE，梯度范数裁剪到5。元数据和UUID不参与网络损失，没有GAN或LPIPS项。

### 训练日志

微调第1→3轮平均loss为0.29012→0.16842，BCE为0.22742→0.10037，训练512编码比特准确率91.39%→96.50%，PSNR为43.86→43.42 dB。精度改善伴随质量变化，训练准确率不是秘密载荷精度。


![scratch_training](docs/training_history/scratch_training.png)

![finetune_training](docs/training_history/finetune_training.png)

![quality_loss_components](docs/training_history/quality_loss_components.png)

![validation_quality](docs/training_history/validation_quality.png)


<a id="results"></a>

## 实测结果

在测试集中，每个视频独立生成可复现的随机303比特信息，在全部合格片段中使用重复嵌入模式。

秘密载荷精度按发送端已知窗口评分：先尝试RS纠错，失败后评分原始载荷，不因CRC失败归零。盲提取整条消息成功率及文件层读取另列。Encoded为H264 CRF18；Reencoded追加CRF23；Half宽高各缩小50%并以CRF18编码；Half+reencoded再追加CRF23。此口径不同于训练张量扰动。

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


PSNR比较解码后的原视频与水印视频，覆盖全视频及未修改帧。本次未测时序质量门槛；历史全量test也未全部通过时序门槛。元数据与UUID嵌入为明文、无签名，可被修改或删除，转码后可能丢失；不据此保证真实性或通用鲁棒性。


<a id="gallery"></a>

## 对比视频展示

左侧原始，右侧实际编码后的水印视频。点击预览打开或下载MP4。GitHub能否内联播放取决于托管方式，相对仓库链接不保证直接播放。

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
