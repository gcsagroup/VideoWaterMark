# 視像水印 Pipeline

[简体中文](README.md) · [繁體中文](README.zh-HK.md) · [English](README.EN.md)

## 目錄

1. [項目介紹](#overview)
2. [網絡架構與嵌入提取](#network)
3. [視像鏡頭與切片](#segments)
4. [嵌入數據幀](#packet)
5. [三層水印](#layers)
6. [快速開始](#quick-start)
7. [配置項説明](#configuration)
8. [訓練數據量、損失與歷史曲線](#training)
9. [實測結果](#results)
10. [對比視像展示](#gallery)

<a id="overview"></a>

## 項目介紹

本項目用於給視像添加**不可見水印**：將文本、業務編號或二進制信息編碼後，通過神經網絡生成幅度受約束的 RGB 殘差，嵌入視像畫面。它適合為分發視像攜帶內容標識、來源編號或追蹤信息，並提供嵌入、容量分析、消息提取、擾動測試和原始/水印視像對比輸出。畫面不疊加可見文字或 Logo；可見性仍需結合內容和畫質指標檢查，不能保證所有視像都完全無感。

**網絡的嵌入單位是一段連續、屬於同一鏡頭的幀片段**, 系統先逐幀解碼每個視像，使用 **PySceneDetect AdaptiveDetector** 檢測鏡頭切換，得到 `[start,end)` 鏡頭區間，再在每個鏡頭內規劃50–200幀的嵌入單元。長鏡頭默認按200幀切分；尾段達到50幀才嵌入，不足50幀保留原始畫面內容，不跨鏡頭拼接。即使是一鏡到底的視像，也先經過鏡頭檢測。PySceneDetect負責找切換邊界，後續分段器負責限制單元長度，二者不是同一個步驟。

每個單元承載完整的512編碼比特包（包含協議頭、CRC和RS糾錯）；默認在各合格單元重複同一消息，最多303秘密比特。網絡在360P生成殘差，結合光流對齊狀態在片段內逐幀傳播信息，再將殘差應用到原生分辨率畫面。計算chunk=1並不代表只使用一幀：時序狀態跨chunk保留，在單元邊界重置。未嵌入幀仍經過輸出視像編碼，因此不承諾與輸入逐字節相同。

提取時無需原始視像：從水印視像的RGB和高頻分量預測逐幀比特，再對候選時間窗口聚合並進行RS/CRC校驗與消息重組。接收端先檢測鏡頭，並可滑窗搜索以應對邊界變化。

除畫面層外，還可獨立開啓MP4元數據和私有UUID容器兩層，保存可直接讀取的同一消息。這兩層為明文、可移除，轉碼可能丟失，不替代畫面水印；當前協議也不提供加密、簽名或身份認證。項目輸出包括水印視像、可選左右對比視像、提取記錄和評估報告。下文提供實現細節、配置説明與實測邊界。

<a id="network"></a>

## 網絡架構與嵌入提取

模型由**嵌入網絡與提取網絡**組成。V4在V3骨幹上使用局部消息映射；具體實現見倉庫根目錄`vwm/shot_v4.py`和`vwm/shot_v3.py`。不是將文本直接畫在圖像上，也不是把原始比特網格直接加到畫面。

```mermaid
flowchart LR
  A[文本或比特串] --> B[分包與CRC及RS編碼: 512 bit]
  B --> C[局部消息映射: 4×8×16 → 32×8×16]
  V[原始視像] --> S[鏡頭檢測與50至200幀分段]
  S --> E[360P圖像編碼器]
  C --> E
  E --> T[空間注意力與光流對齊時序狀態]
  T --> R[跳躍連接解碼器生成RGB殘差]
  R --> W[原生尺寸紋理掩碼與淡入淡出及MSE限制]
  W --> O[原幀加殘差並編碼輸出]
  O --> X[RGB與高頻分量提取網絡]
  X --> Y[逐幀512 logits與時序加權聚合]
  Y --> Z[RS糾錯與CRC檢查及消息重組]
```

### 神經網絡層級架構與張量維度

以下兩張圖獨立展示實際視像水印網絡架構，區別於業務流程圖。維度採用 NCHW；B 為一次計算的幀數（當前 chunk=1），T 為完整片段/候選窗口幀數，H/W 為原生畫面高寬。嵌入圖以 16:9 的 360×640 為例；其他比例的寬度為 max(8, round(W×360/H/2)×2)。提取網絡直接處理原生尺寸。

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

| 模塊 | 輸入維度 | 層 / 運算 | 輸出維度 |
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

門控逐幀執行：當前特徵與光流對齊的上一幀狀態各256通道，拼接後計算 g=sigmoid(gate)^(30/fps)×可靠性掩碼×有效性掩碼；state=(1−g)×current+g×aligned。第一幀直接初始化狀態。光流是非神經網絡 Farneback 計算的2通道輸入，可靠性為1通道，均縮放至瓶頸尺寸；狀態跨計算 chunk 連續，在片段邊界重置。d2 拼接通道為256+96+32=384，d1為128+48=176。網絡殘差經過原生尺寸上採樣、紋理掩碼、淡入淡出、MSE限幅和原幀相加後輸出 T×3×H×W；這些是解碼器之外的確定性運算。參數量：嵌入網絡5,274,468，提取網絡4,155,124，合計9,429,592。

**嵌入網絡:** 512比特映射至±1，重排為4×8×16，通過兩個1×1卷積（4→32→32，中間SiLU）得到局部消息場。RGB編碼器由三階段步長2卷積和殘差塊組成，通道48→96→192；拼接消息場後投影到256通道，經過殘差塊及8頭注意力（4×8池化token）。Farneback光流在最高180像素高度估計運動，結合可靠性掩碼對齊上一幀狀態，以學習門控融合當前特徵。

解碼器融合跳躍連接和消息特徵，通道128→64，預測RGB殘差與強度圖；抑制低頻偏移後，以`tanh`限制幅值。殘差放大到原生尺寸，再乘紋理掩碼與約0.15秒的單元邊緣淡入淡出包絡，按整個單元的MSE預算只縮小、不放大殘差，最後與原幀相加並裁剪到[0,1]。當前預算對應編碼前38 dB，不保證編碼後每幀都達到38 dB。BF16用於網絡，殘差處理和聚合使用FP32；chunk=1只控制計算批次，時序狀態在整個單元內連續，在單元邊界重置。

**提取網絡:** 原生尺寸RGB與`RGB−17×17均值滤波`高頻分量拼成6通道，經過四階段步長2卷積和殘差塊（48→96→192→256）。1×1卷積輸出4通道，自適應池化至8×16，按與消息相同的順序得到每幀512個logits。整個候選窗口通過逐通道時序Conv1d（核3）殘差連接、可學習置信度沿時間softmax加權，得到512個最終logits，以0為閾值判比特，再執行RS、CRC、協議校驗和重組。

<a id="segments"></a>

## 視像鏡頭與切片

每個視像（包括一鏡到底）都先用PyAV逐幀解碼，交給PySceneDetect AdaptiveDetector。默認adaptive_threshold=3、min_content_val=15、window_width=2、min_scene_len=1、downscale=2，鏡頭區間使用零基半開區間`[start,end)`。然後獨立處理每個鏡頭：50–200幀直接作為單元；長鏡頭按200幀切分；尾段≥50幀保留，<50幀不嵌入但仍保留在輸出視像中。禁止跨鏡頭合併。例：49→無單元，250→200+50，449→200+200，最後49幀保持原畫面。

默認每個合格單元重複同一完整消息，容量303秘密比特。關閉`repeat_message`後，按單元依次分包，剩餘單元不嵌入。接收端額外滑窗可跨檢測邊界以應對誤切，僅用於提取搜索，不改變發送端不跨鏡頭嵌入的規則。

<a id="packet"></a>

## 嵌入數據幀：

這裏的“數據幀”是水印協議包，不是單張視像圖像幀；一個包由整個視像單元共同承載。

| 字段 | 比特 | 説明 |
|---|---:|---|
| Magic | 12 | 默認0xA73 |
| 編碼標記 | 4 | 0=Data，1=UTF-8，2=GBK，3=ASCII，4=UTF-16LE無BOM |
| 消息ID | 16 | 對編碼、位長及內容計算BLAKE2s短摘要；不是安全簽名 |
| 分包索引 | 8 | 從0開始 |
| 分包總數 | 8 | 1–255 |
| 數據區 | 304 | 消息片段及最終結束位/補零 |
| CRC32 | 32 | 覆蓋前44字節 |
| RS校驗 | 128 | 16校驗字節，縮短RS(64,48)，GF(256) |
| **合計** | **512** | **16頭部 + 336載荷區 + 32 CRC + 128 RS** |

整條消息末尾只添加一個`1`結束位，再補0至304比特的整數倍；不單獨存儲長度，重組後去掉補零和結束位，因此單包最多303秘密比特，N包最多304N−1比特。協議按MSB-first/大端排列（UTF-16文本本身為LE）；RS可糾正最多8個未知位置的錯誤字節，並非任意128個比特錯誤。CRC/ECC是糾錯檢錯，不提供加密或身份認證。

文件層不復用512比特包：元數據保存UTF-8 JSON（version、message_id、encoding、text、bits）；UUID box由4字節大小、4字節`uuid`類型、16字節固定UUID和相同JSON組成。兩層均保留完整消息，不受單個box的512比特限制；當前聯合嵌入入口仍受畫面層容量約束。

<a id="layers"></a>

## 三層水印

1. 畫面網絡殘差嵌入層：512編碼比特，每片段載荷為303秘密比特，視像最大載荷容量為`304*N-1`, N 為視像分段數量。
2. MP4 `vwm_payload`元數據層：在視像元數據內加入秘密信息，版本、編號、文本及精確比特串。
3. 自定義UUID容器層：在視像二進制文件內嵌入秘密信息，追加到視像文件末尾以保留媒體偏移，不在文件頭前插入裸文本。

兩個文件層嵌入開關獨立；提取總是檢查兩層，衝突明確報告。`file_layers.json`不計入網絡精度。

```text
Pipeline/
  pipeline.py  run.sh  config.yaml  requirements.txt
  weights/     core/   training/    configs/
  tools/       tests/  docs/        test_dataset/
```

<a id="quick-start"></a>

## 快速開始

依賴Python 3.11+、PyTorch、PyAV/FFmpeg、OpenCV、PySceneDetect和Reed-Solomon。已驗證Linux/CUDA，也支持CPU。安裝前將VWM_BASE_PYTHON設為已有PyTorch環境的Python；依賴見requirements.txt，倉庫根目錄的vwm/必須與Pipeline/並列保留。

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

## 配置項説明

實際文件名為小寫 `config.yaml`。以下為當前配置值，三個路徑項 `model.checkpoint`、`output.folder`、`testing.valid_folder` 相對所選YAML文件目錄解析；命令行路徑相對當前工作目錄。可用 `./run.sh --config config.yaml --device cpu embed input.mp4 --bits 101001` 選擇配置並覆蓋設備。

360P、BF16、光流、淡入淡出和38dB預算等模型設置來自checkpoint內的config，不是本YAML可任意覆蓋的參數。兩個文件層開關僅控制嵌入，提取仍檢查兩層；`extract --file-only`跳過神經網絡。修改配置不會自動重測或刷新已發表的精度。

### `model`

| 配置項 | 當前值 | 説明 |
|---|---|---|
| `model.checkpoint` | `weights/final_weights.pt` | 網絡權重文件；嚴格加載模型參數，路徑相對本YAML。 |
| `model.device` | `auto` | auto/cpu/cuda；auto在無CUDA、存在其他非桌面計算進程或查詢失敗時選擇CPU。 |
| `model.chunk_frames` | `1` | 計算批次幀數，必須與checkpoint內chunk一致；當前為1，不能作為片段長度調整。 |
| `model.cpu_threads` | `4` | PyTorch CPU線程數。 |
| `model.cuda_memory_fraction` | `0.8` | CUDA運行時PyTorch分配器比例上限，範圍(0,1]；不是系統總內存上限。 |

### `scene`

| 配置項 | 當前值 | 説明 |
|---|---|---|
| `scene.detector` | `adaptive` | adaptive默認使用AdaptiveDetector；可選content；當前訓練對齊配置應保留adaptive，不檢測漸變淡入淡出。 |
| `scene.threshold` | `27.0` | 僅content檢測器使用的內容差異閾值。 |
| `scene.adaptive_threshold` | `3.0` | 相對於局部基線的鏡頭切換閾值。 |
| `scene.min_content_val` | `15.0` | AdaptiveDetector判定切換所需最低內容差異。 |
| `scene.window_width` | `2` | AdaptiveDetector局部基線窗口半寬（幀）。 |
| `scene.min_scene_len` | `1` | 檢測器最短鏡頭長度，加載器要求固定1；短鏡頭在後續規劃過濾。 |
| `scene.downscale` | `2` | 僅檢測圖像的縮小倍數，2表示寬高各約一半，不改變輸出分辨率。 |

### `embedding`

| 配置項 | 當前值 | 説明 |
|---|---|---|
| `embedding.min_frames` | `50` | 邊界保護後最少幀數（含），當前50；保留已驗證的50–200範圍。 |
| `embedding.max_frames` | `200` | 每個嵌入單元最多幀數（含），當前200。 |
| `embedding.multiple_per_long_shot` | `true` | true對長鏡頭連續切分；false每個長鏡頭只取開頭至多max_frames幀。 |
| `embedding.embed_tail` | `true` | 長鏡頭多段切分後，是否保留達到min_frames的尾段；不足最小值仍不嵌入。 |
| `embedding.boundary_guard_frames` | `0` | 每個鏡頭兩端各排除的幀數，非負；縮減可嵌入區間。 |
| `embedding.repeat_message` | `true` | true為在同一視像多嵌入片段中重複嵌入同一消息，最多303秘密比特；false為在不同嵌入片段中嵌入不同信息，最多255段，總容量304N−1比特。 |
| `embedding.default_encoding` | `UTF-8` | 嵌入文本默認編碼；可用UTF-8、GBK、ASCII、UTF-16，命令行--encoding可覆蓋。 |

### `protocol`

| 配置項 | 當前值 | 説明 |
|---|---|---|
| `protocol.magic` | `0xA73` (2675) | 12比特協議標記，發送與接收必須一致，不是密碼或密鑰。 |

### `extraction`

| 配置項 | 當前值 | 説明 |
|---|---|---|
| `extraction.sliding_fallback` | `true` | 在規劃窗口之外增加偏移窗口與全局滑窗搜索；可跨檢測邊界，僅影響提取。 |
| `extraction.window_lengths` | `[50, 100, 150, 200]` | 滑窗候選長度列表；自動加入min/max，過濾範圍外長度。 |
| `extraction.stride_frames` | `25` | 全局滑窗步長，越小候選越多、耗時越長。 |
| `extraction.boundary_offsets` | `[-10, -5, 5, 10]` | 規劃窗口起止同時平移的幀偏移，用於邊界偏差搜索。 |
| `extraction.max_candidates` | `20000` | 最大候選窗口數；超過時拋錯，不是靜默截斷。 |
| `extraction.min_confirmations` | `1` | 每個相同索引/內容分包所需的確認窗口數；重疊窗口不是獨立證據。 |

### `output`

| 配置項 | 當前值 | 説明 |
|---|---|---|
| `output.folder` | `test_dataset/output` | 未顯式指定--output時的輸出父目錄，相對本YAML。 |
| `output.crf` | `18` | 水印視像H.264 CRF，默認18；更低通常畫質更高、文件更大。 |
| `output.preset` | `fast` | H.264編碼速度預設，默認fast。 |
| `output.preserve_audio` | `true` | 是否複製原音軌，不重新編碼音頻。 |

### `testing`

| 配置項 | 當前值 | 説明 |
|---|---|---|
| `testing.valid_folder` | `test_dataset/valid` | 測試輸入目錄，遞歸發現支持的視像，相對本YAML；--valid可覆蓋。 |
| `testing.text` | `视频水印 Pipeline test.` | 測試默認嵌入文本；不替代普通embed的必填消息參數。 |
| `testing.encoding` | `UTF-8` | 測試文本編碼。 |
| `testing.bits` | `null` | 非null時使用0/1比特串並覆蓋testing.text。 |
| `testing.fill_capacity` | `false` | 測試專用：按視像容量生成可復現隨機Data，覆蓋text/bits；不改變普通嵌入。 |
| `testing.random_seed` | `20261008` | 容量填充測試的種子，與視像相對路徑共同派生各視像隨機序列。 |
| `testing.reencode_crf` | `23` | 再編碼擾動的H.264 CRF，也用於half之後的再次編碼。 |
| `testing.half_crf` | `18` | 寬高各50%縮放後首次編碼的CRF。 |
| `testing.negative_control` | `true` | 對未嵌入原視像執行提取，記錄誤接受消息情況。 |

### `file_watermark`

| 配置項 | 當前值 | 説明 |
|---|---|---|
| `file_watermark.metadata` | `true` | 開啓MP4 vwm_payload明文JSON嵌入。 |
| `file_watermark.uuid` | `true` | 開啓私有UUID box嵌入，合法追加容器，不在文件頭前插裸文本。 |

<a id="training"></a>

## 訓練數據量、損失與歷史曲線

| 階段 | 訓練數據 | 合格源幀/輪 | 輪數 / 步數 | 累計幀次 | 學習率 |
|---|---|---:|---:|---:|---:|
| 從零訓練 | 200個REDS序列，每序列100幀；另有40驗證/30測試序列 | 20,000 | 40 / 8,000 | 800,000 | 1e-4 |
| 四域微調 | 770個訓練視像，757個可嵌入，879片段 | 102,210 | 3 / 2,637 | 306,630 | 1e-5 |

微調訓練片段：sfv_hdr 507、hunyuan_i2v 40、reds 240、synthesis 92。13個無合格片段視像仍保留在清單中。微調test共99視像，其中98個可嵌入、123段；逐輪驗證10視像12段來自同一test集合，最終test與驗證重疊。源幀數量不等於重複訓練幀次。

微調從舊run的epoch35開始，並非epoch40；兩次訓練不拼成連續43輪。模型參數共9,429,592（嵌入5,274,468，提取4,155,124）。

### 損失函數

```text
L = BCE + lambda * (0.03*MSE + 0.15*LOW + 0.03*FLAT + 0.10*FLOW + 0.002*SCREEN + 0.02*GAIN) / 10^(-38/10)
```

BCE作用於擾動後512編碼比特的logits。MSE約束RGB殘差，LOW約束8/16/32尺度的低頻殘差，FLAT加強平坦區域懲罰；FLOW約束光流對齊殘差，SCREEN約束固定屏幕座標幀差，GAIN約束殘差RMS幅度變化。三項時間損失乘(fps/30)^2。舊訓練lambda隨課程取0/0.25/0.5/0.75/1，微調固定1；量化與編碼攻擊使用STE，梯度範數裁剪到5。元數據和UUID不參與網絡損失，沒有GAN或LPIPS項。

### 訓練日誌

微調第1→3輪平均loss為0.29012→0.16842，BCE為0.22742→0.10037，訓練512編碼比特準確率91.39%→96.50%，PSNR為43.86→43.42 dB。精度改善伴隨質量變化，訓練準確率不是秘密載荷精度。


![scratch_training](docs/training_history/scratch_training.png)

![finetune_training](docs/training_history/finetune_training.png)

![quality_loss_components](docs/training_history/quality_loss_components.png)

![validation_quality](docs/training_history/validation_quality.png)


<a id="results"></a>

## 實測結果

在測試集中，每個視像獨立生成可復現的隨機303比特信息，在全部合格片段中使用重複嵌入模式。

秘密載荷精度按發送端已知窗口評分：先嚐試RS糾錯，失敗後評分原始載荷，不因CRC失敗歸零。盲提取整條消息成功率及文件層讀取另列。Encoded為H264 CRF18；Reencoded追加CRF23；Half寬高各縮小50%並以CRF18編碼；Half+reencoded再追加CRF23。此口徑不同於訓練張量擾動。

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


PSNR比較解碼後的原視像與水印視像，覆蓋全視像及未修改幀。本次未測時序質量門檻；歷史全量test也未全部通過時序門檻。元數據與UUID嵌入為明文、無簽名，可被修改或刪除，轉碼後可能丟失；不據此保證真實性或通用魯棒性。


<a id="gallery"></a>

## 對比視像展示

左側原始，右側實際編碼後的水印視像。點擊預覽打開或下載MP4。GitHub能否內聯播放取決於託管方式，相對倉庫鏈接不保證直接播放。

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
