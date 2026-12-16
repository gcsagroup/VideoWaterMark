"""Build trilingual repository documentation from a completed local evaluation."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from Pipeline.core.media import frames, inspect_video
from Pipeline.core.common import save_json
from Pipeline.tools.readme_layout import arrange


def build(run):
    import numpy as np
    from PIL import Image
    report = json.loads((run/'report.json').read_text())
    if report['status'] != 'complete':
        raise ValueError('Evaluation must finish successfully before publishing')
    attacks = ('encoded', 'reencoded', 'half_resolution', 'half_reencoded')
    reference_path = ROOT.parent/"output/shot_v4_multidomain_ft_20261010/manifest.json"
    reference = json.loads(reference_path.read_text()) if reference_path.exists() else {"videos": []}
    rows = []
    for index, row in enumerate(report['videos']):
        folder = run/f"{index:03d}_{Path(row['source']).stem}"
        if row['status'] != 'complete':
            raise ValueError('Every requested video must have a verified comparison')
        marked = folder/'embed/watermarked.mp4'
        comparison = folder/'embed/comparison.mp4'
        info = inspect_video(comparison)
        original_info = inspect_video(row['source'])
        if info['frames'] != original_info['frames'] or info['width'] != original_info['width']*2:
            raise ValueError(f'Invalid comparison: {comparison}')
        total, pixels, count = 0., 0, 0
        left, right = frames(row['source']), frames(marked)
        try:
            for a,b in zip(left,right,strict=True):
                diff = a[0].astype(np.float32)-b[0].astype(np.float32)
                total += float(np.sum(diff*diff,dtype=np.float64));pixels += diff.size;count += 1
                if count == max(1,original_info['frames']//2):
                    poster = Image.fromarray(np.concatenate((a[0],b[0]),axis=1))
                    poster.thumbnail((960,540));poster.save(folder/'preview.jpg',quality=85)
        finally:
            left.close();right.close()
        psnr = 10*math.log10(255**2/(total/pixels)) if total else None
        manifest = json.loads((folder/'embed/embed.json').read_text())
        source_digest = hashlib.sha256(Path(row["source"]).read_bytes()).hexdigest()
        overlap = sorted({v["split"] for v in reference["videos"] if v["sha256"] == source_digest})
        record = dict(name=Path(row['source']).name, source_sha256=source_digest, reference_manifest_matches=overlap, frames=count, units=row['eligible_units'],
                      psnr_db=psnr, comparison=str(comparison.relative_to(ROOT)),
                      preview=str((folder/'preview.jpg').relative_to(ROOT)),
                      file_layers=manifest['file_layers'], attacks=row['attacks'])
        rows.append(record)
    overlap_note = "Reference manifest SHA256 matches: " + ", ".join(f"{split}={sum(split in r['reference_manifest_matches'] for r in rows)}" for split in ("train","test"))
    summary = report['summary']
    def pct(x):return 'N/A' if x is None else f'{x:.4%}'
    table = '| Video | Encoded | Reencoded | Half | Half + reencoded | PSNR (dB) |\n|---|---:|---:|---:|---:|---:|\n'
    for r in rows:
        table += '| '+r['name']+' | '+' | '.join(pct(r['attacks'][a]['payload_bit_accuracy']) for a in attacks)+f" | {r['psnr_db']:.2f} |\n"
    table += '| **Weighted total** | '+' | '.join(pct(summary[a]['payload_bit_accuracy']) for a in attacks)+' | — |\n'
    layer_table = '| Variant | Blind exact message | Metadata exact recovery | UUID exact recovery |\n|---|---:|---:|---:|\n'
    for a in attacks:
        counts=[sum(r['attacks'][a]['blind_exact_message'] for r in rows)]
        for layer in ('metadata','uuid'):
            counts.append(sum(r['attacks'][a]['file_layers'][layer].get('payload') == r['file_layers'][layer].get('payload') and r['attacks'][a]['file_layers'][layer]['status']=='found' for r in rows))
        layer_table += '| '+a+' | '+' | '.join(f'{c/len(rows):.2%} ({c}/{len(rows)})' for c in counts)+' |\n'
    file_metric_note = 'File-layer exact recovery = complete matching payloads / all input videos; missing, invalid or mismatching records count as failures. Missing payload-bit accuracy is N/A. Embedding verifies both enabled file layers by exact read-back. These metrics are separate from neural recovery.'
    layer_table = file_metric_note + '\n\n' + layer_table
    weight = ROOT/'weights/final_weights.pt'
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    release = dict(run=str(run),weight_sha256=digest,videos=rows,summary=summary,
                   quality_gates_passed=None,quality_note='Temporal gates not evaluated in this encoded-file run')
    save_json(run/'release_summary.json',release)
    langs = {
      'en': ('Video Watermark Pipeline','Overview','Quick start','Three-layer watermark','Measured results','Comparison gallery',
             'Fine-tuned fixed-512-bit video watermarking with readable metadata and an MP4 UUID layer. The neural model predicts residuals at 360P and applies them at native resolution. Adaptive shot detection precedes 50–200 frame segmentation; short tails remain unchanged. The final checkpoint uses BF16 networks, FP32 aggregation and chunk=1.',
             'Each video receives a distinct reproducible random 303-bit secret, repeated in every eligible segment. These videos may overlap training/validation material; this is a functional regression, not independent generalization evidence.',
             'Payload accuracy uses known sender windows, attempts RS correction and scores raw payload on failure; CRC failure does not zero the score. Blind exact-message recovery and file-layer reading are separate below. Encoded=H.264 CRF18; reencoded adds CRF23; half resizes both dimensions to 50% and encodes at CRF18; half+reencoded adds CRF23. These are not the training tensor attacks.',
             'PSNR compares decoded original and decoded marked frames over the full video, including unchanged frames. Temporal quality gates were not evaluated in this run. The historical full-test temporal gates did not all pass. Metadata and UUID are plaintext, unsigned, removable and may disappear during transcoding. No authenticity or general robustness guarantee is implied.',
             'Left: original. Right: encoded watermarked video. Click a preview to open/download the MP4. GitHub inline playback depends on hosting; relative repository links are not guaranteed to play inline.'),
      'zh-CN': ('视频水印 Pipeline','项目介绍','快速开始','三层水印','实测结果','对比视频展示',
             '固定512编码比特的微调视频水印，叠加可读元数据和MP4 UUID层。网络在360P生成残差并应用到原生分辨率；先做自适应镜头检测，再按50–200帧分段，不足50帧尾段保持不变。最终权重使用BF16网络、FP32聚合和chunk=1。',
             '每个视频独立生成可复现的随机303比特信息，在全部合格片段中重复。输入可能与训练或验证素材重叠，本次属于功能回归，不能作为独立泛化证据。',
             '秘密载荷精度按发送端已知窗口评分：先尝试RS纠错，失败后评分原始载荷，不因CRC失败归零。盲提取整条消息成功率及文件层读取另列。Encoded为H264 CRF18；Reencoded追加CRF23；Half宽高各缩小50%并以CRF18编码；Half+reencoded再追加CRF23。此口径不同于训练张量扰动。',
             'PSNR比较解码后的原视频与水印视频，覆盖全视频及未修改帧。本次未测时序质量门槛；历史全量test也未全部通过时序门槛。元数据与UUID为明文、无签名，可被修改或删除，转码后可能丢失；不据此保证真实性或通用鲁棒性。',
             '左侧原始，右侧实际编码后的水印视频。点击预览打开或下载MP4。GitHub能否内联播放取决于托管方式，相对仓库链接不保证直接播放。'),
      'zh-HK': ('視像水印 Pipeline','項目介紹','快速開始','三層水印','實測結果','對比視像展示',
             '固定512編碼位元的微調影片浮水印，疊加可讀中繼資料與MP4 UUID層。網路在360P產生殘差並套用至原生解析度；先進行自適應鏡頭偵測，再按50–200影格分段，不足50影格的尾段保持不變。最終權重使用BF16網路、FP32聚合與chunk=1。',
             '每部影片獨立產生可重現的隨機303位元資訊，在全部合格片段中重複。輸入可能與訓練或驗證素材重疊，本次屬於功能迴歸，不能作為獨立泛化證據。',
             '秘密酬載精度按傳送端已知視窗評分：先嘗試RS糾錯，失敗後評分原始酬載，不因CRC失敗歸零。盲提取整則訊息成功率及檔案層讀取另列。Encoded為H264 CRF18；Reencoded追加CRF23；Half寬高各縮小50%並以CRF18編碼；Half+reencoded再追加CRF23。此口徑不同於訓練張量擾動。',
             'PSNR比較解碼後的原影片與浮水印影片，涵蓋整部影片及未修改影格。本次未測時序品質門檻；歷史全量test也未全部通過時序門檻。中繼資料與UUID為明文、無簽章，可被修改或刪除，轉碼後可能遺失；不據此保證真實性或通用強健性。',
             '左側原始，右側實際編碼後的浮水印影片。點擊預覽開啟或下載MP4。GitHub能否內嵌播放取決於託管方式，相對倉庫連結不保證直接播放。')}
    commercial_notice = {
        'zh-CN': '> **个人学习、科研等非商业用途可免费使用。商用前必须取得 GCSA 授权。** 适用范围及申请方式见[使用许可](LICENSE.md)。第三方许可另行适用。',
        'zh-HK': '> **個人學習、科研等非商業用途可免費使用。商用前必須取得 GCSA 授權。** 適用範圍及申請方式見[使用授權](LICENSE.md)。第三方授權條款另行適用。',
        'en': '> **Free for noncommercial use, including personal study and research. Commercial use requires prior authorization from GCSA.** See the [license](LICENSE.md) for scope and contact details. Third-party licenses still apply.',
    }
    for lang, text in langs.items():
        title,intro,quick,layers,results,gallery,description,random_note,metric_note,limits,video_note=text
        dependencies = 'Python 3.11+, PyTorch, PyAV/FFmpeg, OpenCV, PySceneDetect, Reed-Solomon. Linux/CUDA tested; CPU supported. Set `VWM_BASE_PYTHON` to your existing PyTorch Python before running setup. Install dependencies from `requirements.txt`; keep the repository-level `vwm/` package alongside `Pipeline/`.'
        if lang == "zh-CN": dependencies = "依赖Python 3.11+、PyTorch、PyAV/FFmpeg、OpenCV、PySceneDetect和Reed-Solomon。已验证Linux/CUDA，也支持CPU。安装前将VWM_BASE_PYTHON设为已有PyTorch环境的Python；依赖见requirements.txt，仓库根目录的vwm/必须与Pipeline/并列保留。"
        if lang == "zh-HK": dependencies = "依賴Python 3.11+、PyTorch、PyAV/FFmpeg、OpenCV、PySceneDetect與Reed-Solomon。已驗證Linux/CUDA，亦支援CPU。安裝前將VWM_BASE_PYTHON設為既有PyTorch環境的Python；依賴見requirements.txt，倉庫根目錄的vwm/必須與Pipeline/並列保留。"
        content=f'# {title}\n\n[简体中文](README.zh-CN.md) · [繁體中文（香港）](README.zh-HK.md) · [English](README.md)\n\n{commercial_notice[lang]}\n\n## {intro}\n\n{description}\n\n'
        intro_start = content.index('## ')
        architecture = (ROOT/f'docs/architecture.{lang}.md').read_text(encoding='utf-8')
        content = content[:intro_start] + architecture + content[intro_start:]
        training_doc = ROOT/f'docs/training.{lang}.md'
        if training_doc.exists(): content += training_doc.read_text(encoding='utf-8')
        content+=f'## {quick}\n\n{dependencies}\n\n```bash\ncd Pipeline\n./setup.sh\n./run.sh embed input.mp4 --bits 101001 --comparison --output demo\n./run.sh extract demo/watermarked.mp4 --output recovered\n./run.sh extract demo/watermarked.mp4 --file-only --output file-recovered\n./run_tests.sh\n```\n\n'
        content+='```yaml\nmodel:\n  checkpoint: weights/final_weights.pt\nfile_watermark:\n  metadata: true\n  uuid: true\n```\n\n'
        content+=f'## {layers}\n\n'
        if lang=='en':
            content+='1. Neural residual watermark in video frames: 512 coded bits, up to 303 secret bits with repetition.\n2. MP4 `vwm_payload` metadata: version, ID, text and exact bits.\n3. Private UUID box: the same payload, legally appended to preserve media offsets; no raw text is inserted before the file header.\n\nEmbedding switches are independent; extraction always inspects both file layers. Conflicts are reported, never silently resolved. `file_layers.json` is independent of neural metrics.\n\n'
        elif lang=='zh-CN':
            content+='1. 画面网络残差层：512编码比特，重复模式最多303秘密比特。\n2. MP4 `vwm_payload`元数据层：版本、编号、文本及精确比特串。\n3. 自定义UUID容器层：保存相同信息，合法追加到末尾以保留媒体偏移，不在文件头前插入裸文本。\n\n两个文件层嵌入开关独立；提取总是检查两层，冲突明确报告。`file_layers.json`不计入网络精度。\n\n'
        else:
            content+='1. 畫面網路殘差層：512編碼位元，重複模式最多303秘密位元。\n2. MP4 `vwm_payload`中繼資料層：版本、編號、文字與精確位元串。\n3. 自訂UUID容器層：保存相同資訊，合法附加於末尾以保留媒體偏移，不在檔案標頭前插入裸文字。\n\n兩個檔案層嵌入開關獨立；提取總是檢查兩層，衝突明確報告。`file_layers.json`不計入網路精度。\n\n'
        content+='```text\nPipeline/\n  pipeline.py  run.sh  config.yaml  requirements.txt\n  weights/     core/   training/    configs/\n  tools/       tests/  docs/        test_dataset/\n```\n\n'
        content+=f'## {results}\n\nFinal checkpoint: epoch 3 / step 2637; fine-tune learning rate 1e-5.\n\nRun: `{run.name}` · {len(rows)} videos · {sum(r["units"] for r in rows)} segments\n\nCheckpoint SHA256: `{digest}`\n\n{random_note}\n\n{overlap_note}\n\n{metric_note}\n\n{table}\n{layer_table}\n{limits}\n\n'
        content+=f'[JSON]({quote(str((run/"release_summary.json").relative_to(ROOT)))}) · [REPORT.md]({quote(str((run/"REPORT.md").relative_to(ROOT)))}) · [Usage / 使用说明](docs/USAGE.md)\n\n## {gallery}\n\n{video_note}\n\n'
        for r in rows:
            content+=f'### {r["name"]}\n\n[![{r["name"]}]({quote(r["preview"])})]({quote(r["comparison"])})\n\n[MP4]({quote(r["comparison"])})\n\n'
        layer_doc = (ROOT/f'docs/layers.{lang}.md').read_text(encoding='utf-8')
        content = re.sub(r'(?ms)^## '+re.escape(layers)+r'\n.*?(?=^## )', lambda _: layer_doc+'\n', content, count=1)
        name='README.md' if lang=='en' else f'README.{lang}.md'
        (ROOT/name).write_text(arrange(content, lang),encoding='utf-8')
    md='# 随机信息三层视频水印测试报告\n\n'+overlap_note+'\n\n'+langs['zh-CN'][7]+'\n\n'+langs['zh-CN'][8]+'\n\n'+table+'\n'+layer_table+'\n'+langs['zh-CN'][9]+'\n\n'
    md+=f'模型SHA256：`{digest}`。本次{len(rows)}个视频，共{sum(r["units"] for r in rows)}个嵌入片段。详细配置、随机种子、盲提取记录见report.json及各视频目录；expected.bits.txt保存对应原始随机信息。\n\n'
    for r in rows:
        relative=Path(r['comparison']).relative_to(run.relative_to(ROOT)).as_posix()
        poster=Path(r['preview']).relative_to(run.relative_to(ROOT)).as_posix()
        md+=f'### {r["name"]}\n\n[![preview]({quote(poster)})]({quote(relative)})\n\n'
    (run/'REPORT.md').write_text(md,encoding='utf-8')
    root_md = re.sub(r"\]\(([^)]+)\)",lambda m: "]("+run.name+"/"+m.group(1)+")",md)
    (ROOT/"test_dataset/output/REPORT.md").write_text(root_md,encoding="utf-8")
    (ROOT/'test_dataset/output/LATEST_REPORT.md').write_text(f'# 最新测试报告\n\n[报告与视频]({run.name}/REPORT.md)\n',encoding='utf-8')
    print(json.dumps(dict(videos=len(rows),segments=sum(r['units'] for r in rows),summary=summary),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    build(parser.parse_args().run.resolve())
