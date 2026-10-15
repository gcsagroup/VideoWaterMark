"""Apply the documented README structure without running evaluation."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TITLES = {
    "en": ['Overview', 'Network architecture, embedding and extraction', 'Shot detection and segmentation', 'Watermark packet:', 'Three-layer watermark', 'Quick start', 'Configuration reference', 'Training data, objective and historical curves', 'Measured results', 'Comparison gallery'],
    "zh-CN": ['项目介绍', '网络架构与嵌入提取', '视频镜头与切片', '嵌入数据帧：', '三层水印', '快速开始', '配置项说明', '训练数据量、损失与历史曲线', '实测结果', '对比视频展示'],
    "zh-HK": ['項目介紹', '網絡架構與嵌入提取', '視像鏡頭與切片', '嵌入數據幀：', '三層水印', '快速開始', '配置項説明', '訓練數據量、損失與歷史曲線', '實測結果', '對比視像展示'],
}
IDS = ["overview", "network", "segments", "packet", "layers", "quick-start", "configuration", "training", "results", "gallery"]


def arrange(content, lang):
    content = re.sub(r'<a id="(?:' + '|'.join(IDS) + r')"></a>\n\n', '', content)
    parts = re.split(r'(?m)^## ', content)
    sections = {}
    for part in parts[1:]:
        title, _, body = part.partition("\n")
        sections[title] = "## " + title + "\n" + body
    for name in ("overview", "configuration"):
        fragment = (ROOT / f"docs/{name}.{lang}.md").read_text(encoding="utf-8")
        sections[fragment.splitlines()[0][3:]] = fragment
    missing = set(TITLES[lang]) - sections.keys()
    if missing:
        raise ValueError(f"Missing README sections: {missing}")
    extras = sections.keys() - set(TITLES[lang]) - {"Contents", "目录", "目錄"}
    if extras:
        raise ValueError(f"Unmapped README sections: {extras}")
    toc_title = {"en": "Contents", "zh-CN": "目录", "zh-HK": "目錄"}[lang]
    toc = "## " + toc_title + "\n\n" + "".join(f"{i}. [{title}](#{anchor})\n" for i, (title, anchor) in enumerate(zip(TITLES[lang], IDS), 1))
    return parts[0].rstrip() + "\n\n" + toc + "\n" + "\n".join(f'<a id="{anchor}"></a>\n\n' + sections[title].strip() + "\n" for title, anchor in zip(TITLES[lang], IDS))


if __name__ == "__main__":
    for language in TITLES:
        name = "README.md" if language == "en" else f"README.{language}.md"
        path = ROOT / name
        path.write_text(arrange(path.read_text(encoding="utf-8"), language), encoding="utf-8")
