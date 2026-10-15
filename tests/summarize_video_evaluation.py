#!/usr/bin/env python3
"""Render only secret-payload bit accuracy, with the scoring boundary stated."""
import argparse
import json
from pathlib import Path


def summarize(folder):
    folder = Path(folder)
    report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    count = report["input_count"]
    eligible = count-report.get("ineligible_videos",0)
    attacks = ("encoded","reencoded","half_resolution","half_reencoded")
    def fmt(value):
        return "N/A" if value is None else f"{value:.4%}"
    lines = ["# 秘密信息载荷比特恢复精度","",
             f"输入视频：{count}；具备嵌入容量：{eligible}；执行状态：{report['status']}。","",
             "精度 = 正确秘密信息位数 / 实际嵌入秘密信息位数。只统计数据区内的秘密信息位，排除协议、分包头、CRC、ECC、结束位和补零。",
             "先尝试RS纠错；纠错失败时保留原始预测比特计分，不因CRC或整包检查失败而将整包清零。",
             "按发送端已知嵌入区间逐位评分；这是载荷位恢复精度，不代表盲分包/重组成功率。","",
             "| 视频 | 编码输出 | 再编码 | 半分辨率 | 半分辨率再编码 |",
             "|---|---:|---:|---:|---:|"]
    for video in report["videos"]:
        cells = ["不可嵌入" if video.get("status")=="ineligible" else fmt(video["attacks"].get(name,{}).get("payload_bit_accuracy")) for name in attacks]
        lines.append("| "+Path(video["source"]).name+" | "+" | ".join(cells)+" |")
    summary = report.get("summary",{})
    lines.append("| 按秘密信息位数加权汇总 | "+" | ".join(fmt(summary.get(name,{}).get("payload_bit_accuracy")) for name in attacks)+" |")
    lines += ["","无可嵌入片段标记为不可嵌入；执行失败或无可计分载荷标记N/A。",
              "半分辨率视频缩小宽高后重新编码；半分辨率再编码再额外执行一次H.264编码，CRF见配置。",
              "对比视频位于各视频目录 `embed/comparison.mp4`，左原始、右实际编码后的水印视频。"]
    (folder/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (folder/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    summarize(parser.parse_args().folder)
