"""让仓库根目录可直接作为包使用，无需重命名下载目录。"""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1])]
