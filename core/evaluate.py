"""Compatibility imports; real-video evaluation lives in Pipeline.tests."""
from Pipeline.tests.video_evaluation import VIDEO_SUFFIXES, run_evaluation, score

__all__ = ["VIDEO_SUFFIXES", "run_evaluation", "score"]
