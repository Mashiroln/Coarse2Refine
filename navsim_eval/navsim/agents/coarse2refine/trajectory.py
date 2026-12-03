import json
import re
from functools import lru_cache
from pathlib import Path
from string import Template

import numpy as np


PROMPT = Template(Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8"))
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
POINT = re.compile(rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*,\s*({NUMBER})\s*\)")


def driving_prompt(intent, history):
    poses = np.asarray(history)
    if poses.shape != (4, 3):
        raise ValueError("Expected four ego-frame history poses including the current pose.")
    lines = []
    for i, pose in enumerate(poses):
        coords = ", ".join("0.00" if abs(round(float(v), 2)) < 0.01 else f"{v:+.2f}" for v in pose)
        lines.append(f"   - t-{3 - i}: ({coords})")
    return PROMPT.substitute(intent=intent, history=" ".join(lines))


def refined_waypoints(response):
    """Read only the final trajectory field of the generated answer."""
    answer = response.rsplit("</think>", 1)[-1]
    _, key, field = answer.rpartition('"future_trajectory"')
    match = re.match(r'\s*:\s*"?\s*(?:<answer>\s*)?\[PT\b([^\]]*)\]', field, re.S) if key else None
    if not match:
        raise ValueError("Missing future_trajectory.")
    poses = np.array(POINT.findall(match.group(1)), dtype=np.float64)
    if poses.shape != (8, 3) or not np.isfinite(poses).all():
        raise ValueError("Expected eight finite (x, y, heading) waypoints in future_trajectory.")
    return poses


@lru_cache(maxsize=1)
def _navtrain_stats():
    stats = json.loads(Path(__file__).with_name("navtrain_stats.json").read_text())
    return np.asarray(stats["mean"]), np.asarray(stats["std"])


def physical_waypoints(poses, variant):
    if variant == "navtrain":
        mean, std = _navtrain_stats()
        return poses * std + mean
    if variant == "simscale":
        return poses
    raise ValueError(f"Unknown checkpoint variant: {variant}")
