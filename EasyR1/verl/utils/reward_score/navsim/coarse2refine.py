"""Batch PDMS reward for the C2R EasyR1 recipes."""

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from navsim.agents.coarse2refine.trajectory import physical_waypoints, refined_waypoints
from navsim.planning.script.ray_scorer.ray_scorer_rpc_client import DEFAULT_SOCKET, RpcClientSync


REWARD_NAME = "coarse2refine"
REWARD_TYPE = "batch"


def compute_score_fast(reward_inputs, variant, format_weight=0.1):
    if variant not in ("navtrain", "simscale"):
        raise ValueError("Choose the navtrain or simscale reward recipe.")

    def metrics(pdms, scaled):
        valid = float(pdms > 0.8)
        core = scaled if variant == "navtrain" else pdms
        return {"overall": (1.0 - format_weight) * core + format_weight * valid,
                "format": valid, "accuracy": pdms, "pdms": pdms, "pdms_scaled": scaled}

    scores = [metrics(0.0, 0.0) for _ in reward_inputs]
    groups = defaultdict(list)
    for idx, item in enumerate(reward_inputs):
        token = item["ground_truth"]["token"]
        try:
            poses = refined_waypoints(item["response"])
        except ValueError:
            continue
        groups[token].append((idx, physical_waypoints(poses, variant).tolist()))

    def score_group(group):
        token, entries = group
        with RpcClientSync(os.getenv("NAVSIM_RPC_UDS", DEFAULT_SOCKET)) as client:
            for start in range(0, len(entries), 16):
                chunk = entries[start:start + 16]
                reply = client.score_group(token=token, trajectories_se2=[p for _, p in chunk])["_result"]
                if len(reply) != len(chunk):
                    raise RuntimeError(f"Incomplete reward response for scene {token}.")
                for (idx, _), result in zip(chunk, reply):
                    scores[idx] = metrics(float(result["pdms"]), float(result["pdms_scaled"]))

    if groups:
        with ThreadPoolExecutor(max_workers=min(64, len(groups))) as pool:
            list(pool.map(score_group, groups.items()))
    return scores
