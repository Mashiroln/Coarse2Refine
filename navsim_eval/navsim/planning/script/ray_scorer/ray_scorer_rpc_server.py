"""Ultra-lightweight UDS RPC server for Ray scorer (no HTTP)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import socket
from pathlib import Path
import struct
from typing import Any, Dict, Optional

import numpy as np
import orjson
import ray

from .ray_scorer_rpc_client import DEFAULT_SOCKET
from .ray_scorer_service import ScorerManagerImpl, _collect_runtime_env_vars, _discover_cache_paths


def _jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return str(obj)


def _parse_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    token = payload.get("token")
    poses = payload.get("poses")
    trajectory_se2 = payload.get("trajectory_se2")
    trajectories_se2 = payload.get("trajectories_se2")
    verbose = bool(payload.get("verbose", False))
    req_id = payload.get("req_id", None)
    method = payload.get("method", "score")  # score | score_group | score_with_states

    if method not in {"score", "score_group", "score_with_states"}:
        raise ValueError("Unsupported scoring method.")
    if not isinstance(token, str) or not token:
        raise ValueError("missing/invalid token")

    # Backwards compatible protocol:
    # - single trajectory: {trajectory_se2: [[...], ...]}
    # - group of trajectories: {trajectories_se2: [ [[...], ...], ... ]}
    # (legacy key `poses` is still accepted for single trajectory)

    if trajectories_se2 is not None and (poses is not None or trajectory_se2 is not None):
        raise ValueError("provide only one of trajectories_se2 or (poses/trajectory_se2)")

    if trajectories_se2 is not None:
        if not isinstance(trajectories_se2, list):
            raise ValueError("invalid trajectories_se2 (must be list)")
        if len(trajectories_se2) == 0:
            raise ValueError("empty trajectories_se2")
        for traj in trajectories_se2:
            if not isinstance(traj, list) or len(traj) == 0:
                raise ValueError("empty trajectory in trajectories_se2")
        poses_out: Any = trajectories_se2
        is_group = True
    else:
        if poses is None and trajectory_se2 is None:
            raise ValueError("either poses/trajectory_se2 or trajectories_se2 must be provided")
        if poses is not None and trajectory_se2 is not None:
            raise ValueError("provide only one of poses or trajectory_se2")

        poses_out = poses if poses is not None else trajectory_se2
        if not isinstance(poses_out, list) or len(poses_out) == 0:
            raise ValueError("empty poses")
        is_group = False

    array = np.asarray(poses_out, dtype=np.float64)
    shape = array.shape[1:] if is_group else array.shape
    if shape != (8, 3) or not np.isfinite(array).all() or (method == "score_group" and not is_group):
        raise ValueError("Expected eight finite (x, y, heading) waypoints per trajectory.")
    if not isinstance(req_id, int):
        raise ValueError("missing/invalid req_id (must be int)")

    return {"token": token, "poses": poses_out, "verbose": verbose, "req_id": req_id, "is_group": is_group, "method": method}


def _sanitize_result(obj: Any, keep_full: bool = False) -> Any:
    if keep_full:
        return obj
    if isinstance(obj, dict):
        d = dict(obj)
        d.pop("weighted_metrics", None)
        d.pop("weighted_metrics_array", None)
        d.pop("multiplicative_metrics_prod", None)
        return d
    if isinstance(obj, list):
        return [_sanitize_result(x, keep_full=keep_full) for x in obj]
    return obj


async def _read_frame(reader: asyncio.StreamReader) -> Optional[bytes]:
    try:
        header = await reader.readexactly(4)
    except asyncio.IncompleteReadError:
        return None
    (n,) = struct.unpack(">I", header)
    if n == 0 or n > 8 * 1024 * 1024:
        raise ValueError("Invalid score request length.")
    return await reader.readexactly(n)


async def serve():
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    cache_paths = _discover_cache_paths()
    if not cache_paths or any(not Path(p, "metadata").is_dir() for p in cache_paths.values()):
        raise ValueError("Set CACHE_PATH or the split-specific cache paths to prepared NAVSIM metric caches.")
    uds = Path(os.environ.get("NAVSIM_RPC_UDS", DEFAULT_SOCKET))
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(uds))
    inode = uds.stat().st_ino
    try:
        uds.chmod(0o600)
        ray.init(address=os.getenv("RAY_ADDRESS", "local"), include_dashboard=False, namespace="coarse2refine")
        available = max(1, int(ray.cluster_resources().get("CPU", 1)))
        workers = int(os.environ.get("C2R_SCORER_WORKERS", min(4, available)))
        if not 1 <= workers <= available:
            raise ValueError(f"C2R_SCORER_WORKERS must be in [1, {available}].")
        manager = ray.remote(num_cpus=0)(ScorerManagerImpl).remote(
            num_actors=workers, cache_mode="lru", lru_size=int(os.getenv("C2R_CACHE_SIZE", 64)),
            preload_limit=0, reuse_sim_scorer=True, actor_num_cpus=1, actor_resources=None,
            runtime_env_vars=_collect_runtime_env_vars(), name_prefix=f"c2r_{os.getpid()}",
        )
        await manager.ping.remote()
        slots = asyncio.Semaphore(int(os.getenv("NAVSIM_RPC_MAX_IN_FLIGHT", 128)))

        async def handle(reader, writer):
            try:
                while (raw := await _read_frame(reader)) is not None:
                    req_id = None
                    try:
                        req = _parse_request(orjson.loads(raw))
                        req_id = req["req_id"]
                        method = req["method"]
                        if req["is_group"]:
                            method = "score_group"
                        async with slots:
                            result = await asyncio.wait_for(
                                getattr(manager, method).remote(token=req["token"], poses=req["poses"],
                                                               verbose=req["verbose"], req_id=req_id),
                                timeout=float(os.getenv("NAVSIM_RPC_TIMEOUT_S", 120)),
                            )
                        body = {"ok": True, "req_id": req_id,
                                "result": _jsonable(_sanitize_result(result, keep_full=method == "score_with_states"))}
                    except Exception as error:
                        body = {"ok": False, "req_id": req_id, "error": str(error)}
                    payload = orjson.dumps(body)
                    writer.write(struct.pack(">I", len(payload)) + payload)
                    await writer.drain()
            finally:
                writer.close()
                with contextlib.suppress(ConnectionError):
                    await writer.wait_closed()

        async with await asyncio.start_unix_server(handle, sock=listener) as server:
            print(f"Serving {workers} NAVSIM scoring workers on {uds}", flush=True)
            await server.serve_forever()
    finally:
        listener.close()
        if uds.exists() and uds.stat().st_ino == inode:
            uds.unlink()
        ray.shutdown()


if __name__ == "__main__":
    try:
        asyncio.run(serve())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
