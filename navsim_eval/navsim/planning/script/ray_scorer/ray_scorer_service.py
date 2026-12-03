"""Ray-based scorer service (no HTTP).

Process model:
- Server process creates a named ScorerManager actor which owns a pool of ScorerActor workers.
- RPC gateway connects to Ray and forwards UDS requests to the manager.

This variant supports optional multi-cache routing:
- If `CACHE_PATH_0`, `CACHE_PATH_1`, ... are provided, route by token suffix `-00x`.
- Otherwise, use `CACHE_PATH`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import hydra
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from navsim.common.dataclasses import Trajectory
from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import AbstractTrafficAgentsPolicy

logger = logging.getLogger(__name__)


_TOKEN_SUFFIX_RE = re.compile(r"-00(?P<idx>\d+)$")


def _extract_cache_idx(token: str) -> Optional[int]:
    m = _TOKEN_SUFFIX_RE.search(str(token))
    if not m:
        return None
    try:
        return int(m.group("idx"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# EC (two_frame_extended_comfort) calculation - standalone utility
# ---------------------------------------------------------------------------

def calculate_two_frame_extended_comfort(
    current_states: np.ndarray,
    prev_states: np.ndarray,
    interval_length_s: float,
    observation_interval_s: float,
) -> float:
    """Compute EC (two_frame_extended_comfort) from ego simulated states.

    This mirrors `SceneAggregator._compute_two_frame_comfort`:
    - `current_states` and `prev_states` are arrays of ego states for the predicted proposal.
    - The two frames must be adjacent: observation_interval_s must be in (0, 0.55).

    Args:
        current_states: Ego simulated states for current frame (N x state_dim).
        prev_states: Ego simulated states for previous frame (N x state_dim).
        interval_length_s: Simulation interval length (typically 0.1s).
        observation_interval_s: Time gap between the two observations (typically 0.5s).

    Returns:
        EC score in [0, 1].
    """
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
        ego_is_two_frame_extended_comfort,
    )

    current_states = np.asarray(current_states, dtype=np.float64)
    prev_states = np.asarray(prev_states, dtype=np.float64)

    if not (0.0 < float(observation_interval_s) < 0.55):
        raise ValueError(f"Invalid observation interval: {observation_interval_s}")

    overlap_start = round(float(observation_interval_s) / float(interval_length_s))
    if overlap_start <= 0:
        raise ValueError(
            f"Invalid overlap_start={overlap_start} (interval={observation_interval_s}, dt={interval_length_s})"
        )

    current_states_overlap = current_states[:-overlap_start]
    prev_states_overlap = prev_states[overlap_start:]

    n_overlap = int(current_states_overlap.shape[0])
    time_point_s = np.arange(n_overlap, dtype=np.float64) * float(interval_length_s)

    two_frame_comfort = ego_is_two_frame_extended_comfort(
        current_states_overlap[None, :],
        prev_states_overlap[None, :],
        time_point_s,
    )[0].astype(np.float64)

    return float(two_frame_comfort)


def _discover_cache_paths() -> Dict[int, str]:
    paths: Dict[int, str] = {}

    # Special: navtrain cache (tokens without "-00x" suffix).
    navtrain_path = os.getenv("CACHE_PATH_NAVTRAIN", "") or os.getenv("NAVTRAIN_CACHE_PATH", "")
    if navtrain_path:
        # Use a negative idx to avoid colliding with simscale round indices.
        paths[-1] = str(navtrain_path)

    # Special: navtest cache (tokens without "-00x" suffix, same routing as navtrain).
    navtest_path = os.getenv("CACHE_PATH_NAVTEST", "")
    if navtest_path:
        # Use -2 for navtest to distinguish from navtrain (-1).
        paths[-2] = str(navtest_path)

    # Discover CACHE_PATH_<idx>
    for k, v in os.environ.items():
        if not k.startswith("CACHE_PATH_"):
            continue
        suffix = k[len("CACHE_PATH_") :]
        if not suffix.isdigit():
            continue
        idx = int(suffix)
        if v:
            paths[idx] = str(v)

    if paths:
        return dict(sorted(paths.items(), key=lambda kv: kv[0]))

    fallback = os.getenv("CACHE_PATH", "")
    if fallback:
        return {0: str(fallback)}

    return {}


def _collect_runtime_env_vars() -> Dict[str, str]:
    keys = [
        "CACHE_PATH",
        "CACHE_PATH_NAVTRAIN",
        "CACHE_PATH_NAVTEST",
        "NAVTRAIN_CACHE_PATH",
        *(k for k in os.environ if k.startswith("CACHE_PATH_") and k[11:].isdigit()),
        "NAVSIM_EXPERIMENT_NAME",
        "NUPLAN_MAP_VERSION",
        "NUPLAN_MAPS_ROOT",
        "NAVSIM_EXP_ROOT",
        "NAVSIM_DEVKIT_ROOT",
        "OPENSCENE_DATA_ROOT",
    ]
    env_vars: Dict[str, str] = {}
    for key in keys:
        val = os.getenv(key)
        if val:
            env_vars[key] = str(val)
    return env_vars


def _ensure_hydra_initialized() -> None:
    if GlobalHydra.instance().is_initialized():
        return
    # Use a stable, absolute config dir to work both from editable installs and repo checkouts.
    config_dir = Path(__file__).resolve().parents[1] / "config" / "pdm_scoring"
    hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None)


def compose_cfg() -> DictConfig:
    _ensure_hydra_initialized()
    cfg = hydra.compose(config_name="default_run_pdm_score_server")
    cfg.experiment_name = os.getenv("NAVSIM_EXPERIMENT_NAME", "ray_scorer")

    # Keep metric_cache_path consistent for legacy single-cache deployments.
    # IMPORTANT: do not dereference cfg.metric_cache_path unless necessary, because the Hydra config may contain
    # env interpolations (e.g., ${oc.env:NAVSIM_EXP_ROOT}) that are not set during import-time smoke tests.
    cache_paths = _discover_cache_paths()
    if cache_paths:
        cfg.metric_cache_path = cache_paths[min(cache_paths.keys())]
    else:
        cache_path_env = os.getenv("CACHE_PATH", "")
        if cache_path_env:
            cfg.metric_cache_path = cache_path_env

    return cfg


def calculate_pdms(score_dict: Dict) -> float:
    return (
        score_dict["no_at_fault_collisions"]
        * score_dict["drivable_area_compliance"]
        * (
            5 * score_dict["ego_progress"]
            + 5 * score_dict["time_to_collision_within_bound"]
            + 2 * score_dict["history_comfort"]
        )
        / 12
    )


def calculate_scaled_pdms(
    score_dict: Dict,
    gamma: Tuple[float, float, float] = (0.5, 0.5, 1.0),
    weights: Tuple[int, int, int] = (5, 5, 2),
) -> float:
    no_coll = score_dict.get("no_at_fault_collisions", 1.0)
    drive = score_dict.get("drivable_area_compliance", 1.0)
    if no_coll == 0 or drive == 0:
        return 0.0

    ego = np.clip(score_dict.get("ego_progress", 0.0), 0.0, 1.0)
    ttc = np.clip(score_dict.get("time_to_collision_within_bound", 0.0), 0.0, 1.0)
    comfort = np.clip(score_dict.get("history_comfort", 0.0), 0.0, 1.0)

    def focal_map(x: float, g: float) -> float:
        return 1.0 - (1.0 - x) ** g

    ego_f = focal_map(float(ego), float(gamma[0]))
    ttc_f = focal_map(float(ttc), float(gamma[1]))
    comfort_f = focal_map(float(comfort), float(gamma[2]))

    weighted_sum = weights[0] * ego_f + weights[1] * ttc_f + weights[2] * comfort_f
    total_weight = float(sum(weights))
    return float(np.clip(weighted_sum / total_weight, 0.0, 1.0))


@dataclass(frozen=True)
class CacheConfig:
    mode: str
    lru_size: int
    preload_limit: int


def _build_metric_cache_getter(
    loader: MetricCacheLoader,
    cache_cfg: CacheConfig,
) -> Tuple[Callable[[str], MetricCache], int]:
    mode = cache_cfg.mode.lower()

    if mode == "preload_all":
        metric_cache_dict: Dict[str, MetricCache] = {}
        tokens = list(loader.tokens)
        if cache_cfg.preload_limit > 0:
            tokens = tokens[: cache_cfg.preload_limit]

        logger.warning("[ray] Preloading ALL metric caches into RAM (mode=preload_all)")
        t0 = time.perf_counter()
        for i, token in enumerate(tokens, start=1):
            metric_cache_dict[token] = loader.get_from_token(token)
            if i % 1000 == 0:
                logger.info("[ray] preload progress: %s/%s", i, len(tokens))
        logger.warning("[ray] preload done: %s tokens in %.2fs", len(metric_cache_dict), time.perf_counter() - t0)
        return metric_cache_dict.__getitem__, len(metric_cache_dict)

    if mode == "lru":

        @lru_cache(maxsize=cache_cfg.lru_size)
        def _cached_load(token: str) -> MetricCache:
            return loader.get_from_token(token)

        return _cached_load, 0

    return loader.get_from_token, 0


class ScorerActorImpl:
    def __init__(
        self,
        cache_mode: str = "lru",
        lru_size: int = 1024,
        preload_limit: int = 0,
        reuse_sim_scorer: bool = True,
        log_level: str = "INFO",
    ) -> None:
        logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO))

        self.cfg: DictConfig = compose_cfg()

        self.cache_cfg = CacheConfig(mode=cache_mode, lru_size=int(lru_size), preload_limit=int(preload_limit))

        self.cache_paths = _discover_cache_paths()
        if not self.cache_paths:
            raise RuntimeError(
                "No metric cache path configured. Set CACHE_PATH (single) or CACHE_PATH_0/CACHE_PATH_1/... (multi)."
            )

        # Per-cache backends. For lru/disk we lazily init on first use to reduce startup overhead
        # (especially important when you assemble multiple cache sources).
        self.metric_cache_loaders: Dict[int, MetricCacheLoader] = {}
        self.metric_cache_getters: Dict[int, Callable[[str], MetricCache]] = {}
        self.preloaded_tokens: Dict[int, int] = {}

        if self.cache_cfg.mode.lower() == "preload_all":
            for idx, path in self.cache_paths.items():
                loader = MetricCacheLoader(Path(path))
                getter, preloaded = _build_metric_cache_getter(loader, self.cache_cfg)
                self.metric_cache_loaders[idx] = loader
                self.metric_cache_getters[idx] = getter
                self.preloaded_tokens[idx] = int(preloaded)

        self.reuse_sim_scorer = bool(reuse_sim_scorer)
        self._simulator: Optional[PDMSimulator] = None
        self._scorer: Optional[PDMScorer] = None
        self._traffic_agents_policy: Optional[AbstractTrafficAgentsPolicy] = None

        # Optional mitigation for extremely long runs that touch many unique tokens.
        # This is NOT enabled by default; use a small LRU first.
        self._lru_clear_every = int(os.getenv("NAVSIM_LRU_CLEAR_EVERY", "0") or 0)
        self._n_score_calls = 0

        if self.reuse_sim_scorer:
            self._simulator = instantiate(self.cfg.simulator)
            self._scorer = instantiate(self.cfg.scorer)
            if self.cfg.traffic_agents == "non_reactive":
                self._traffic_agents_policy = instantiate(
                    self.cfg.traffic_agents_policy.non_reactive, self._simulator.proposal_sampling
                )
            elif self.cfg.traffic_agents == "reactive":
                self._traffic_agents_policy = instantiate(
                    self.cfg.traffic_agents_policy.reactive, self._simulator.proposal_sampling
                )
            else:
                raise ValueError(f"Unknown traffic_agents mode: {self.cfg.traffic_agents}")

        logger.info(
            "[ray] ScorerActor ready cache_mode=%s lru=%s preload=%s reuse=%s cache_paths=%s",
            cache_mode,
            lru_size,
            preload_limit,
            self.reuse_sim_scorer,
            self.cache_paths,
        )

    def _select_cache_idx(self, token: str) -> int:
        if len(self.cache_paths) == 1:
            return next(iter(self.cache_paths.keys()))

        idx = _extract_cache_idx(token)
        # No suffix => navtrain or navtest (whichever is configured).
        if idx is None:
            if -1 in self.cache_paths:
                return -1
            if -2 in self.cache_paths:
                return -2
            raise KeyError(
                "token without '-00x' suffix requires CACHE_PATH_NAVTRAIN or CACHE_PATH_NAVTEST, but neither is configured"
            )

        # Suffix -00x => simscale round x.
        if idx in self.cache_paths:
            return int(idx)

        raise KeyError(f"token suffix '-00{idx}' requires CACHE_PATH_{idx}, but it is not configured")

    def _ensure_cache_backend(self, idx: int) -> None:
        if idx in self.metric_cache_getters:
            return
        path = self.cache_paths.get(idx)
        if not path:
            raise KeyError(f"cache backend idx={idx} not configured")

        loader = MetricCacheLoader(Path(path))
        getter, preloaded = _build_metric_cache_getter(loader, self.cache_cfg)
        self.metric_cache_loaders[idx] = loader
        self.metric_cache_getters[idx] = getter
        self.preloaded_tokens[idx] = int(preloaded)

    def get_metric_cache(self, token: str) -> MetricCache:
        idx = self._select_cache_idx(token)
        self._ensure_cache_backend(idx)
        getter = self.metric_cache_getters[idx]
        return getter(token)

    def _get_objects(self) -> Tuple[PDMSimulator, PDMScorer, AbstractTrafficAgentsPolicy]:
        if (
            self.reuse_sim_scorer
            and self._simulator is not None
            and self._scorer is not None
            and self._traffic_agents_policy is not None
        ):
            return self._simulator, self._scorer, self._traffic_agents_policy

        simulator: PDMSimulator = instantiate(self.cfg.simulator)
        scorer: PDMScorer = instantiate(self.cfg.scorer)

        if self.cfg.traffic_agents == "non_reactive":
            traffic_agents_policy: AbstractTrafficAgentsPolicy = instantiate(
                self.cfg.traffic_agents_policy.non_reactive, simulator.proposal_sampling
            )
        elif self.cfg.traffic_agents == "reactive":
            traffic_agents_policy = instantiate(self.cfg.traffic_agents_policy.reactive, simulator.proposal_sampling)
        else:
            raise ValueError(f"Unknown traffic_agents mode: {self.cfg.traffic_agents}")

        return simulator, scorer, traffic_agents_policy

    def ping(self) -> Dict:
        lru_stats: Dict[int, Dict[str, object]] = {}
        for idx, getter in self.metric_cache_getters.items():
            info = None
            try:
                if hasattr(getter, "cache_info"):
                    info = getter.cache_info()  # type: ignore[attr-defined]
            except Exception:
                info = None

            if info is not None:
                lru_stats[int(idx)] = {
                    "hits": int(getattr(info, "hits", 0)),
                    "misses": int(getattr(info, "misses", 0)),
                    "maxsize": getattr(info, "maxsize", None),
                    "currsize": int(getattr(info, "currsize", 0)),
                }

        return {
            "status": "ok",
            "cache_mode": self.cache_cfg.mode,
            "lru_size": int(self.cache_cfg.lru_size) if self.cache_cfg.mode.lower() == "lru" else None,
            "preloaded_tokens": dict(self.preloaded_tokens),
            "cache_paths": dict(self.cache_paths),
            "lru_backends": lru_stats,
            "lru_clear_every": int(self._lru_clear_every),
            "score_calls": int(self._n_score_calls),
        }

    def _maybe_clear_lru(self) -> None:
        if self._lru_clear_every <= 0:
            return
        if self._n_score_calls <= 0:
            return
        if (self._n_score_calls % self._lru_clear_every) != 0:
            return
        cleared = 0
        for getter in self.metric_cache_getters.values():
            try:
                if hasattr(getter, "cache_clear"):
                    getter.cache_clear()  # type: ignore[attr-defined]
                    cleared += 1
            except Exception:
                pass
        if cleared:
            logger.warning("[ray] Cleared %s LRU backends after %s score calls", cleared, self._n_score_calls)

    def score(self, token: str, poses: List[List[float]], verbose: bool = False, req_id: Optional[int] = None) -> Dict:
        self._n_score_calls += 1
        self._maybe_clear_lru()
        t0 = time.perf_counter()
        metric_cache = self.get_metric_cache(token)
        t1 = time.perf_counter()

        simulator, scorer, traffic_agents_policy = self._get_objects()
        trajectory = Trajectory(poses=np.array(poses))

        score_row, _ego_simulated_states = pdm_score(
            metric_cache=metric_cache,
            model_trajectory=trajectory,
            future_sampling=simulator.proposal_sampling,
            simulator=simulator,
            scorer=scorer,
            traffic_agents_policy=traffic_agents_policy,
        )
        t2 = time.perf_counter()

        score_dict = score_row.to_dict(orient="records")[0]
        score_dict["pdms"] = score_dict.get("pdm_score", calculate_pdms(score_dict))
        score_dict["pdms_scaled"] = calculate_scaled_pdms(score_dict)
        score_dict["_req_id"] = req_id

        if verbose:
            score_dict["token"] = token
            score_dict["visual"] = ""
            score_dict["_timing_s"] = {
                "load_metric_cache": float(t1 - t0),
                "pdm_score": float(t2 - t1),
                "total": float(t2 - t0),
            }

        return score_dict

    def score_group(
        self,
        token: str,
        poses: List[List[List[float]]],
        verbose: bool = False,
        req_id: Optional[int] = None,
    ) -> List[Dict]:
        self._n_score_calls += 1
        self._maybe_clear_lru()
        metric_cache = self.get_metric_cache(token)
        simulator, scorer, traffic_agents_policy = self._get_objects()
        results: List[Dict] = []

        for pose in poses:
            trajectory = Trajectory(poses=np.array(pose))

            score_row, _ego_simulated_states = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
                traffic_agents_policy=traffic_agents_policy,
            )

            score_dict = score_row.to_dict(orient="records")[0]
            score_dict["pdms"] = score_dict.get("pdm_score", calculate_pdms(score_dict))
            score_dict["pdms_scaled"] = calculate_scaled_pdms(score_dict)
            score_dict["_req_id"] = req_id
            if verbose:
                score_dict["visual"] = ""
            results.append(score_dict)

        return results

    def score_with_states(self, token: str, poses: List[List[float]], verbose: bool = False, req_id: Optional[int] = None) -> Dict:
        from navsim.common.enums import SceneFrameType
        from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array

        metric_cache = self.get_metric_cache(token)
        simulator, scorer, traffic_agents_policy = self._get_objects()
        trajectory = Trajectory(poses=np.array(poses))

        score_row, ego_simulated_states = pdm_score(
            metric_cache=metric_cache,
            model_trajectory=trajectory,
            future_sampling=simulator.proposal_sampling,
            simulator=simulator,
            scorer=scorer,
            traffic_agents_policy=traffic_agents_policy,
        )

        score_dict = score_row.to_dict(orient="records")[0]
        score_dict["pdms"] = score_dict.get("pdm_score", calculate_pdms(score_dict))
        score_dict["pdms_scaled"] = calculate_scaled_pdms(score_dict)
        score_dict["_req_id"] = req_id

        score_dict["log_name"] = metric_cache.log_name
        score_dict["frame_type"] = str(metric_cache.scene_type.name) if hasattr(metric_cache.scene_type, "name") else str(metric_cache.scene_type)
        score_dict["start_time"] = float(metric_cache.timepoint.time_s)
        score_dict["interval_length_s"] = float(simulator.proposal_sampling.interval_length)
        score_dict["ego_simulated_states"] = ego_simulated_states

        # For EC human filter: also return human_simulated_states if scene is ORIGINAL
        human_simulated_states = None
        if scorer._config.human_penalty_filter and metric_cache.scene_type == SceneFrameType.ORIGINAL:
            initial_ego_state = metric_cache.ego_state
            human_trajectory = transform_trajectory(metric_cache.human_trajectory, initial_ego_state)
            human_states = get_trajectory_as_array(human_trajectory, simulator.proposal_sampling, initial_ego_state.time_point)
            human_simulated_states = simulator.simulate_proposals(human_states[None, ...], initial_ego_state)[0]

        score_dict["human_simulated_states"] = human_simulated_states

        if verbose:
            score_dict["token"] = token
            score_dict["visual"] = ""

        return score_dict

    def score_epdms_with_ec(
        self,
        now_token: str,
        now_poses: List[List[float]],
        prev_token: str,
        prev_poses: List[List[float]],
        verbose: bool = False,
        req_id: Optional[int] = None,
    ) -> Dict:
        simulator, scorer, traffic_agents_policy = self._get_objects()

        prev_cache = self.get_metric_cache(prev_token)
        prev_traj = Trajectory(poses=np.array(prev_poses))
        prev_row, prev_states = pdm_score(
            metric_cache=prev_cache,
            model_trajectory=prev_traj,
            future_sampling=simulator.proposal_sampling,
            simulator=simulator,
            scorer=scorer,
            traffic_agents_policy=traffic_agents_policy,
        )

        now_cache = self.get_metric_cache(now_token)
        now_traj = Trajectory(poses=np.array(now_poses))
        now_row, now_states = pdm_score(
            metric_cache=now_cache,
            model_trajectory=now_traj,
            future_sampling=simulator.proposal_sampling,
            simulator=simulator,
            scorer=scorer,
            traffic_agents_policy=traffic_agents_policy,
        )

        observation_interval_s = float(now_cache.timepoint.time_s - prev_cache.timepoint.time_s)
        ec = calculate_two_frame_extended_comfort(
            current_states=now_states,
            prev_states=prev_states,
            interval_length_s=float(simulator.proposal_sampling.interval_length),
            observation_interval_s=observation_interval_s,
        )

        score_dict = now_row.to_dict(orient="records")[0]
        weighted_metrics = score_dict["weighted_metrics"].copy()
        weighted_metrics[WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT] = float(ec)
        weighted_metrics_array = score_dict["weighted_metrics_array"]

        weighted_sum = float((weighted_metrics * weighted_metrics_array).sum())
        total_weight = float(weighted_metrics_array.sum())
        weighted_metric_scores = weighted_sum / total_weight if total_weight > 0 else float("nan")

        epdms = float(score_dict["multiplicative_metrics_prod"] * weighted_metric_scores)

        score_dict["two_frame_extended_comfort"] = float(ec)
        score_dict["score"] = epdms
        score_dict["epdms_v2"] = epdms
        score_dict["pdms"] = score_dict.get("pdm_score", calculate_pdms(score_dict))
        score_dict["pdms_scaled"] = calculate_scaled_pdms(score_dict)
        score_dict["_req_id"] = req_id

        if verbose:
            score_dict["token"] = now_token
            score_dict["prev_token"] = prev_token
            score_dict["visual"] = ""
            score_dict["observation_interval_s"] = observation_interval_s

        return score_dict


class ScorerManagerImpl:
    def __init__(
        self,
        num_actors: int,
        cache_mode: str,
        lru_size: int,
        preload_limit: int,
        reuse_sim_scorer: bool,
        actor_num_cpus: float,
        actor_resources: Optional[Dict[str, float]],
        runtime_env_vars: Optional[Dict[str, str]] = None,
        name_prefix: str = "simscale_scorer_actor",
        log_level: str = "INFO",
        scheduler: str = "hash",
    ) -> None:
        import ray

        logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO))

        if num_actors <= 0:
            raise ValueError("num_actors must be > 0")

        self.num_actors = int(num_actors)
        self.name_prefix = name_prefix
        self._actors = []
        self._rr = 0
        self._scheduler = str(scheduler or "hash").lower()

        actor_resources = actor_resources or {}

        runtime_env_vars = dict(runtime_env_vars) if runtime_env_vars else _collect_runtime_env_vars()
        runtime_env = {"env_vars": runtime_env_vars} if runtime_env_vars else None

        ScorerActor = ray.remote(ScorerActorImpl)

        for i in range(self.num_actors):
            actor = (
                ScorerActor.options(
                    name=f"{self.name_prefix}_{i}",
                    num_cpus=float(actor_num_cpus),
                    resources=actor_resources,
                    runtime_env=runtime_env,
                )
                .remote(
                    cache_mode=cache_mode,
                    lru_size=int(lru_size),
                    preload_limit=int(preload_limit),
                    reuse_sim_scorer=bool(reuse_sim_scorer),
                    log_level=log_level,
                )
            )
            self._actors.append(actor)

        logger.warning(
            "[ray] ScorerManager created %s actors (num_cpus=%.2f resources=%s)",
            self.num_actors,
            float(actor_num_cpus),
            actor_resources,
        )

        if runtime_env_vars:
            logger.warning("[ray] Worker runtime_env.env_vars set: %s", sorted(runtime_env_vars.keys()))
            for k in sorted(runtime_env_vars.keys()):
                if k.startswith("CACHE_PATH"):
                    logger.warning("[ray] Worker runtime_env.env_vars %s=%s", k, runtime_env_vars[k])

    @staticmethod
    def _stable_hash_u32(s: str) -> int:
        import zlib

        return int(zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF)

    def _pick_actor(self, token: str) -> object:
        if not self._actors:
            raise RuntimeError("no actors")

        if self._scheduler in {"rr", "round_robin"}:
            actor = self._actors[self._rr % len(self._actors)]
            self._rr += 1
            return actor

        # Default: stable hash routing => repeated requests for the same token hit the same actor,
        # which improves per-actor LRU hit rate and avoids duplicate loads across actors.
        h = self._stable_hash_u32(str(token))
        return self._actors[h % len(self._actors)]

    async def ping(self) -> Dict:
        await asyncio.gather(*(actor.ping.remote() for actor in self._actors))
        return {"status": "ok", "num_actors": self.num_actors, "name_prefix": self.name_prefix}

    async def score(self, token: str, poses: List[List[float]], verbose: bool = False, req_id: Optional[int] = None):
        actor = self._pick_actor(token)
        return await actor.score.remote(token=token, poses=poses, verbose=verbose, req_id=req_id)

    async def score_group(
        self,
        token: str,
        poses: List[List[List[float]]],
        verbose: bool = False,
        req_id: Optional[int] = None,
    ):
        actor = self._pick_actor(token)
        return await actor.score_group.remote(token=token, poses=poses, verbose=verbose, req_id=req_id)

    async def score_with_states(
        self,
        token: str,
        poses: List[List[float]],
        verbose: bool = False,
        req_id: Optional[int] = None,
    ):
        actor = self._pick_actor(token)
        return await actor.score_with_states.remote(token=token, poses=poses, verbose=verbose, req_id=req_id)

    async def score_epdms_with_ec(
        self,
        now_token: str,
        now_poses: List[List[float]],
        prev_token: str,
        prev_poses: List[List[float]],
        verbose: bool = False,
        req_id: Optional[int] = None,
    ):
        # Use now_token for scheduling (it dominates cache usage and determines output).
        actor = self._pick_actor(now_token)
        return await actor.score_epdms_with_ec.remote(
            now_token=now_token,
            now_poses=now_poses,
            prev_token=prev_token,
            prev_poses=prev_poses,
            verbose=verbose,
            req_id=req_id,
        )

    async def score_rr(self, token: str, poses: List[List[float]], verbose: bool = False, req_id: Optional[int] = None):
        actor = self._pick_actor(token)
        return await actor.score.remote(token=token, poses=poses, verbose=verbose, req_id=req_id)
