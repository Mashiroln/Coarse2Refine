import base64
import io
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.curious_vla.curious_vla_client import CuriousVLAClient
from navsim.common.dataclasses import SensorConfig, Trajectory
from .trajectory import driving_prompt, physical_waypoints, refined_waypoints


class Coarse2RefineAgent(AbstractAgent):
    def __init__(self, config, trajectory_sampling):
        super().__init__(trajectory_sampling, requires_scene=True)
        self.config = config
        self.client = None

    def name(self):
        return "Coarse2Refine"

    def get_sensor_config(self):
        return SensorConfig(cam_f0=[3], cam_l0=False, cam_l1=False, cam_l2=False,
                            cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False, lidar_pc=False)

    def initialize(self):
        if self.config["variant"] not in ("navtrain", "simscale"):
            raise ValueError("Choose the navtrain or simscale checkpoint variant.")
        urls = self.config["server_urls"].split(",")
        self.client = CuriousVLAClient(self.config["model_name_or_path"], server_urls=urls)

    def compute_trajectory(self, agent_input, scene):
        history = agent_input.ego_statuses[-4:]
        intents = ("turn left", "go straight", "turn right", "unknown")
        intent = next((name for name, flag in zip(intents, history[-1].driving_command) if flag), "unknown")
        token = scene.scene_metadata.initial_token
        record = {"token": token}
        try:
            image = agent_input.cameras[-1].cam_f0.image
            if image is None:
                raise ValueError("Missing front-camera image.")
            buf = io.BytesIO()
            Image.fromarray(image).convert("RGB").save(buf, format="JPEG")
            uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            messages = {
                "images": [uri],
                "messages": [{"role": "user", "content": driving_prompt(intent, [s.ego_pose for s in history])}],
            }
            poses, response = self.client.forward(messages, trajectory_parser=refined_waypoints, max_tokens=3072)
            poses = physical_waypoints(poses, self.config["variant"])
            record["server_output"] = response
        except Exception as error:
            logging.getLogger(__name__).warning("Constant-velocity fallback for %s: %s", token, error)
            record["fallback"] = "constant_velocity"
            poses = np.zeros((8, 3))
            poses[:, 0] = np.arange(1, 9) * 0.5 * float(history[-1].ego_velocity[0])
        if self.config.get("log_path"):
            folder = Path(self.config["log_path"])
            folder.mkdir(parents=True, exist_ok=True)
            record["trajectory_se2"] = poses.tolist()
            with (folder / "detailed_logs.jsonl").open("a") as log:
                log.write(json.dumps(record, separators=(",", ":")) + "\n")
        return Trajectory(poses=poses.astype(np.float32), trajectory_sampling=self._trajectory_sampling)
