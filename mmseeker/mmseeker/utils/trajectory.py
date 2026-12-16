"""MMSeeker trajectory recorder."""

import json
import os
import uuid
from datetime import datetime, timezone

from mmseeker.config import config


def _private_file(path, flags):
    return os.open(path, flags, 0o600)


class BaseTrajectoryRecorder:
    """Lossless inference log. Visual files are referenced, never inlined."""

    def __init__(
        self,
        question,
        model_name,
        system_prompt,
        sampling,
        budgets,
        browser_config=None,
        user_image=None,
        user_images=None,
    ):
        if user_images is None:
            user_images = [user_image] if user_image else []
        started_local = datetime.now().astimezone()
        self.data = {
            "trajectory_id": uuid.uuid4().hex,
            "question": question,
            "user_images": user_images,
            "user_image": user_images[0] if user_images else None,
            "model": model_name,
            "system_prompt": system_prompt,
            "sampling": sampling,
            "budgets": budgets,
            "browser_config": browser_config or {},
            "started_at": datetime.now(timezone.utc).isoformat(),
            "started_at_local": started_local.isoformat(),
            "run_date_local": started_local.date().isoformat(),
            "steps": [],
            "visual_observation_history": [],
            "final_answer": None,
            "source_urls": [],
            "termination_reason": None,
            "errors": [],
            "counters": {},
        }
        self.path = None

    def record_step(
        self,
        step,
        raw_outputs,
        action,
        observation,
        latency_ms,
        model_images=None,
        observation_image=None,
        error=None,
        model_thoughts=None,
        note_updates=None,
        model_input=None,
        model_inputs=None,
        validation_errors=None,
    ):
        recorded_inputs = model_inputs or (
            [model_input] if model_input else []
        )
        entry = {
            "step": step,
            "raw_model_outputs": raw_outputs,
            "model_thoughts": model_thoughts or [],
            "note_updates": note_updates or [],
            "parsed_action": action,
            "tool_observation": observation,
            "latency_ms": round(latency_ms, 2),
            "model_visual_inputs": model_images or {},
            "observation_visual": observation_image,
            "error": error,
            "model_input": recorded_inputs[0]
            if recorded_inputs
            else model_input,
            "model_inputs": recorded_inputs,
            "validation_errors": validation_errors or [],
        }
        self.data["steps"].append(entry)
        if observation_image:
            self.data["visual_observation_history"].append(observation_image)
        if error:
            self.data["errors"].append({"step": step, **error})

    def finish(self, answer, termination_reason, counters, source_urls=None):
        self.data["final_answer"] = answer
        self.data["source_urls"] = source_urls or []
        self.data["termination_reason"] = termination_reason
        self.data["counters"] = counters
        self.data["finished_at"] = datetime.now(timezone.utc).isoformat()

    def export(self, path=None):
        started_local = datetime.fromisoformat(self.data["started_at_local"])
        timestamp = started_local.strftime("%Y%m%dT%H%M%S%z")
        path = path or os.path.join(
            config.TRAJECTORY_DIR,
            f"traj_{timestamp}_{self.data['trajectory_id'][:12]}.json",
        )
        with open(path, "w", encoding="utf-8", opener=_private_file) as handle:
            json.dump(self.data, handle, ensure_ascii=False, indent=2)
        self.path = path
        return path

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def replay(path):
        """Yield the exact recorded action/observation sequence without live tools."""
        trajectory = TrajectoryRecorder.load(path)
        for step in trajectory.get("steps", []):
            yield {
                "step": step["step"],
                "action": step.get("parsed_action"),
                "thoughts": step.get("model_thoughts", []),
                "observation": step.get("tool_observation"),
                "model_visual_inputs": step.get("model_visual_inputs", {}),
                "observation_visual": step.get("observation_visual"),
            }


class TrajectoryRecorder(BaseTrajectoryRecorder):
    def export(self, path=None):
        started_local = datetime.fromisoformat(self.data["started_at_local"])
        timestamp = started_local.strftime("%Y%m%dT%H%M%S%z")
        path = path or os.path.join(
            config.TRAJECTORY_DIR,
            f"traj_v2_{timestamp}_{self.data['trajectory_id'][:12]}.json",
        )
        with open(path, "w", encoding="utf-8", opener=_private_file) as handle:
            json.dump(self.data, handle, ensure_ascii=False, indent=2)
        self.path = path
        return path
