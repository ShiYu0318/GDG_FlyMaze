"""Train SAC on a custom course with optional balanced demonstration replay."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.vec_env import VecNormalize

from flymaze.custom_map_runtime import make_map_definition
from flymaze.custom_maps import read_grid_map
from flymaze.env import FlyMazeEnv
from flymaze.evaluation import evaluate_agent
from flymaze.maps import MAPS
from flymaze.obstacle_sensor import anatomical_heading
from flymaze.ppo import SB3AgentAdapter, SymmetricPPOActionWrapper


class BalancedReplay(ReplayBuffer):
    """Keep successful teacher transitions separate from the online ring buffer."""

    demonstrations: ReplayBuffer | None = None

    def sample(self, batch_size: int, env: VecNormalize | None = None) -> ReplayBufferSamples:
        if self.demonstrations is None:
            raise RuntimeError("Attach demonstration data before training")
        offline = self.demonstrations.sample(batch_size // 2, env)
        online = super().sample(batch_size - batch_size // 2, env)
        return ReplayBufferSamples(
            torch.cat((offline.observations, online.observations)),
            torch.cat((offline.actions, online.actions)),
            torch.cat((offline.next_observations, online.next_observations)),
            torch.cat((offline.dones, online.dones)),
            torch.cat((offline.rewards, online.rewards)),
        )


class TimeBudget(BaseCallback):
    def __init__(self, deadline: float) -> None:
        super().__init__()
        self.deadline = deadline

    def _on_step(self) -> bool:
        return perf_counter() < self.deadline


Transition = tuple[np.ndarray, np.ndarray, list[float], float, bool, bool]


def collect_episode(
    map_id: str, seed: int, lateral_offset: float
) -> tuple[list[Transition], bool, str | None]:
    env = FlyMazeEnv(map_id, spawn_position_mm=(0.0, lateral_offset, 0.8))
    points = env.map_definition.route.waypoints_xy_mm
    corners = [
        b
        for a, b, c in zip(points, points[1:], points[2:], strict=False)
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1])
    ]
    corners.append(points[-1])
    transitions = []
    target = 0
    try:
        obs, _ = env.reset(seed=seed)
        while True:
            x, y = env.simulation.sample_state().thorax_position[:2]
            hx, hy = anatomical_heading(env.simulation.simulation, "flymaze")[:2]
            tx, ty = corners[target]
            if target + 1 < len(corners) and math.hypot(tx - x, ty - y) < 1.65:
                target += 1
                tx, ty = corners[target]
            error = math.remainder(math.atan2(ty - y, tx - x) - math.atan2(hy, hx), 2 * math.pi)
            forward = np.clip(0.95 - 0.9 * abs(error), 0, 0.85)
            turn = np.clip(0.9 * error - 0.12 * obs[-1], -1, 1)
            nxt, reward, terminated, truncated, info = env.step(
                np.array([forward, turn], np.float32)
            )
            done = terminated or truncated
            transitions.append((obs, nxt, [2 * forward - 1, turn], reward, done, truncated))
            if done:
                return transitions, info["success"], info["success_role"]
            obs = nxt
    finally:
        env.close()


def train(map_path: Path, output: Path, seconds: float, with_demos: bool) -> None:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    spec = read_grid_map(map_path)
    MAPS[spec.map_id] = make_map_definition(spec)
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    records = []
    demos = []
    if with_demos:
        for seed, offset in ((3, 0), (4, 1.0), (5, -1.0)):
            steps, success, role = collect_episode(spec.map_id, seed, offset)
            records.append(
                dict(seed=seed, offset_mm=offset, steps=len(steps), success=success, role=role)
            )
            if success:
                demos.extend(steps)
            print(records[-1], flush=True)
        if not demos:
            raise RuntimeError("No successful teacher episodes")
        observations, next_observations, actions, rewards, ends, timeouts = zip(*demos, strict=True)
        np.savez_compressed(
            output / "demonstrations.npz",
            obs=np.asarray(observations),
            next_obs=np.asarray(next_observations),
            action=np.asarray(actions),
            reward=np.asarray(rewards),
            done=np.asarray(ends),
            timeout=np.asarray(timeouts),
        )
    demo_seconds = perf_counter() - start if with_demos else 0
    env = SymmetricPPOActionWrapper(FlyMazeEnv(spec.map_id))
    try:
        model = SAC(
            "MlpPolicy",
            env,
            seed=7,
            device="cpu",
            learning_rate=0.0003,
            buffer_size=20000,
            batch_size=64,
            learning_starts=64,
            gradient_steps=1,
            policy_kwargs={"net_arch": [64, 64]},
            replay_buffer_class=BalancedReplay if with_demos else ReplayBuffer,
        )
        if with_demos:
            offline = ReplayBuffer(
                len(demos), env.observation_space, env.action_space, device="cpu"
            )
            for obs, nxt, action, reward, done, timeout in demos:
                offline.add(
                    obs,
                    nxt,
                    np.asarray(action),
                    np.asarray([reward]),
                    np.asarray([done]),
                    [{"TimeLimit.truncated": timeout}],
                )
            if not isinstance(model.replay_buffer, BalancedReplay):
                raise TypeError("Expected balanced SAC replay")
            model.replay_buffer.demonstrations = offline
        if perf_counter() >= start + seconds:
            raise RuntimeError("Demonstration collection consumed the time budget")
        model.learn(total_timesteps=10_000_000, callback=TimeBudget(start + seconds))
        model.save(output / "model.zip")
        report = dict(
            map_id=spec.map_id,
            seed=7,
            seconds_budget=seconds,
            elapsed_seconds=perf_counter() - start,
            demo_seconds=demo_seconds,
            demonstration_episodes=records,
            demonstration_steps=len(demos),
            online_steps=model.num_timesteps,
            gradient_updates=model._n_updates,
        )
        (output / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--output", type=Path, help="Train and save to a new directory")
    operation.add_argument("--evaluate", type=Path, help="Load a SAC checkpoint for evaluation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[31, 32, 33])
    parser.add_argument("--seconds", type=float, default=360)
    parser.add_argument("--demonstrations", action="store_true")
    args = parser.parse_args()
    if args.evaluate is None:
        train(args.map, args.output, args.seconds, args.demonstrations)
    else:
        spec = read_grid_map(args.map)
        MAPS[spec.map_id] = make_map_definition(spec)
        agent = SB3AgentAdapter(SAC.load(args.evaluate, device="cpu"))
        print(json.dumps(evaluate_agent(spec.map_id, agent, tuple(args.seeds)), indent=2))
