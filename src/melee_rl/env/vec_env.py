"""Fault-tolerant multiprocessing vectorized environment for parallel Slippi workers."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from melee_rl.config import DolphinConfig, EnvConfig
from melee_rl.env.melee_env import MeleeEnv
from melee_rl.env.observation import continuous_obs_dim
from melee_rl.model.policy import RecurrentActorCritic


class _CheckpointOpponent:
    """Wraps a frozen RecurrentActorCritic checkpoint as a Port 2 opponent policy."""

    def __init__(self, checkpoint_path: str) -> None:
        self.model, _ = RecurrentActorCritic.load(checkpoint_path, device="cpu")
        self.model.eval()
        self.include_opp_ledge = (
            self.model.continuous_dim == continuous_obs_dim(4, include_opp_ledge=True)
        )
        self.hidden = self.model.initial_hidden(1, device="cpu")

    def __call__(self, obs: Dict[str, np.ndarray], reset_hidden: bool) -> Tuple[int, int, int]:
        if reset_hidden:
            self.hidden = self.model.initial_hidden(1, device="cpu")
        cont = torch.from_numpy(obs["continuous"]).unsqueeze(0)
        act_ids = torch.from_numpy(obs["action_ids"]).unsqueeze(0)
        actions, _, _, self.hidden = self.model.act(cont, act_ids, self.hidden, deterministic=False)
        a = actions[0].tolist()
        return (int(a[0]), int(a[1]), int(a[2]))


def _worker_loop(
    conn: Any,
    worker_id: int,
    dolphin_dict: dict,
    env_dict: dict,
    port_offset: int,
) -> None:
    try:
        os.setsid()
    except OSError:
        pass
    torch.set_num_threads(1)
    d_cfg = DolphinConfig(**dolphin_dict)
    e_cfg = EnvConfig(**env_dict)
    env = MeleeEnv(
        dolphin_config=d_cfg,
        env_config=e_cfg,
        worker_id=worker_id,
        port_offset=port_offset,
    )
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                obs, info = env.reset(options=data)
                conn.send(("ok", (obs, info)))
            elif cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                if terminated or truncated:
                    final_info = dict(info)
                    obs, _ = env.reset()
                    conn.send(("ok", (obs, reward, True, final_info)))
                else:
                    conn.send(("ok", (obs, reward, False, info)))
            elif cmd == "set_opponent":
                kind = data["kind"]
                if kind == "cpu":
                    env.set_cpu_level(int(data["level"]))
                elif kind == "checkpoint":
                    env.set_opponent_policy(_CheckpointOpponent(data["path"]))
                conn.send(("ok", None))
            elif cmd == "set_shaping_scale":
                env.set_shaping_scale(float(data))
                conn.send(("ok", None))
            elif cmd == "close":
                break
    except Exception as exc:
        try:
            conn.send(("err", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
    finally:
        env.close()
        conn.close()


class MeleeVecEnv:
    """Runs `num_workers` isolated Slippi Dolphin processes in parallel with auto-restart."""

    def __init__(
        self,
        num_workers: int,
        dolphin_config: DolphinConfig | None = None,
        env_config: EnvConfig | None = None,
        port_offset: int = 0,
    ) -> None:
        self.num_workers = num_workers
        self.dolphin_config = dolphin_config or DolphinConfig()
        self.env_config = env_config or EnvConfig()
        self.port_offset = port_offset

        self._ctx = mp.get_context("spawn")
        self._conns: List[Any] = []
        self._procs: List[Any] = []
        self._opponent_specs: List[dict] = [
            {"kind": "cpu", "level": self.env_config.cpu_level}
            for _ in range(num_workers)
        ]
        self._shaping_scale = self.env_config.shaping_scale
        self._restart_counter = 0

        for i in range(num_workers):
            conn, proc = self._spawn_worker(i, self.port_offset)
            self._conns.append(conn)
            self._procs.append(proc)

    def _spawn_worker(self, worker_id: int, port_offset: int) -> Tuple[Any, Any]:
        parent_conn, child_conn = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=_worker_loop,
            args=(
                child_conn,
                worker_id,
                asdict(self.dolphin_config),
                asdict(self.env_config),
                port_offset,
            ),
            daemon=False,
        )
        proc.start()
        child_conn.close()
        return parent_conn, proc

    @staticmethod
    def _kill_proc_group(proc: Any) -> None:
        """Terminate a worker and its entire child process group (including Slippi Dolphin)."""
        pid = proc.pid
        if pid is not None:
            # Slippi Dolphin ignores a single SIGTERM, so always follow up with SIGKILL
            # on the entire process group even if the Python worker already exited.
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(pid, sig)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)

    def _restart_worker(self, idx: int, max_attempts: int = 3) -> Dict[str, np.ndarray]:
        last_err = "unknown"
        for _ in range(max_attempts):
            try:
                self._conns[idx].close()
            except Exception:
                pass
            self._kill_proc_group(self._procs[idx])

            self._restart_counter += 1
            fresh_offset = self.port_offset + self.num_workers + (self._restart_counter * 10)
            conn, proc = self._spawn_worker(idx, fresh_offset)
            self._conns[idx] = conn
            self._procs[idx] = proc

            conn.send(("set_opponent", self._opponent_specs[idx]))
            status, payload = self._recv_with_timeout(idx, self.dolphin_config.startup_timeout_sec)
            if status != "ok":
                last_err = str(payload)
                continue
            conn.send(("set_shaping_scale", self._shaping_scale))
            status, payload = self._recv_with_timeout(idx, self.dolphin_config.startup_timeout_sec)
            if status != "ok":
                last_err = str(payload)
                continue
            conn.send(("reset", None))
            status, payload = self._recv_with_timeout(idx, self.dolphin_config.startup_timeout_sec)
            if status == "ok":
                return payload[0]
            last_err = str(payload)
        raise RuntimeError(f"Worker {idx} failed to restart after {max_attempts} attempts: {last_err}")

    def _recv_with_timeout(self, idx: int, timeout: float) -> Tuple[str, Any]:
        if not self._conns[idx].poll(timeout):
            return ("err", f"Timeout after {timeout}s")
        try:
            return self._conns[idx].recv()
        except EOFError:
            return ("err", "Worker pipe closed unexpectedly")

    def reset(self) -> Dict[str, np.ndarray]:
        for conn in self._conns:
            conn.send(("reset", None))

        obs_list: List[Dict[str, np.ndarray]] = []
        for i in range(self.num_workers):
            status, payload = self._recv_with_timeout(
                i, self.dolphin_config.startup_timeout_sec
            )
            if status == "ok":
                obs_list.append(payload[0])
            else:
                obs_list.append(self._restart_worker(i))
        return self._stack_obs(obs_list)

    def step(
        self, actions: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        for i, conn in enumerate(self._conns):
            conn.send(("step", actions[i].tolist()))

        obs_list: List[Dict[str, np.ndarray]] = []
        rewards = np.zeros(self.num_workers, dtype=np.float32)
        dones = np.zeros(self.num_workers, dtype=np.float32)
        infos: List[Dict[str, Any]] = []

        for i in range(self.num_workers):
            status, payload = self._recv_with_timeout(
                i, self.dolphin_config.step_timeout_sec
            )
            if status == "ok":
                obs, r, d, info = payload
                obs_list.append(obs)
                rewards[i] = float(r)
                dones[i] = 1.0 if d else 0.0
                infos.append(info)
            else:
                # Recover gracefully from hung/crashed Dolphin worker
                obs = self._restart_worker(i)
                obs_list.append(obs)
                rewards[i] = 0.0
                dones[i] = 1.0
                infos.append({"worker_restarted": True, "error": str(payload)})

        return self._stack_obs(obs_list), rewards, dones, infos

    def set_opponent(self, worker_idx: int, spec: dict) -> None:
        self._opponent_specs[worker_idx] = spec
        self._conns[worker_idx].send(("set_opponent", spec))
        self._recv_with_timeout(worker_idx, self.dolphin_config.step_timeout_sec)

    def set_all_cpu_level(self, level: int) -> None:
        for i in range(self.num_workers):
            self.set_opponent(i, {"kind": "cpu", "level": int(level)})

    def set_shaping_scale(self, scale: float) -> None:
        self._shaping_scale = float(scale)
        for i, conn in enumerate(self._conns):
            conn.send(("set_shaping_scale", self._shaping_scale))
            self._recv_with_timeout(i, self.dolphin_config.step_timeout_sec)

    @staticmethod
    def _stack_obs(obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        return {
            "continuous": np.stack([o["continuous"] for o in obs_list], axis=0),
            "action_ids": np.stack([o["action_ids"] for o in obs_list], axis=0),
        }

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                self._kill_proc_group(proc)
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
