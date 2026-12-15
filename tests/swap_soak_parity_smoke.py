"""Behavior-swap soak + parity smoke (GPU/sim, manual).

Validates the T1 swap path (Program.bind_scene / DexProgramEnv.swap_program /
Program.detach) on the cameraless lift task. Two checks, both hard-failing:

PARITY — a swapped-in graph built from the same behavior spec must be
indistinguishable from the ctor-built graph. The reusable pattern here is the
CONTROL ROLLOUT: env resets are not bit-deterministic (solver warm-start
drift, reset event randomization), so a naive swap-vs-ctor comparison fails
on env noise, not swap bugs. Instead run THREE identically-seeded rollouts —
ctor-built, control (same program re-rolled, no swap), swapped-in — and
require the swap-vs-control divergence to stay within 10x the ctor-vs-control
divergence (the measured reroll noise floor). A wrap-cache or recovered-state
bug shows up orders of magnitude above that floor.

SOAK — alternate two DIFFERENT behavior specs (A/B, not A/A, so
cross-contamination is visible) for --soak-rounds swap cycles. The lift graph
includes FabricNode, so every cycle exercises detach -> adapter reuse via the
fabric-adapter cache (dextrah.nodes.fabric._ADAPTER_CACHE). The device
footprint must be FLAT: last round within JITTER_MB of
round 2 (round 1 absorbs the one-time settle), and the last-quarter mean
within JITTER_MB of the mid-series mean (monotone tail accrual = leak).
Cached swaps must also stay fast: mean swap time after the first must be
under SWAP_S_BOUND (regression guard against the ~8s adapter-rebuild path).

Needs Isaac Lab + GPU. Run:
  python tests/swap_soak_parity_smoke.py --soak-rounds 12
Reference numbers (L40S, 192 envs): reroll noise floor ~5.1e-3,
cached swap mean 0.44s, 40-round cached soak flat within +/-2MB.
"""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=192)
parser.add_argument("--soak-rounds", type=int, default=12)
parser.add_argument("--parity-steps", type=int, default=20)
args, _ = parser.parse_known_args()

K_PARITY = args.parity_steps
PARITY_SEED = 1234
JITTER_MB = 16
SWAP_S_BOUND = 3.0

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher(headless=True, enable_cameras=False)

import copy  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dextrah.envs.dex_program_env import DexProgramEnv  # noqa: E402
from dextrah.envs.kuka_allegro.lift.program_env_cfg import (  # noqa: E402
    DextrahKukaAllegroLiftProgramEnvCfg as Cfg,
)

failures = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        failures.append(name)


def make_cfg(hand_to_object_weight):
    c = Cfg()
    c.scene.num_envs = args.num_envs
    c.static_params_dict = copy.deepcopy(c.static_params_dict)
    c.static_params_dict["reward_weights"]["hand_to_object_weight"] = hand_to_object_weight
    return c


cfg_a = make_cfg(1.0)
env = DexProgramEnv(cfg_a)
zeros = torch.zeros(args.num_envs, cfg_a.action_space, device=env.device)


def do_swap(c):
    t0 = time.monotonic()
    prog = c.build_program(env)
    old = env.program
    prog.bind_scene()
    env.swap_program(prog, None)  # the cameraless lift builder records no program task
    prog.setup(
        warmup_args={"pre_physics_step": (zeros,)},
        warmup_repeats={"apply_action": c.decimation},
    )
    old.detach()
    return time.monotonic() - t0


def flatten_obs(obs, prefix=""):
    out = {}
    for k, v in obs.items():
        if isinstance(v, dict):
            out.update(flatten_obs(v, prefix + k + "."))
        elif torch.is_tensor(v):
            out[prefix + k] = v.detach().clone()
    return out


def seeded_rollout():
    torch.manual_seed(PARITY_SEED)
    torch.cuda.manual_seed_all(PARITY_SEED)
    np.random.seed(PARITY_SEED)
    random.seed(PARITY_SEED)
    env.reset()
    act_dim = env.action_space.shape[-1]
    obs_frames, rew_frames = [], []
    for t in range(K_PARITY):
        act = 0.2 * torch.sin(torch.full((args.num_envs, act_dim), t / 5.0, device=env.device))
        obs, rew, *_ = env.step(act)
        obs_frames.append(flatten_obs(obs))
        rew_frames.append(rew.detach().clone())
    return obs_frames, rew_frames


def compare(oa, ra, ob, rb):
    worst = {"key": None, "max_abs": 0.0}
    for t in range(K_PARITY):
        for k in oa[t]:
            d = (oa[t][k] - ob[t][k]).abs().max().item()
            if d > worst["max_abs"]:
                worst = {"key": f"t{t}:{k}", "max_abs": d}
        rd = (ra[t] - rb[t]).abs().max().item()
        if rd > worst["max_abs"]:
            worst = {"key": f"t{t}:reward", "max_abs": rd}
    return worst


# ---- PARITY ---------------------------------------------------------------
obs1, rew1 = seeded_rollout()  # ctor-built graph
obs_c, rew_c = seeded_rollout()  # control: same program, re-rolled
do_swap(make_cfg(1.0))  # same spec, swapped in
obs2, rew2 = seeded_rollout()

worst_control = compare(obs1, rew1, obs_c, rew_c)  # env reroll noise floor
worst_swap = compare(obs_c, rew_c, obs2, rew2)  # swap effect
tol = max(1e-5, 10.0 * worst_control["max_abs"])
check(
    "parity",
    worst_swap["max_abs"] <= tol,
    f"swap-vs-control {worst_swap['max_abs']:.3e} @ {worst_swap['key']} "
    f"(noise floor {worst_control['max_abs']:.3e}, tol {tol:.3e})",
)


# ---- SOAK -----------------------------------------------------------------
def vram_used_mb():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / 2**20)


footprints, swap_times = [], []
act = torch.zeros((args.num_envs, env.action_space.shape[-1]), device=env.device)
for n in range(1, args.soak_rounds + 1):
    c = make_cfg(1.0 if n % 2 == 0 else 0.25)  # alternate A/B
    swap_times.append(do_swap(c))
    env.reset()
    env.step(act)
    env.step(act)
    footprints.append(vram_used_mb())
    print(
        f"soak {n}/{args.soak_rounds} fp={footprints[-1]}MB swap={swap_times[-1]:.2f}s", flush=True
    )

check(
    "soak_flat_vs_round2",
    abs(footprints[-1] - footprints[1]) <= JITTER_MB,
    f"round2 {footprints[1]}MB -> last {footprints[-1]}MB (bound {JITTER_MB}MB)",
)

q = max(len(footprints) // 4, 1)
mid = sum(footprints[q : 2 * q]) / q
tail = sum(footprints[-q:]) / q
check(
    "soak_no_tail_accrual", tail - mid <= JITTER_MB, f"mid mean {mid:.0f}MB, tail mean {tail:.0f}MB"
)

mean_cached = sum(swap_times[1:]) / max(len(swap_times) - 1, 1)
check(
    "swap_speed_cached",
    mean_cached <= SWAP_S_BOUND,
    f"mean {mean_cached:.2f}s after first (first {swap_times[0]:.2f}s, bound {SWAP_S_BOUND}s)",
)

print(
    "SWAP_SMOKE_SUMMARY "
    + json.dumps(
        {
            "parity_noise_floor": worst_control["max_abs"],
            "parity_swap_delta": worst_swap["max_abs"],
            "footprints_mb": footprints,
            "swap_s": [round(s, 2) for s in swap_times],
            "failures": failures,
        }
    ),
    flush=True,
)

if failures:
    raise SystemExit(f"FAILED: {failures}")
print("ALL CHECKS PASSED", flush=True)
