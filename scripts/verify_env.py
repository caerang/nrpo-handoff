"""
Phase 1 완료 기준 검증 스크립트.

실행:
    docker compose run --rm swarm-grpo python scripts/verify_env.py

확인 항목:
  1. env.reset() → obs dict 반환, shape 정확
  2. env.step(random_actions) → reward dict 반환, 에러 없음
  3. 1 episode random rollout 에러 없음
  4. reward distribution 출력 (mean, std, min, max)
  5. 초기 상태 및 최종 상태 시각화 저장
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.envs import VFormationEnv


def random_policy(obs_dict, n_agents, rng):
    return {i: rng.uniform(-1.0, 1.0, size=2).astype(np.float32) for i in range(n_agents)}


def main():
    print("=" * 55)
    print("Phase 1 — VFormationEnv 검증")
    print("=" * 55)

    env = VFormationEnv(n_agents=3, max_steps=100, seed=42)
    rng = np.random.default_rng(0)

    # ── 1. reset ──────────────────────────────────────────────────────────────
    obs = env.reset(seed=0)

    assert isinstance(obs, dict), "reset()은 dict를 반환해야 함"
    assert set(obs.keys()) == {0, 1, 2}, f"키 오류: {obs.keys()}"
    for i, o in obs.items():
        assert o.shape == (env.obs_dim,), f"agent {i} obs shape 오류: {o.shape}"
    print(f"[OK] reset(): obs dim={env.obs_dim}, agents={env.n_agents}")

    # ── 2. 관측 벡터 샘플 출력 ─────────────────────────────────────────────
    print("\n관측 벡터 분해 (agent 0):")
    o = obs[0]
    print(f"  pos      : {o[0:2]}")
    print(f"  vel      : {o[2:4]}")
    print(f"  goal_delta: {o[4:6]}")
    print(f"  nbr1_pos : {o[6:8]}")
    print(f"  nbr2_pos : {o[8:10]}")
    print(f"  nbr1_vel : {o[10:12]}")
    print(f"  nbr2_vel : {o[12:14]}")

    # ── 3. 초기 상태 시각화 ────────────────────────────────────────────────
    os.makedirs("results/m2grpo_baseline", exist_ok=True)
    env.render(show=False, save_path="results/m2grpo_baseline/init_state.png")
    print("\n[OK] 초기 상태 저장: results/m2grpo_baseline/init_state.png")

    # ── 4. 1 episode random rollout ────────────────────────────────────────
    obs = env.reset(seed=0)
    all_rewards = {i: [] for i in range(env.n_agents)}
    all_formation_errors = []
    trajectory = [env.positions.copy()]

    for t in range(env.max_steps):
        actions = random_policy(obs, env.n_agents, rng)
        obs, rewards, dones, infos = env.step(actions)

        for i in range(env.n_agents):
            all_rewards[i].append(rewards[i])
        formation_error = np.mean([infos[i]["formation_error"] for i in range(env.n_agents)])
        all_formation_errors.append(formation_error)
        trajectory.append(env.positions.copy())

        if all(dones.values()):
            break

    assert env.step_count == env.max_steps, "episode가 max_steps에서 종료되지 않음"
    print(f"[OK] random rollout: {env.max_steps} steps 에러 없음")

    # ── 5. Reward distribution ─────────────────────────────────────────────
    print("\nReward distribution (random policy, 100 steps):")
    print(f"  {'Agent':<10} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
    print("  " + "-" * 46)
    all_r = []
    for i in range(env.n_agents):
        r = np.array(all_rewards[i])
        all_r.extend(r.tolist())
        label = "Leader" if i == 0 else f"Follower{i}"
        print(f"  {label:<10} {r.mean():>8.3f} {r.std():>8.3f} {r.min():>8.3f} {r.max():>8.3f}")
    all_r = np.array(all_r)
    print(f"  {'Overall':<10} {all_r.mean():>8.3f} {all_r.std():>8.3f} {all_r.min():>8.3f} {all_r.max():>8.3f}")

    print(f"\n  Formation error: mean={np.mean(all_formation_errors):.3f}, "
          f"init={all_formation_errors[0]:.3f}, final={all_formation_errors[-1]:.3f}")

    # ── 6. 최종 상태 시각화 (경로 포함) ───────────────────────────────────
    env.render(show=False, save_path="results/m2grpo_baseline/final_state.png", trajectory=trajectory)
    print("\n[OK] 최종 상태(+경로) 저장: results/m2grpo_baseline/final_state.png")

    # ── 7. Reward 곡선 저장 ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = ["#e74c3c", "#2980b9", "#27ae60"]
    labels = ["Leader", "Follower 1", "Follower 2"]

    for i in range(env.n_agents):
        axes[0].plot(all_rewards[i], color=colors[i], label=labels[i], alpha=0.8)
    axes[0].set_title("Per-step Reward (random policy)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(all_formation_errors, color="purple")
    axes[1].set_title("Mean Formation Error (random policy)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Error (m)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/m2grpo_baseline/random_rollout.png", dpi=120, bbox_inches="tight")
    print("[OK] reward 곡선 저장: results/m2grpo_baseline/random_rollout.png")

    print("\n" + "=" * 55)
    print("Phase 1 완료 기준 모두 통과")
    print("=" * 55)


if __name__ == "__main__":
    main()
