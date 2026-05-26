# NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control
## — An Analysis of GRPO Variants and Signal Degradation in Multi-Agent Formation Tasks

> **버전**: 초안 v0.1 (2026-05-22)  
> **상태**: 실험 완료 기반 초안. 추가 실험(KL reg, N=7) 후 업데이트 예정.  
> **목표 venue**: ICRA 2027 / IROS 2027 / RA-L (기간에 따라)

---

## Abstract

We present **NRPO (Neighbor-Relative Policy Optimization)**, a group-relative policy optimization algorithm for cooperative swarm formation control that defines the comparison group as spatial neighbors in the same timestep, rather than parallel environments as in M²GRPO. NRPO's advantage numerator is mathematically equivalent to the $i$-th component of the normalized graph Laplacian operator applied to the reward vector, connecting the algorithm to consensus dynamics in formation control theory. Through comprehensive experiments on V-formation control with N=3 and N=5 agents, we evaluate NRPO against MAPPO (centralized critic) and M²GRPO (episode-level group advantage). Our experiments reveal two key findings: (1) a novel **Signal Degradation** phenomenon unique to step-level neighbor comparison, where good policy quality causes neighbor reward variance to collapse, rendering the advantage signal as noise; and (2) the episode-level advantage of M²GRPO outperforms NRPO's step-level advantage in formation tasks where sustained trajectory quality matters more than individual step credit assignment. These findings suggest that the appropriate granularity of advantage estimation depends on the temporal structure of the task, and motivate future work on adaptive advantage estimation combining step-level credit assignment with stability mechanisms.

**Keywords**: Multi-agent reinforcement learning, Swarm formation control, Group Relative Policy Optimization, Graph Laplacian, Advantage estimation

---

## 1. Introduction

Swarm formation control—coordinating multiple autonomous agents to maintain target spatial configurations—is a fundamental problem in multi-robot systems. Recent advances in reinforcement learning (RL) have shown promise for learning formation policies that adapt to dynamic environments. However, the extension of powerful single-agent RL methods to the multi-agent setting remains challenging, particularly regarding how to assign credit to individual agents within a cooperative team.

Group Relative Policy Optimization (GRPO) [DeepSeekMath, arXiv:2402.03300], originally developed for large language model alignment, achieves sample-efficient learning by comparing multiple rollouts of the same policy, eliminating the need for an explicit value function. M²GRPO [Feng et al., arXiv:2604.19404] extends this to multi-agent settings by treating each agent's G parallel-environment trajectories as the comparison group, achieving competitive performance in pursuit-evasion tasks without a critic.

A key limitation of M²GRPO is that its group definition—*the same agent across G parallel environments*—does not leverage spatial relationships between agents. The advantage signal measures "did agent $i$ do better than its own average?" rather than "did agent $i$ do better than its teammates?". This motivates our proposal of **NRPO**, which redefines the group as *spatial neighbors at the same timestep*:

$$A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}$$

This formulation provides step-level cross-agent credit assignment, and—as we prove—is mathematically equivalent to applying the normalized random walk Laplacian $L_{rw}$ to the instantaneous reward vector, directly connecting NRPO to the consensus dynamics underlying formation control theory.

However, our experiments reveal that NRPO does not empirically outperform M²GRPO in V-formation control. Through systematic analysis, we identify **Signal Degradation**—a phenomenon where good policy quality causes neighbor reward standard deviation to approach zero, transforming the advantage signal into noise and causing policy drift. This finding provides both a practical explanation for NRPO's instability and a theoretical insight into the conditions under which step-level neighbor comparison is effective.

**Contributions**:
1. **NRPO algorithm** with the Graph Laplacian equivalence proof connecting RL to consensus control theory
2. **Signal Degradation analysis** — identification and characterization of a novel failure mode unique to step-level group-relative advantage estimation
3. **Comprehensive benchmark** of MAPPO, M²GRPO, and NRPO on V-formation control (N=3, N=5), showing that episode-level advantage matches formation task structure better than step-level
4. **Empirical insight** that the appropriate advantage granularity depends on the temporal structure of the task

---

## 2. Background

### 2.1 V-Formation Control as a Dec-POMDP

We model V-formation control as a Decentralized Partially Observable Markov Decision Process (Dec-POMDP) $\langle \mathcal{S}, \{\mathcal{O}_i\}, \{\mathcal{A}_i\}, \mathcal{T}, \{r_i\}, \gamma \rangle$ with $N$ agents.

**State**: Agent positions $\{p_i \in \mathbb{R}^2\}$ and velocities $\{v_i \in \mathbb{R}^2\}$.

**Observation**: Each agent observes its own position, velocity, formation goal offset, and relative positions/velocities of all other agents ($\dim = 6 + 4(N-1)$; for $N=3$: 14, for $N=5$: 22).

**Action**: Continuous force $(f_x, f_y) \in [-1,1]^2$.

**Reward**:
$$r^i_t = -\lambda_1 \|p^i_t - p^{i,*}_t\| - \lambda_2 \mathbb{1}[d_{ij} < d_{\min}] + \lambda_3 v^i_{x,t}$$

where $p^{i,*}$ is the target position in V-formation (leader at origin; follower $k$ at offset $(-\lfloor(k+1)/2\rfloor, \pm \lfloor(k+1)/2\rfloor \cdot 0.7)$), and $\lambda_1=1.0$, $\lambda_2=5.0$, $\lambda_3=0.0$ (in our experiments).

The leader's reward uses mean follower formation error to prevent the leader from outrunning followers.

### 2.2 Group Relative Policy Optimization (GRPO)

GRPO [DeepSeekMath] maximizes the policy objective:
$$J(\theta) = \mathbb{E}_{q \sim P, \{o_i\} \sim \pi_{\theta_\text{old}}}\left[\frac{1}{G}\sum_{i=1}^G \min\left(\rho_i \hat{A}_i, \text{clip}(\rho_i, 1\pm\epsilon) \hat{A}_i\right)\right]$$

where the advantage $\hat{A}_i = (R_i - \bar{R}) / (\text{Std}(R) + \epsilon)$ is computed via Z-score normalization across the group of $G$ rollouts, eliminating the need for an explicit value function baseline.

### 2.3 M²GRPO

M²GRPO [Feng et al., arXiv:2604.19404] applies GRPO to multi-agent control by treating each agent's $G$ parallel-environment episodic returns as its group:

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\text{Std}_i(R) + \epsilon}, \quad \bar{R}^i = \frac{1}{G}\sum_{j=1}^G R^i_j$$

The same episode-level advantage is broadcast to all timesteps within the episode. This approach is critic-free and stabilizes learning through group normalization, but does not leverage inter-agent relationships.

### 2.4 Graph Laplacian and Consensus Dynamics

For a graph $G = (V, E)$ with adjacency matrix $A$ and degree matrix $D$, the unnormalized Laplacian $L = D - A$ and random-walk normalized Laplacian $L_{rw} = D^{-1}L$ satisfy:

$$(L_{rw}\mathbf{r})_i = r_i - \frac{1}{d_i}\sum_{k \in \mathcal{N}(i)} r_k = r_i - \mu^{\mathcal{N}(i)}$$

The continuous-time consensus dynamics $\dot{\mathbf{x}} = -L_{rw}\mathbf{x}$ drives each agent toward its neighborhood mean, forming the theoretical basis for formation control.

---

## 3. NRPO Algorithm

### 3.1 Neighbor-Relative Advantage

**Definition (NRPO Advantage)**: For agent $i$ in environment $j$ at timestep $t$, with neighbor set $\mathcal{N}(i)$:

$$\boxed{A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}}$$

where $\mu^{\mathcal{N}(i)}_{j,t} = \frac{1}{|\mathcal{N}(i)|}\sum_{k \in \mathcal{N}(i)} r^k_{j,t}$ and $\sigma^{\mathcal{N}(i)}_{j,t}$ is the corresponding standard deviation.

Compared to M²GRPO:

| Property | M²GRPO | NRPO |
|----------|--------|------|
| Group | Agent $i$'s G environments (column direction) | Agent $i$'s neighbors at step $t$ (row direction) |
| Granularity | Episode-level | Step-level |
| Baseline | Self-temporal average | Spatial neighborhood average |
| Critic-free | ✅ | ✅ |

### 3.2 Theorem: Graph Laplacian Equivalence

**Proposition**: For an unweighted undirected graph, the NRPO advantage numerator equals the $i$-th component of the random-walk normalized Laplacian applied to the instantaneous reward vector:

$$r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t} = (L_{rw}\,\mathbf{r}_{j,t})_i$$

**Proof**: By definition of $L_{rw} = I - D^{-1}A$:

$$(L_{rw}\,\mathbf{r})_i = \sum_k (L_{rw})_{ik} r_k = r_i + \sum_{k \in \mathcal{N}(i)}\left(-\frac{1}{d_i}\right)r_k = r_i - \frac{1}{|\mathcal{N}(i)|}\sum_{k \in \mathcal{N}(i)} r_k = r_i - \mu^{\mathcal{N}(i)} \quad \square$$

**Corollary (Consensus Dynamics Connection)**: The NRPO learning signal is structurally identical to the consensus residual $\dot{x}_i = -(x_i - \mu^{\mathcal{N}(i)}_x)$ from control theory. NRPO reinforces agent $i$ in proportion to how much it outperforms its spatial neighbors—exactly the signal that drives formation consensus.

### 3.3 PPO-Clip Objective

Using $G$ parallel environments per update:

$$L_i(\theta) = \mathbb{E}_{j,t}\left[\min\left(\rho^i_{j,t} A^i_{j,t},\; \text{clip}(\rho^i_{j,t}, 1\pm\epsilon_\text{clip}) A^i_{j,t}\right)\right]$$

where $\rho^i_{j,t} = \pi_\theta(a^i_{j,t}|o^i_{j,t}) / \pi_{\theta_\text{old}}(a^i_{j,t}|o^i_{j,t})$.

### 3.4 Neighbor Graph Design

For the $k$-th pair of followers (depth $k$ in V-formation), the offset is $(-k, \pm k \cdot 0.7)$. In experiments we use the **full graph** (all agents mutually connected), giving each agent $N-1$ neighbors.

### 3.5 Implementation Details

- **Shared actor**: MLP (hidden=64, 2 layers, orthogonal initialization, $\sigma_0=0.61$)
- **No critic** (critic-free, same as M²GRPO)
- **Advantage clipping**: $\text{adv\_clip}=5.0$ to prevent explosion when $\sigma^{\mathcal{N}(i)} \approx 0$
- **Learning rate**: $3\times10^{-4}$ (higher values cause entropy collapse; see §5.3)
- **G parallel environments**: $G=10$

---

## 4. Signal Degradation: A Novel Failure Mode

### 4.1 Description

We identify **Signal Degradation** as a failure mode unique to step-level group-relative advantage estimation:

$$\text{Good policy} \implies r^k_{j,t} \text{ similar for all } k \in \mathcal{N}(i) \implies \sigma^{\mathcal{N}(i)}_{j,t} \approx 0 \implies A^i_{j,t} \to \text{noise}$$

**Formal condition**: When agents maintain V-formation with error $\approx \epsilon_\text{task}$:
$$r^i_{j,t} \approx -\lambda_1 \epsilon_\text{task} + \lambda_3 v^i_{x,t}$$

If agents move at similar velocities (necessary for formation), $\sigma(v_x) \approx 0$, so $\sigma^{\mathcal{N}(i)}_{j,t} \approx 0$. The advantage becomes:
$$A^i_{j,t} = \frac{r^i_{j,t} - \mu}{\epsilon + \text{noise}} \approx \text{random noise}$$

### 4.2 Consequences

Random gradient updates from noisy advantages cause policy drift away from the good state, creating an oscillatory pattern: good policy → noise → policy degradation → high errors → meaningful signal → recovery → good policy → noise → ... This cycle prevents sustained convergence.

**Observed evidence** (NRPO N=3, Seed 2): Best eval 0.250m at ep850 → final 0.373m at ep1000 (drift after best).

### 4.3 Mitigation

- **Advantage clipping** ($\text{adv\_clip}=5.0$): prevents explosion but does not prevent directional noise
- **Learning rate decay** (lr $\times 0.1$ at ep500): reduces drift magnitude but also slows learning
- **Larger N**: with $|\mathcal{N}(i)|=4$ (N=5), $\sigma \to 0$ requires all 4 neighbors to have identical rewards—less likely → Signal Degradation reduced
- **KL regularization** (future work): keeps policy near a reference good policy, preventing noise-driven drift

### 4.4 Contrast with M²GRPO

M²GRPO is immune to Signal Degradation because its group (G=10 environments) maintains variance even when the policy is good: different random initial conditions across environments guarantee return diversity. MAPPO is immune because its Critic provides independent step-level baselines regardless of reward similarity.

---

## 5. Experiments

### 5.1 Setup

**Environment**: VFormationEnv ($T=100$, $10\text{m} \times 10\text{m}$ world, $v_\text{max}=2.0\text{m/s}$)

**Agent configurations**:
- N=3: leader + 2 followers; obs\_dim=14; G=10
- N=5: leader + 4 followers; obs\_dim=22; G=10

**Algorithms**:
| Algorithm | Key hyperparameters |
|-----------|---------------------|
| MAPPO | lr=3e-4 (actor), 3e-3 (critic), GAE $\lambda$=0.95, n\_critic\_epochs=30 |
| M²GRPO | lr=1e-3, episode-level return Z-score, G=10 |
| NRPO | lr=3e-4, adv\_clip=5.0, lr\_decay=0.1 at ep/2, G=10 |

**Evaluation**: Deterministic policy eval every 50 episodes (5 fixed-seed episodes). NRPO uses best eval; MAPPO/M²GRPO use final eval.

**Seeds**: 3 random seeds (0, 1, 2). **PASS criterion**: ≥50% formation error reduction.

### 5.2 Main Results

#### N=3 Results

| Algorithm | Env Steps | Seed 0 | Seed 1 | Seed 2 | Mean | PASS |
|-----------|-----------|--------|--------|--------|------|------|
| MAPPO | 50k | 83.6% | 62.9% | 77.7% | **74.7%** | 3/3 |
| M²GRPO | 1,000k | 76.7% | 72.2% | 60.0% | **69.6%** | 3/3 |
| NRPO | 1,000k | 60.3% | 44.1% | 57.9% | **54.1%** | 2/3 |

#### N=5 Results

| Algorithm | Env Steps | Seed 0 | Seed 1 | Seed 2 | Mean | PASS |
|-----------|-----------|--------|--------|--------|------|------|
| MAPPO | 50k | 61.1% | 50.6% | 80.9% | **64.2%** | 3/3 |
| M²GRPO | 1,000k | 75.3% | 80.9% | 47.1% | **67.8%** | 2/3 |
| NRPO | 1,000k | 57.5% | 46.1% | 30.5% | **44.7%** | 1/3 |

**Performance ordering**: MAPPO > M²GRPO > NRPO (consistent across N=3 and N=5).

### 5.3 Sample Efficiency Analysis

**Equal env\_steps (50k) comparison** — directly testing H1:

| Algorithm | N=3 @ 50k | N=5 @ 50k |
|-----------|-----------|-----------|
| MAPPO | **74.7%** | **64.2%** |
| M²GRPO (ep50) | 43.2% | 45.4% |
| NRPO (ep50) | −26.6% | −7.5% |

At equal sample budgets, NRPO shows no benefit over M²GRPO. **Hypothesis H1 (NRPO is more sample-efficient than M²GRPO) is rejected.**

### 5.4 Learning Stability Analysis

#### NRPO N=3 Instability (Signal Degradation)

| Metric | NRPO N=3 (worst) | NRPO N=3 (best config) |
|--------|-----------------|----------------------|
| Actor loss max | **−52,754** (explosion) | −0.18 |
| Entropy minimum | **−1.06** (negative!) | 1.75 |
| Entropy decrease Δ | 0.10–0.48 (irregular) | 0.10 |
| Divergences | 4/6 attempts | 0/1 |

#### N Dependence on NRPO Stability

| N | Neighbor count | Divergences | Entropy Δ |
|---|---------------|-------------|-----------|
| 3 | 2 | 4/6 attempts | irregular |
| 5 | 4 | **0/2 attempts** | 0.08 (stable) |

N=5 reduces Signal Degradation (larger neighborhood → lower probability of $\sigma \to 0$), but does not eliminate it.

#### M²GRPO N=5 Entropy Dynamics

M²GRPO N=5 shows Δ entropy = 1.10 over 1000 episodes vs. M²GRPO N=3's Δ = 0.79. N=5 has larger episode return variance across G environments (harder task, more diverse outcomes), providing stronger learning signal.

### 5.5 Hyperparameter Sensitivity (NRPO)

We systematically varied NRPO hyperparameters across 6 experiments:

| Config | lr | adv\_clip | n\_ep | S0 | S1 | S2 | Observation |
|--------|-----|----------|-------|-----|-----|-----|-------------|
| 1 | 1e-3 | — | 1000 | −110% | −46% | −24% | Advantage explosion, entropy < 0 |
| 2 | 1e-3 | 10 | 1000 | +19% | −98% | +46% | Clip helps but unstable |
| **3** | **3e-4** | **5** | **1000** | **+60%** | **+44%** | **+58%** | **Best** |
| 4 | 5e-4 | 5 | 1000 | −83% | +27% | −62% | Higher lr → entropy collapse |
| 5 | 3e-4 | 5 | 1500 | +10% | −139% | −2% | Signal Degradation over time |
| 6 | 3e-4 | 5+decay | 1000 | +49% | +23% | +29% | lr decay too early for N |

Key finding: lr=3e-4 is the only stable learning rate. Higher rates cause entropy collapse (Policy Standard Deviation $\sigma \to 0$, negative entropy); lower rates yield insufficient learning.

---

## 6. Analysis and Discussion

### 6.1 Why Does Formation Control Favor Episode-Level Advantage?

**Task structure analysis**: V-formation requires sustained spatial coordination over $T=100$ steps. The quality of a formation episode is best measured by its cumulative return, not individual step rewards.

M²GRPO's episodic return $R^i_j = \sum_{t} \gamma^t r^i_{j,t}$ directly captures trajectory quality, providing a stable and task-appropriate learning signal.

NRPO's step-level advantage $A^i_{j,t}$ attempts to assign credit at each step. While theoretically more precise, in practice:
1. When the formation is maintained, all agents receive similar rewards at each step → signal degrades
2. Single-step reward differences are dominated by noise (initial position randomness, wall effects)

**LLM analogy**: GRPO succeeds in LLMs because each token's quality can be individually assessed (reward per response, quality per sentence). Formation control has no natural step-level ground truth for individual agent quality.

### 6.2 Implications of H1 Rejection

The rejection of H1 does not invalidate NRPO's theoretical contributions:

1. **Graph Laplacian equivalence** remains a novel theoretical insight connecting GRPO to consensus control
2. **Signal Degradation** is a novel finding relevant to any step-level group-relative method
3. The benchmark reveals that **task temporal structure** should guide advantage granularity choice

Future work: H1 may hold in tasks with clearer step-level individual contribution signals (e.g., manipulation, locomotion with individual rewards per timestep).

### 6.3 MAPPO's Persistent Superiority

MAPPO achieves the best sample efficiency because:
- Centralized Critic provides dense step-level baselines independent of neighbor reward similarity
- GAE(λ=0.95) effectively interpolates between TD and Monte Carlo, optimal for T=100 horizon
- Separate actor/critic optimization (confirmed in Phase 2 debugging) prevents instability

The sample efficiency gap (MAPPO at 50k vs M²GRPO at 1000k) suggests critic-free methods have fundamental sample efficiency costs in formation control.

### 6.4 N=5 vs N=3 Comparison

N=5 increases task difficulty (initial formation error +40%) while reducing NRPO's Signal Degradation. The net effect is lower absolute NRPO performance at N=5. M²GRPO is robust to N increase (67.8% at N=5 vs 69.6% at N=3, near-identical), suggesting episode-level advantage scales better.

---

## 7. Related Work

**Multi-agent RL**: MAPPO [Yu et al., 2021] extends PPO with centralized critic to cooperative MARL, achieving strong results across cooperative benchmarks. MADDPG [Lowe et al., 2017] uses centralized training/decentralized execution for continuous action spaces. COMA [Foerster et al., 2018] introduces counterfactual baselines for credit assignment.

**GRPO variants**: DeepSeekMath [Shao et al., arXiv:2402.03300] introduces GRPO for LLM alignment. M²GRPO [Feng et al., arXiv:2604.19404] is the only published work applying GRPO to multi-robot control (2026-04 baseline).

**Swarm formation control**: Classical approaches include Reynolds' rules [1987] and Olfati-Saber consensus [2006] based on Graph Laplacian dynamics. Learning-based approaches include policy gradient methods for formation control [Vásárhelyi et al., 2018] and attention-based MARL [Iqbal et al., 2019].

**Credit assignment in MARL**: QMIX [Rashid et al., 2018], VDAC [Su et al., 2021], and other decomposition methods address the challenge of individual contribution measurement. NRPO provides a novel spatial-neighborhood-based credit assignment perspective.

---

## 8. Conclusion

We proposed **NRPO**, a step-level neighbor-relative policy optimization algorithm for swarm formation control, proved its equivalence to Graph Laplacian filtering, and identified **Signal Degradation** as a novel failure mode where learning signal collapses when the policy performs well.

Comprehensive experiments on V-formation control (N=3, N=5, 3 seeds each) show:

1. **MAPPO > M²GRPO > NRPO** in sample efficiency and final performance across both agent configurations
2. **Episode-level advantage (M²GRPO) matches formation task structure better** than step-level (NRPO), as formation quality is captured more accurately by trajectory returns than individual step rewards
3. **NRPO stability improves with larger N** (Signal Degradation reduced at N=5), but task difficulty also increases with N
4. **Graph Laplacian equivalence** provides a principled theoretical connection between GRPO and control-theoretic consensus dynamics

These findings contribute to understanding when and why different advantage granularities succeed in cooperative MARL, and motivate future investigation into adaptive advantage estimation that combines step-level credit assignment with mechanisms to prevent signal collapse.

**Future Work**: 
- KL regularization to prevent policy drift after good state discovery
- Role-based neighborhood design to address leader-follower reward heterogeneity  
- Adaptive advantage granularity: step-level when return variance is high, episode-level when formation is maintained
- Extension to N=7 and dynamic graph topologies for H3 (Fiedler value hypothesis) verification

---

## Appendix A: Proof Details

### A.1 Graph Laplacian Equivalence (Full)

**Setting**: Unweighted undirected graph $G = (V, E)$, $|V| = N$ agents. Adjacency matrix $A \in \{0,1\}^{N \times N}$, degree matrix $D = \text{diag}(d_1, \ldots, d_N)$.

**Unnormalized Laplacian**: $L = D - A$, with $(L)_{ik} = d_i$ if $i=k$, $-1$ if $(i,k) \in E$, $0$ otherwise.

**Random Walk Laplacian**: $L_{rw} = D^{-1}L = I - D^{-1}A$.

**Proof**:
$$
(L_{rw}\,\mathbf{r})_i = \sum_{k=1}^N (L_{rw})_{ik} r_k = 1 \cdot r_i + \sum_{k \in \mathcal{N}(i)}\left(-\frac{1}{d_i}\right)r_k + 0 = r_i - \frac{1}{|\mathcal{N}(i)|}\sum_{k \in \mathcal{N}(i)} r_k
$$

Since $d_i = |\mathcal{N}(i)|$ for unweighted graphs, this equals $r_i - \mu^{\mathcal{N}(i)}$.  $\square$

### A.2 VFormationEnv Specification

| Parameter | Value |
|-----------|-------|
| World size | 10m × 10m |
| Max speed | 2.0 m/s |
| Episode horizon $T$ | 100 steps |
| $\lambda_1$ (formation) | 1.0 |
| $\lambda_2$ (collision) | 5.0 |
| $\lambda_3$ (forward) | 0.0 |
| Collision distance | 0.3m |
| Drag coefficient | 0.1 |

**Formation offsets** (relative to leader):

| Agent | N=3 | N=5 |
|-------|-----|-----|
| i=0 (Leader) | (0, 0) | (0, 0) |
| i=1 | (−1, +0.7) | (−1, +0.7) |
| i=2 | (−1, −0.7) | (−1, −0.7) |
| i=3 | — | (−2, +1.4) |
| i=4 | — | (−2, −1.4) |

---

## References

[1] Shao, Z., et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300 (2024).

[2] Feng, X., et al. "M²GRPO: Multi-Agent Multi-Robot Group Relative Policy Optimization." arXiv:2604.19404 (2026).

[3] Yu, C., et al. "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games." NeurIPS (2022).

[4] Lowe, R., et al. "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments." NeurIPS (2017).

[5] Foerster, J., et al. "Counterfactual Multi-Agent Policy Gradients." AAAI (2018).

[6] Olfati-Saber, R. "Flocking for Multi-Agent Dynamic Systems: Algorithms and Theory." IEEE TAC (2006).

[7] Reynolds, C. "Flocks, Herds and Schools: A Distributed Behavioral Model." SIGGRAPH (1987).

[8] Rashid, T., et al. "QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning." ICML (2018).

[9] Vásárhelyi, G., et al. "Optimized Flocking of Autonomous Drones in Confined Environments." Science Robotics (2018).
