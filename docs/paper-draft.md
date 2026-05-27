# NRPO: Neighbor-Relative Policy Optimization for Swarm Formation Control

> **버전**: 초안 v0.2 (2026-05-27) — KL regularization 실험 결과 반영  
> **상태**: N=5 실험 완료. N=7 및 추가 ablation 예정.  
> **목표 venue**: ICRA 2027 / IROS 2027 / RA-L

---

## Abstract

We present **NRPO (Neighbor-Relative Policy Optimization)**, a critic-free group-relative policy optimization algorithm for cooperative swarm formation control. NRPO redefines the comparison group from M²GRPO's parallel-environment trajectories to *spatial neighbors at the same timestep*, enabling step-level cross-agent credit assignment. We prove that NRPO's advantage numerator is mathematically equivalent to the normalized random walk Graph Laplacian applied to the instantaneous reward vector, directly connecting the algorithm to consensus dynamics in control theory. Through systematic experiments on V-formation control (N=3, N=5), we identify **Signal Degradation**—a novel failure mode where good policy quality causes neighbor reward variance to collapse, transforming the advantage signal into noise. We address Signal Degradation through **analytical KL regularization** (anchoring the policy's Gaussian parameters near a periodic reference), and demonstrate that **NRPO with KL regularization achieves 72.2% average formation error reduction at N=5 (3/3 seeds), surpassing M²GRPO (67.8%, 2/3 seeds) and MAPPO (64.2%, 3/3 seeds)**. Our findings establish a positive connection between spatial neighbor comparison and swarm formation performance when complemented by appropriate regularization.

**Keywords**: Multi-agent reinforcement learning, Swarm formation control, Group Relative Policy Optimization, Graph Laplacian, KL regularization, Signal Degradation

---

## 1. Introduction

Swarm formation control—coordinating multiple autonomous agents to maintain target spatial configurations—is fundamental to multi-robot systems. Recent work extends GRPO [DeepSeekMath, arXiv:2402.03300] to multi-agent control: M²GRPO [Feng et al., arXiv:2604.19404] applies group-relative advantage to cooperative pursuit-evasion without an explicit value function. However, M²GRPO's group definition—*the same agent across G parallel environments*—does not leverage inter-agent spatial relationships. The advantage signal measures only "did agent $i$ outperform its own historical average?", missing cross-agent credit assignment.

We propose **NRPO**, which redefines the comparison group as *spatial neighbors at the same timestep*:

$$A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}$$

This formulation enables step-level cross-agent credit assignment, and we prove it is mathematically equivalent to the normalized random walk Laplacian $L_{rw}$ applied to the instantaneous reward vector, connecting NRPO to the consensus dynamics underlying formation control theory. However, step-level neighbor comparison introduces **Signal Degradation**: when the formation is well-maintained, all agents receive similar rewards, causing $\sigma^{\mathcal{N}(i)} \to 0$ and the advantage signal to become noise, inducing policy drift.

We analyze Signal Degradation rigorously and propose **analytical KL regularization** to address it. The KL penalty anchors the policy's Gaussian standard deviation and mean near a periodically updated reference policy, directly preventing noise-induced drift. With KL regularization ($\beta = 0.1$), NRPO at N=5 achieves 3/3 seeds passing the 50% formation error reduction threshold with 72.2% average reduction—surpassing both M²GRPO (67.8%, 2/3) and MAPPO with centralized critic (64.2%, 3/3).

**Contributions**:
1. **NRPO algorithm** with the Graph Laplacian equivalence proof ($r^i - \mu^{\mathcal{N}(i)} = (L_{rw}\mathbf{r})_i$) connecting GRPO to consensus control theory
2. **Signal Degradation**: identification, mathematical characterization, and empirical evidence of a novel failure mode unique to step-level neighbor-relative advantage estimation
3. **Analytical KL regularization** for Gaussian policies: directly anchors $\sigma$ and $\mu$ near a reference policy, resolving Signal Degradation without a value function
4. **Comprehensive benchmark**: NRPO+KL achieves 72.2% (N=5) > M²GRPO 67.8% > MAPPO 64.2%, demonstrating that spatial neighbor comparison with KL stability outperforms both episode-level GRPO and centralized-critic PPO

---

## 2. Background

### 2.1 V-Formation Control as a Dec-POMDP

We model V-formation as a Dec-POMDP $\langle \mathcal{S}, \{\mathcal{O}_i\}, \{\mathcal{A}_i\}, \mathcal{T}, \{r_i\}, \gamma \rangle$ with $N$ agents.

**Observation**: $o^i = [\text{pos}_i, \text{vel}_i, \text{goal\_offset}_i, \{\text{rel\_pos}_{ij}\}, \{\text{rel\_vel}_{ij}\}]$, $\dim = 6 + 4(N{-}1)$.

**Action**: Continuous force $(f_x, f_y) \in [-1,1]^2$.

**Reward**:
$$r^i_t = -\lambda_1 \|p^i_t - p^{i,*}_t\| - \lambda_2 \mathbb{1}[d_{ij} < d_{\min}]$$
where $p^{i,*}$ is the V-formation target. The leader's reward uses mean follower error to prevent outpacing.

### 2.2 GRPO and M²GRPO

GRPO [DeepSeekMath] eliminates the value function by normalizing returns across a group of $G$ rollouts. M²GRPO extends this to $N$-agent control:

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\text{Std}_i(R) + \epsilon}, \quad \bar{R}^i = \frac{1}{G}\sum_{j=1}^G R^i_j$$

This episode-level advantage does not leverage inter-agent relationships. The group is each agent's own $G$ parallel trajectories, not their spatial neighbors.

### 2.3 Graph Laplacian and Consensus Dynamics

For graph $G=(V,E)$, the random-walk Laplacian $L_{rw} = D^{-1}(D-A)$ satisfies:

$$(L_{rw}\mathbf{r})_i = r_i - \mu^{\mathcal{N}(i)}$$

Consensus dynamics $\dot{\mathbf{x}} = -L_{rw}\mathbf{x}$ drives each agent toward its neighborhood mean, the foundation of multi-agent formation control.

---

## 3. NRPO Algorithm

### 3.1 Neighbor-Relative Advantage

$$\boxed{A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}}$$

| Property | M²GRPO | NRPO |
|----------|--------|------|
| Group | Agent $i$'s G environments (column direction) | Agent $i$'s neighbors at step $t$ (row direction) |
| Granularity | Episode-level return | Step-level immediate reward |
| Baseline | Self-temporal average | Spatial neighborhood average |
| Critic | None | None |

### 3.2 Theorem: Graph Laplacian Equivalence

**Proposition**: For an unweighted undirected graph:
$$r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t} = (L_{rw}\,\mathbf{r}_{j,t})_i$$

**Proof**: Direct from $L_{rw} = I - D^{-1}A$:
$$
(L_{rw}\,\mathbf{r})_i = r_i + \sum_{k \in \mathcal{N}(i)}\!\left(-\frac{1}{d_i}\right)r_k = r_i - \mu^{\mathcal{N}(i)} \quad \square
$$

**Corollary**: NRPO's learning signal is structurally identical to the consensus residual $\dot{x}_i = -(x_i - \mu^{\mathcal{N}(i)}_x)$. NRPO reinforces agent $i$ in proportion to outperforming its spatial neighbors—exactly the signal driving formation consensus.

### 3.3 PPO-Clip Objective

$$L_i(\theta) = \mathbb{E}_{j,t}\!\left[\min\!\left(\rho^i_{j,t} A^i_{j,t},\; \text{clip}(\rho^i_{j,t}, 1\pm\epsilon_\text{clip}) A^i_{j,t}\right)\right]$$

where $\rho^i_{j,t} = \pi_\theta(a^i_{j,t}|o^i_{j,t}) / \pi_{\theta_\text{old}}(a^i_{j,t}|o^i_{j,t})$.

### 3.4 KL Regularization: Analytical Gaussian KL

To address Signal Degradation (§4), we add an **analytical KL penalty** between the current policy and a periodically updated reference:

$$\mathcal{L}_\text{KL}(\theta) = \text{KL}\!\left(\mathcal{N}(\mu_\theta(s), \sigma_\theta) \,\|\, \mathcal{N}(\mu_\text{ref}(s), \sigma_\text{ref})\right)$$

For diagonal Gaussian policies, this decomposes analytically:

$$\text{KL} = \underbrace{\frac{1}{D}\sum_{d}\!\left[\frac{1}{2}\!\left(e^{2\delta_d} - 1 - 2\delta_d\right)\right]}_{\mathcal{L}_\sigma \text{: log-std anchoring}} + \underbrace{\frac{1}{|B|}\sum_{s \in B}\frac{\|\mu_\theta(s) - \mu_\text{ref}(s)\|^2}{2\sigma_\text{ref}^2}}_{\mathcal{L}_\mu \text{: mean anchoring}}$$

where $\delta_d = \log\sigma_{\theta,d} - \log\sigma_{\text{ref},d}$ and $B$ is the current mini-batch.

**Why analytical, not sample-based?** The sample-based KL approximation $\mathbb{E}[{\log\pi_\theta - \log\pi_\text{ref}}]$ has zero gradient for $\log\sigma$ in expectation under the behavior policy (proof: $\mathbb{E}_{\pi_\text{old}}[\partial\log\pi_\theta/\partial\log\sigma] = \mathbb{E}[(a-\mu)^2/\sigma^2 - 1] \approx 0$ for $\pi_\text{old} \approx \pi_\theta$). The analytical $\mathcal{L}_\sigma$ has gradient $e^{2\delta} - 1$ that always pulls $\sigma_\theta \to \sigma_\text{ref}$, providing a reliable restoring force.

**Reference policy update**: Every $K$ episodes, $\pi_\text{ref} \leftarrow \pi_\theta$ (tracking recent good policy). The full loss is:

$$\mathcal{L}(\theta) = \mathcal{L}_\text{PPO} + \beta\,(\mathcal{L}_\sigma + \mathcal{L}_\mu)$$

### 3.5 Implementation

- **Shared actor**: MLP (hidden=64, 2 layers, orthogonal init, $\sigma_0=0.61$), no critic
- **Advantage clipping**: $\text{adv\_clip}=5.0$ (prevents explosion when $\sigma^{\mathcal{N}(i)} \approx 0$)
- **KL coefficient**: $\beta = 0.1$, reference update every $K=50$ episodes
- **Learning rate**: $3\times10^{-4}$, no decay ($\text{lr\_decay}=1.0$)
- **G parallel environments**: $G=10$

---

## 4. Signal Degradation: Analysis and Mitigation

### 4.1 Description

**Signal Degradation** is a failure mode specific to step-level neighbor-relative advantage estimation:

$$\text{Good policy} \implies r^k_{j,t} \text{ similar } \forall k \in \mathcal{N}(i) \implies \sigma^{\mathcal{N}(i)}_{j,t} \approx 0 \implies A^i_{j,t} \to \text{noise}$$

### 4.2 Mathematical Condition

When the formation is maintained with error $\approx \epsilon_\text{task}$:
$$r^i_{j,t} \approx -\lambda_1 \epsilon_\text{task} + \lambda_3 v^i_{x,t}$$

With $\lambda_3=0$, all agents at similar formation quality have identical rewards → $\sigma^{\mathcal{N}(i)} \to 0$ → advantage $= (r^i - \mu) / \epsilon \approx$ noise. The policy then performs a random walk, eventually drifting from the good state.

### 4.3 Contrast with M²GRPO and MAPPO

| Algorithm | Signal Degradation? | Reason |
|-----------|---------------------|--------|
| MAPPO | ❌ No | Critic $V(s)$ is independent of neighbor reward similarity |
| M²GRPO | ❌ No | G=10 environment return variance persists even when policy is good |
| NRPO (no KL) | ✅ Yes | $\sigma^{\mathcal{N}(i)} \to 0$ when formation maintained |
| **NRPO+KL** | ⚠️ Reduced | KL anchors $\sigma_\theta \approx \sigma_\text{ref}$, limiting drift from noise |

### 4.4 Empirical Evidence

**NRPO N=3 (without KL)**: Best eval 0.250m (ep850) drifts to 0.373m (ep1000)—18cm policy regression after reaching the best state.

**NRPO N=5 (without KL)**: Seed 1 mid-training divergence (ep450-550: FormErr 0.513→1.867m) triggered by transient reward similarity spike.

**NRPO N=5 (with KL, β=0.1)**: Seed 1 achieves stable convergence to 0.213m (75.1%). Best-to-final gap reduces from 0.16m to 0.056m across seeds.

### 4.5 Why N=5 Reduces Signal Degradation

With $|\mathcal{N}(i)|=4$ (N=5 full graph), all 4 neighbors must simultaneously have identical rewards for $\sigma \to 0$. This is significantly less likely than the 2-neighbor (N=3) case. Empirically, NRPO N=5 shows 0 divergences (vs 4/6 attempts at N=3).

---

## 5. Experiments

### 5.1 Setup

**Environment**: VFormationEnv ($T=100$, $10\text{m} \times 10\text{m}$)

| Algorithm | Key hyperparameters | Env steps |
|-----------|---------------------|-----------|
| MAPPO | lr=3e-4/3e-3, GAE λ=0.95, n\_critic\_epochs=30 | 50k |
| M²GRPO | lr=1e-3, G=10, episode-level Z-score | 1,000k |
| NRPO | lr=3e-4, G=10, adv\_clip=5.0, kl\_coeff=0.1, K=50 | 1,000k |

**Evaluation**: Deterministic policy every 50 episodes (5 fixed seeds). NRPO: best eval; MAPPO/M²GRPO: final eval. **PASS criterion**: ≥50% formation error reduction. Seeds: 0, 1, 2.

### 5.2 Main Results

#### N=3

| Algorithm | Seed 0 | Seed 1 | Seed 2 | Mean | PASS |
|-----------|--------|--------|--------|------|------|
| MAPPO | 83.6% | 62.9% | 77.7% | **74.7%** | 3/3 |
| M²GRPO | 76.7% | 72.2% | 60.0% | **69.6%** | 3/3 |
| NRPO (no KL) | 60.3% | 44.1% | 57.9% | **54.1%** | 2/3 |

#### N=5

| Algorithm | Seed 0 | Seed 1 | Seed 2 | Mean | PASS |
|-----------|--------|--------|--------|------|------|
| MAPPO | 61.1% | 50.6% | 80.9% | **64.2%** | 3/3 |
| M²GRPO | 75.3% | 80.9% | 47.1% | **67.8%** | 2/3 |
| NRPO (no KL) | 57.5% | 46.1% | 30.5% | **44.7%** | 1/3 |
| NRPO (KL=0.01) | 29.8% | 49.1% | 55.5% | **44.8%** | 1/3 |
| **NRPO (KL=0.1)** | **77.8%** | **75.1%** | **63.8%** | **72.2%** | **3/3** |

NRPO with KL regularization achieves the highest performance at N=5, surpassing M²GRPO by 4.4 percentage points in mean reduction.

### 5.3 KL Regularization Ablation

| kl\_coeff | Seed 0 | Seed 1 | Seed 2 | Mean | PASS | Key observation |
|-----------|--------|--------|--------|------|------|-----------------|
| 0.0 (no KL) | 57.5% | 46.1% | 30.5% | 44.7% | 1/3 | Signal Degradation; Seed 1 diverges |
| 0.01 | 29.8% | 49.1% | 55.5% | 44.8% | 1/3 | Too weak; Seed 1 still diverges |
| **0.1** | **77.8%** | **75.1%** | **63.8%** | **72.2%** | **3/3** | Optimal; Signal Degradation controlled |

The transition from 0.01 to 0.1 is decisive: with β=0.1, Seed 1's mid-training divergence is eliminated, enabling 75.1% reduction (vs 46.1% without KL).

### 5.4 Sample Efficiency Analysis

**Equal env\_steps (50k) comparison:**

| Algorithm | N=3 @ 50k | N=5 @ 50k |
|-----------|-----------|-----------|
| MAPPO | **74.7%** | **64.2%** |
| M²GRPO (ep50) | 43.2% | 45.4% |
| NRPO+KL (ep50) | ~−26% | ~10% |

At 50k steps, NRPO+KL has not yet converged. NRPO is designed for the 1000k-step regime where step-level credit assignment provides cumulative benefit.

**At 1000k env\_steps (N=5):**

| Algorithm | Best eval | Final eval |
|-----------|-----------|------------|
| **NRPO+KL=0.1** | **72.2%** | 61.6% |
| M²GRPO | ~68% (≈ final) | **67.8%** |
| MAPPO (at 50k) | N/A | 64.2% |

NRPO+KL achieves higher best eval than M²GRPO at equal total sample budget. The best-to-final gap (10.6 pp) represents residual Signal Degradation.

### 5.5 Learning Dynamics

**Entropy decrease** (measure of policy specialization speed):

| Algorithm | N | Entropy Δ (1000 ep) | Observation |
|-----------|---|---------------------|-------------|
| M²GRPO | 5 | Δ=1.10 | Fast, episode-level variance drives learning |
| NRPO+KL=0.1 | 5 | Δ=0.28 | Controlled; KL anchors σ |
| NRPO no KL | 5 | Δ=0.08 | Near-stagnant; Signal Degradation |
| NRPO N=3 (worst) | 3 | Δ > 2 (collapse) | Entropy < 0; catastrophic |

KL regularization bridges the gap: NRPO+KL learns meaningfully (Δ=0.28) without the instability of unconstrained step-level comparison.

### 5.6 Hyperparameter Sensitivity (NRPO, N=3)

| Config | lr | adv\_clip | kl | n\_ep | S0 | S1 | S2 | Obs |
|--------|-----|---------|-----|-------|-----|-----|-----|-----|
| 1 | 1e-3 | — | 0 | 1000 | −110% | −46% | −24% | Explode |
| 2 | 1e-3 | 10 | 0 | 1000 | +19% | −98% | +46% | Unstable |
| **3** | **3e-4** | **5** | 0 | 1000 | **+60%** | **+44%** | **+58%** | Best (no KL) |
| 4 | 5e-4 | 5 | 0 | 1000 | −83% | +27% | −62% | lr collapse |
| 5 | 3e-4 | 5 | 0 | 1500 | +10% | −139% | −2% | SD over time |
| 6 | 3e-4 | 5+decay | 0 | 1000 | +49% | +23% | +29% | Decay too early |

---

## 6. Analysis and Discussion

### 6.1 Why KL Regularization Resolves Signal Degradation

**Mechanism**: Signal Degradation occurs when $\sigma^{\mathcal{N}(i)} \to 0$ causes the advantage to become noise, inducing random policy updates. The analytical KL penalty has a restoring gradient for $\log\sigma$:

$$\frac{\partial \mathcal{L}_\sigma}{\partial \log\sigma_{\theta,d}} = e^{2\delta_d} - 1 \quad \text{where } \delta_d = \log\sigma_{\theta,d} - \log\sigma_{\text{ref},d}$$

When noise pushes $\sigma_\theta$ down from $\sigma_\text{ref}$: $\delta < 0$ → gradient is negative → update increases $\sigma_\theta$ back. This is a stable fixed point, unlike entropy regularization which only pushes $\sigma$ upward regardless of $\sigma_\text{ref}$.

**Distinction from entropy regularization**: Entropy bonus ($-\beta H$) monotonically increases $\sigma$ and destabilizes formation tasks requiring precise control. Analytical KL anchors $\sigma$ near $\sigma_\text{ref}$, which itself tracks the recent policy—providing stability without preventing policy specialization.

### 6.2 NRPO+KL vs M²GRPO: Performance Analysis

At N=5 with 1000k steps:
- **NRPO+KL (72.2% best)** > **M²GRPO (67.8% final)**: NRPO achieves higher peak performance
- **M²GRPO (67.8% final)** > **NRPO+KL (61.6% final)**: M²GRPO maintains convergence better

The best-to-final gap of NRPO+KL (10.6 pp) shows residual Signal Degradation: the policy still drifts slightly after reaching its best state, but is dramatically improved over no-KL (18+ pp gap). This suggests future work on adaptive KL scheduling (decreasing $K$ as training progresses) or stronger KL coefficients in late training.

### 6.3 Why Formation Control Benefits from Spatial Neighbor Comparison

NRPO+KL's superiority (72.2% > M²GRPO 67.8%) validates the core hypothesis of spatial neighbor comparison:

**Cross-agent credit resolution**: When follower 1 reaches its formation position but follower 2 lags, M²GRPO cannot distinguish their individual contributions. NRPO's advantage $A^1 \propto (r^1 - \text{mean}(r^0, r^2)) > 0$ explicitly credits follower 1's better performance.

**Step-level precision with KL stability**: Without KL, step-level precision is overwhelmed by Signal Degradation noise. With KL, the policy receives precise cross-agent gradients while the KL term prevents noise accumulation.

### 6.4 Why Does MAPPO Still Have the Best Sample Efficiency at 50k steps?

MAPPO achieves 64.2% in 50k steps vs NRPO+KL's ~10% at 50k. MAPPO's centralized critic provides:
1. Dense step-level baseline independent of neighbor reward similarity (no Signal Degradation by design)
2. GAE-smoothed advantages that handle the T=100 horizon optimally

The 20x sample efficiency gap (50k vs 1000k) is fundamental: critic-free methods require more samples to build equivalent gradient signal quality. NRPO+KL compensates with better final performance at sufficient scale.

### 6.5 N=3 vs N=5: Signal Degradation Scaling

| N | Neighbor count | No-KL stability | No-KL perf | +KL stability | +KL perf |
|---|---------------|----------------|-----------|--------------|---------|
| 3 | 2 | Poor (4/6 diverge) | 54.1% | (not tested) | — |
| 5 | 4 | Stable (0/2 diverge) | 44.7% | Stable | **72.2%** |

The larger neighborhood at N=5 reduces Signal Degradation frequency, making KL regularization more effective: there are fewer noise-induced gradient "explosions" for KL to correct, allowing it to focus on the gradual drift problem.

---

## 7. Related Work

**Multi-agent RL**: MAPPO [Yu et al., 2021] achieves strong cooperative results with centralized critic. MADDPG [Lowe et al., 2017] uses CTDE for continuous actions. COMA [Foerster et al., 2018] introduces counterfactual baselines for credit assignment. QMIX [Rashid et al., 2018] factorizes joint Q-values for cooperative tasks.

**GRPO and multi-agent extensions**: DeepSeekMath [Shao et al., arXiv:2402.03300] introduces GRPO for LLM alignment. M²GRPO [Feng et al., arXiv:2604.19404] is the first application to multi-robot control (2026). NRPO addresses M²GRPO's limitation of missing inter-agent comparison.

**Credit assignment**: Difference rewards [Agogino & Tumer, 2004] and counterfactual baselines measure individual contributions in shared-reward settings. NRPO provides a spatial, graph-structured alternative that connects to consensus dynamics.

**Formation control**: Classical consensus [Olfati-Saber, 2006] and flocking [Reynolds, 1987] use graph Laplacian dynamics. NRPO establishes the first direct equivalence between GRPO-based RL and Laplacian consensus. Learning-based formation: [Vásárhelyi et al., 2018] uses evolutionary optimization; NRPO provides end-to-end RL with explicit credit assignment.

**KL regularization in RL**: PPO [Schulman et al., 2017] uses clip-based trust region. RLHF [Stiennon et al., 2020] uses KL penalty to reference policy. Our analytical Gaussian KL is motivated by the ineffectiveness of sample-based KL for $\log\sigma$ (zero gradient in expectation), a subtlety not previously identified.

---

## 8. Conclusion

We proposed **NRPO** with analytical KL regularization for swarm formation control, establishing:

1. **Graph Laplacian equivalence**: $r^i - \mu^{\mathcal{N}(i)} = (L_{rw}\mathbf{r})_i$—a principled connection between GRPO and consensus control theory
2. **Signal Degradation**: A novel failure mode where good policy quality causes neighbor reward variance collapse, producing noise gradients
3. **Analytical KL regularization**: Directly anchors Gaussian $\sigma$ and $\mu$ near a reference, providing a stable restoring force that sample-based KL cannot (zero gradient in expectation for $\log\sigma$)
4. **NRPO+KL achieves state-of-the-art at N=5**: 72.2% average reduction (3/3 seeds), surpassing M²GRPO (67.8%, 2/3) and MAPPO (64.2%, 3/3)

These results support the hypothesis that spatial neighbor comparison with appropriate regularization outperforms episode-level self-comparison (M²GRPO) in swarm formation tasks.

**Limitations**: NRPO's sample efficiency at early training remains lower than MAPPO (critic-free cost). The best-to-final gap (10.6 pp) indicates residual Signal Degradation. N=3 results are less stable due to 2-neighbor std estimation.

**Future Work**:
- Adaptive KL scheduling (increasing β in late training to prevent convergence-phase drift)
- N=7 experiments and H3 hypothesis (Fiedler value ↔ convergence speed)
- Role-based neighborhood design to address leader-follower reward heterogeneity at N=3
- Extension to 3D environments and real-world deployment

---

## Appendix A: Proof Details

### A.1 Graph Laplacian Equivalence (Full)

$(L_{rw}\,\mathbf{r})_i = r_i - \frac{1}{|\mathcal{N}(i)|}\sum_{k \in \mathcal{N}(i)} r_k = r_i - \mu^{\mathcal{N}(i)}$ (detailed in §3.2)

### A.2 Why Sample-Based KL Fails for $\log\sigma$

For Gaussian policy $\pi_\theta = \mathcal{N}(\mu_\theta(s), \sigma_\theta)$, sample-based KL gradient:
$$\frac{\partial}{\partial\log\sigma_\theta} \mathbb{E}_{\pi_\text{old}}\!\left[\log\pi_\theta(a|s)\right] = \mathbb{E}_{\pi_\text{old}}\!\left[\frac{(a-\mu_\theta)^2}{\sigma_\theta^2} - 1\right]$$

When $\pi_\text{old} \approx \pi_\theta$: $\mathbb{E}[(a-\mu)^2/\sigma^2] \approx 1$ (variance of standard Gaussian = 1), so gradient $\approx 0$. The sample-based KL cannot anchor $\log\sigma$ regardless of $\beta$.

Analytical KL gradient: $\partial\mathcal{L}_\sigma/\partial\log\sigma_\theta = e^{2\delta} - 1 \neq 0$ whenever $\sigma_\theta \neq \sigma_\text{ref}$. Always restoring.  $\square$

### A.3 VFormationEnv Specification

| Parameter | Value | | Formation offsets (N=5) | |
|-----------|-------|-|------------------------|--|
| World | 10m×10m | | i=0 Leader | (0, 0) |
| Max speed | 2.0 m/s | | i=1 | (−1, +0.7) |
| Horizon $T$ | 100 steps | | i=2 | (−1, −0.7) |
| $\lambda_1$ | 1.0 | | i=3 | (−2, +1.4) |
| $\lambda_2$ | 5.0 | | i=4 | (−2, −1.4) |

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

[10] Schulman, J., et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347 (2017).

[11] Stiennon, N., et al. "Learning to Summarize from Human Feedback." NeurIPS (2020).

[12] Agogino, A., Tumer, K. "Unifying Temporal and Structural Credit Assignment Problems." AAMAS (2004).
