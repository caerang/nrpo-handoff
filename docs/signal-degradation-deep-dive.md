# Signal Degradation 심층 해부 (Deep Dive)

작성: 2026-06-22 · 대상: NRPO 연구의 1차 기여인 Signal Degradation을 처음부터·다각도로 이해

> 이 문서는 NRPO 프로젝트가 **스스로 발견·명명한** 실패 양상(failure mode) "Signal Degradation"을
> 정의 → 기원 → 메커니즘 → 6가지 관점 → 야기하는 문제 → 정량 증거 → 완화 → 유사현상 구분 → 일반성
> 순으로 해부한다. 모든 수치는 `docs/result_summary.md`·`docs/sd_metrics.md`(cross-check 7/7)에 근거.

---

## 0. 한 줄 정의

> **Signal Degradation**: 정책이 좋아질수록 *그룹 내 보상 차이*가 잡음 수준으로 소멸하는데, **z-score 정규화가 그 소멸하는 차이를 다시 O(1) 크기로 증폭**해서, 어드밴티지가 *부호는 무작위이고 크기는 full-scale*인 잡음 신호로 변질 → 정책이 좋은 상태에서 **표류(drift)**하는 현상.

핵심 역설: **정책이 잘할수록 학습 신호가 더 나빠진다.** 보통의 RL은 좋은 상태 근처에서 신호가 약해져 *수렴*하는데, Signal Degradation은 좋은 상태 근처에서 신호가 *잡음으로 증폭*되어 *발산*한다.

---

## 1. 어디서 나온 개념인가 (기원)

**외부 논문 개념이 아니다 — 이 NRPO 프로젝트의 발견이다.**

- **발견 경로:** Phase 4(NRPO N=3 실험) 디버깅 중 관찰됨. NRPO 정책이 좋은 형성(formation)에 도달한 뒤 **다시 나빠지는**(best eval 이후 final eval 악화) 패턴이 반복됨. 학습률·엔트로피를 낮춰도 안 풀려서, "왜 *수렴된 좋은 정책*이 스스로 이탈하는가"를 파고든 결과 메커니즘을 규명.
- **명명·수식화:** "Signal Degradation"으로 명명하고, z-score 어드밴티지의 분모 $\sigma^{\mathcal{N}(i)} \to 0$ 구조로 수학적으로 특징지음.
- **포지셔닝 변화:** 처음엔 "NRPO(step-level neighbor advantage) **고유**"로 봤으나, 심층 리뷰(M1) 후 **"group-relative normalizer가 그룹 보상 분산 붕괴 시 겪는 *일반 현상*, NRPO/공간 이웃 비교가 가장 선명한 사례"**로 격상(§9).
- **개념적 인접:** 분산 정규화의 병리(variance-normalization pathology)는 PopArt(arXiv:1809.04474)의 동기 등에서 부분적으로 알려졌으나, **"group-relative 어드밴티지가 consensus(수렴) 근처에서 normalizer collapse로 잡음 증폭"**이라는 구체적 프레임은 이 연구의 novelty.

> 출처 박스: NRPO 어드밴티지 = M²GRPO(arXiv:2604.19404)의 그룹을 "공간 이웃"으로 재정의. GRPO 원조 = DeepSeekMath(arXiv:2402.03300).

---

## 2. 핵심 메커니즘 (한눈에)

NRPO 어드밴티지:
$$A^i_{j,t} = \frac{r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}}{\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon}$$

이건 "이웃 보상 집합 안에서 에이전트 $i$의 **z-score**"다. z-score의 결정적 성질: **스케일 불변(scale-invariant)**. 모든 보상에 상수를 곱해도 z-score는 그대로다.

붕괴 연쇄:
$$\text{좋은 정책} \Rightarrow \text{이웃 보상 유사} \Rightarrow \underbrace{(r^i-\mu) \to 0}_{\text{신호 소멸}} \ \text{그리고}\ \underbrace{\sigma^{\mathcal{N}(i)} \to 0}_{\text{분모 소멸}}$$

분자와 분모가 **함께** 0으로 가므로 z-score $|A|$는 **0이 되지 않고 O(1)로 유지**된다. 그런데 이때 살아남은 $(r^i-\mu)$는 *의미 있는 형성 차이*가 아니라 *측정/확률 잡음*이다. → **잡음을 full-scale 그래디언트로 되돌리는 증폭**.

| 단계 | 보상 차이 $|r^i-\mu|$ | 분모 $\sigma$ | 어드밴티지 $|A|$ | 의미 |
|------|---------------------|---------------|------------------|------|
| 형성 나쁨 (학습 초기) | 큼 | 큼 | O(1) | 신호=진짜 차이 → 유의미 |
| 형성 좋음 (수렴 근처) | ≈0 (잡음) | ≈0 | **여전히 O(1)** | 신호=잡음 → **부호 무작위** |

→ "**크기는 그대로(O(1)), 내용은 잡음(부호 무작위)**" = Signal Degradation.

---

## 3. 다각도 설명 (6 관점)

### 관점 A — 통계/z-score: 스케일 불변성의 역습
z-score는 분포의 *모양*만 보고 *크기*를 버린다. 좋은 정책 근처에서 이웃 보상은 "거의 같지만 미세하게 다른" 분포다. z-score는 그 미세한 차이를 "표준편차 단위"로 환산하므로, 차이가 0.001이든 100이든 **항상 O(1) z-score**를 뱉는다. 차이가 잡음이 되어도 출력 크기는 줄지 않는다.

### 관점 B — 신호 대 잡음비(SNR): 정규화가 SNR 붕괴를 가린다
SNR = 신호/잡음. 학습이 진행되면 *신호*(에이전트 간 진짜 형성 차이)가 *잡음*과 함께 0으로 간다 → SNR이 정의 불능 영역으로. 정상적이라면 신호가 약하면 업데이트도 약해야 하는데, **z-score 정규화가 출력 크기를 일정하게 유지**해서 "SNR이 무너졌다는 사실 자체를 숨긴다." 약한 신호를 강한 신호처럼 취급.

### 관점 C — 잡음 모델(noise model): 순수 잡음의 z-score
수렴 근처 보상을 $r^i = \bar r + \eta^i$ (η = 작은 확률 변동)로 쓰면:
$$A^i = \frac{\eta^i - \bar\eta^{\mathcal{N}}}{\mathrm{std}(\eta^{\mathcal{N}}) + \epsilon}$$
이는 **순수 잡음 $\eta$의 z-score**다 — 크기 O(1), 부호 무작위. 정책은 "어느 에이전트가 더 잘했나"를 잡음 동전던지기로 결정해 full-scale로 업데이트한다.

### 관점 D — 합의 동역학/제어이론: consensus residual의 소멸
NRPO 분자는 그래프 라플라시안과 동치: $r^i - \mu^{\mathcal{N}(i)} = (L_{rw}\mathbf{r})_i$ = **consensus residual**(합의 잔차). 형성이 합의(consensus)에 도달하면 잔차 → 0이다. 즉 "추진할 신호"가 물리적으로 사라진 지점이다. 그런데 분모 정규화가 그 빈 잔차를 다시 키운다. → **합의에 도달한 보상이 곧 신호의 죽음**이라는, 제어이론적으로 자연스러운 해석. (이웃이 많을수록 합의가 빨라 더 일찍 죽음 → §5 N=7.)

### 관점 E — 최적화/그래디언트: 흡수장벽 없는 무작위 보행
좋은 정책은 형성-오차 공간의 **경계(저오차 영역의 가장자리)**에 앉아 있다. 부호 무작위 O(1) 그래디언트는 기댓값 변위가 0이지만, **좋은 상태로 되돌리는 복원력(restoring force)이 없으면** 무작위 보행은 *한쪽(이탈)으로만* 갈 수 있다(흡수장벽 부재). 게다가 advantage clip(수렴 근처 10.5% 발동, §6)이 **방향 비대칭**을 더해 표류에 방향성을 준다. → 단순 진동이 아니라 *체계적 이탈*.

### 관점 F — baseline 대조: 왜 MAPPO·M²GRPO는 안 겪나
- **MAPPO**: 학습된 크리틱 $V(s)$가 baseline. $V$는 $\sigma^{\mathcal{N}}$와 **무관**하게 학습되므로, 이웃 보상이 수렴해도 어드밴티지가 폭주하지 않는다. (그래서 drift 4.6pp로 작음.)
- **M²GRPO**: 그룹 = "한 에이전트의 G개 *병렬 환경* episodic return". 서로 다른 환경의 확률적 return은 수렴 근처에서도 **분산이 persist**한다 → normalizer가 NRPO처럼 급격히 0으로 붕괴하지 않음. (drift 5.2pp.)
- **NRPO**: 그룹 = "같은 step의 *공간 이웃*". 공간 이웃은 형성이 좋아지면 **가장 빨리 동일해진다** → normalizer가 가장 급격히 붕괴 → SD가 가장 선명. (drift 10.7pp, no-KL 20.0pp.)

---

## 4. 어떤 문제를 야기하나 (결과)

1. **정책 표류(policy drift)**: 좋은 상태를 스스로 버리고 성능이 정점 이후 퇴행. best ≠ final.
2. **체크포인트 신뢰 불가**: 최종(final) 체크포인트를 믿을 수 없음 — 정점은 일시적(transient). best-to-final gap이 곧 SD의 정량 지문.
3. **큰 이웃에서 악화**: N이 클수록 합의가 빨라 σ가 더 일찍 붕괴 → drift가 더 일찍·크게 시작 (N=7: 평균 final 감소 38.8%로 N=5의 ~61% 대비 급락).
4. **critic-free + long-horizon 정밀제어에 치명**: 형성 *유지*(T=100 long-horizon)처럼 좋은 상태를 오래 붙들어야 하는 태스크에서 특히 위험.
5. **단순 처방으로 안 풀림**: 학습률↓·엔트로피 정규화로 해결 안 됨 — 엔트로피는 σ를 *무조건* 키워 정밀 형성 제어를 오히려 흔든다(§7).

---

## 5. 정량 증거 (이 프로젝트 데이터)

### 5.1 Drift gap = SD의 지문 (N=5, matched footing)
| 알고리즘 | best→final drift |
|---------|:---:|
| MAPPO (critic) | 4.6pp |
| M²GRPO (episode-level) | 5.2pp |
| **NRPO+KL=0.1** | **10.7pp** (≈2배) |
| NRPO no-KL | **20.0pp** |
| NRPO KL=0.01 | **60.5pp** (seed1 발산) |

→ **step-level neighbor estimator만 drift가 두드러진다** = SD가 그 추정기에 가장 선명.

### 5.2 증폭 직접 측정 (`sd_metrics.md`, best.pt 롤아웃)
형성이 좋아질 때(오차 상위25% → 하위25%):

| 지표 | 형성 나쁨 | 형성 좋음 | 변화 |
|------|:---:|:---:|:---:|
| 이웃 σ | 0.51 | 0.076 | ↓ |
| 보상 차이 $|r-\mu|$ | 0.60 | 0.079 | **7.6× 감소** |
| 어드밴티지 $|A|$ | 1.31 | 1.40 | **거의 불변(O(1))** |
| 증폭계수 $1/(\sigma+\epsilon)$ | 4.7 | 16.9 | **3.6× 증가** |
| clip 발동률 | 3.0% | 10.5% | **3.5×** |

→ "보상 차이는 7.6배 줄어 잡음이 되는데 |A|는 그대로 O(1)" = **증폭의 직접 증거**.

> ⚠️ 한계(리뷰어 M2): 위 증폭 증거는 *수렴된 정적 best.pt 스냅샷*의 상관이다. "증폭이 *학습 중* drift를 *일으킨다*"는 동역학적 인과는 학습-시점 곡선(A3b, `docs/a3b-execution-plan.md`)으로 보강 예정.

---

## 6. 완화 — 분석적 가우시안 KL 정규화

**처방:** 정책의 가우시안 파라미터(log-std, mean)를 주기적으로 갱신되는 *참조 정책* 근처에 고정하는 **분석적 KL 페널티**.

$$\mathcal{L}_\sigma = \frac{1}{D}\sum_d \tfrac{1}{2}\!\left(e^{2\delta_d} - 1 - 2\delta_d\right),\quad \delta_d = \log\sigma_{\theta,d}-\log\sigma_{\text{ref},d}$$

핵심: $\mathcal{L}_\sigma$의 그래디언트 $e^{2\delta}-1$은 **복원력(restoring force)** — 잡음이 $\sigma_\theta$를 ref 아래로 밀면 도로 끌어올린다. 안정 고정점(stable fixed point)이라 잡음 업데이트로의 과몰입을 막는다.

| 항목 | 효과 |
|------|------|
| β=0 → β=0.1 | drift **20.0 → 10.7pp** (≈절반) |
| 왜 *분석적* KL? | 표본 기반 KL은 $\log\sigma$에 대해 기댓값 그래디언트 0(Appendix) → σ 붕괴를 못 막음. 분석형만 복원력 제공 |
| 왜 엔트로피 정규화는 안 되나? | 엔트로피는 ref와 무관하게 σ를 *무조건* 키움 → 정밀 형성 제어 불안정. KL은 *ref 근처*로 고정 = 안정 |
| 한계 | drift를 **절반으로 줄일 뿐 제거 못 함**(잔여 10.7pp). SD는 *완화*이지 *해결*이 아님 → adaptive KL scheduling이 future work |

---

## 7. 유사 현상과의 구분 (헷갈리지 말 것)

| 현상 | Signal Degradation과의 차이 |
|------|------------------------------|
| Catastrophic forgetting | 과거 지식 망각 ✗ — SD는 *어드밴티지 추정*의 구조적 병리, 수렴 *근처*에서 발생 |
| Reward hacking | 보상 악용 ✗ — credit-assignment 정규화 문제 |
| Plasticity loss / primacy bias | 네트워크 가소성 상실 ✗ — SD는 *신호가 잡음화*되는 것 |
| 일반 PPO 불안정 | critic 있는 PPO는 분모 붕괴 없음 ✗ |
| **변동성 정규화 병리(PopArt 동기)** | **유사·인접** ✓ — return 스케일 정규화의 위험과 같은 계열. SD는 이를 *group-relative + consensus 근처*로 구체화한 사례 |

---

## 8. 일반성 — group-relative 전반의 원칙

SD의 발생 조건은 좁게는 "공간 이웃 z-score"가 아니라 넓게 **"그룹 내 보상 통계로 정규화하는 모든 추정기에서, 그룹 보상 분산이 수렴에 따라 0으로 붕괴할 때"**다. 노출되는 대상:

- **GRPO 계열 전반**: 한 그룹(같은 prompt의 응답들 / 한 에이전트의 G 환경 등)의 보상이 모두 비슷해지면 그룹 std → 0.
- **PopArt류 return 정규화**: 정규화 통계가 퇴화하는 영역.
- **NRPO/공간 이웃**: 공간 이웃이 형성 합의 근처에서 *가장 빨리* 동일해져 → **가장 선명한 발현**.

→ 그래서 NRPO 논문은 SD를 "한 알고리즘의 버그"가 아니라 **"group-relative RL의 설계 원칙(수렴 근처 normalizer collapse)"**으로 제시한다(리뷰어 M1 반영).

---

## 9. 직관 비유 모음

- **확성기 비유:** 합창단(이웃)이 다 같은 음량으로 맞춰가면, 음향기사(z-score)가 "상대 음량 차이"를 자동 증폭한다. 차이가 거의 없어지면 *마이크 잡음*까지 최대 볼륨으로 키워버린다 → 무대가 잡음으로 뒤덮임.
- **시험 등수 비유:** 반 전체가 만점에 수렴하면(좋은 정책), 0.1점 차이가 *표준편차 단위*로는 큰 z-score가 된다 → "사실상 동점인데 등수를 무작위로 갈라 전교 1등처럼 상/벌"을 준다.
- **평형점 비유:** 공이 계곡 바닥(좋은 상태)에 있는데, 바닥이 평평해서(σ→0) 미세한 잡음 바람이 *원래 크기로 증폭*되어 공을 한쪽으로만 밀어낸다(복원력 없음).

---

## 다음 단계 / 더 읽을 것

- `docs/qna-grpo-group-advantage.md` — GRPO 그룹 어드밴티지와 NRPO 재정의(SD의 출발점인 z-score 구조).
- `docs/result_summary.md` — drift gap 동일-footing 재집계(§5.1 출처).
- `docs/sd_metrics.md` — 증폭 정량 지표(§5.2 출처), 생성: `scripts/analyze_signal_degradation.py`.
- `docs/a3b-execution-plan.md` — SD 인과를 *학습-시점* 곡선으로 승격하는 다음 실험(M2 닫기).
- `docs/paper-en/main.tex` §"Signal Degradation: Analysis and Mitigation" — 논문 본문(1차 기여).
- `_workspace/08_reviewer_review.md` — SD 주장의 약점(M1 일반성·M2 인과)과 보강 방향.
