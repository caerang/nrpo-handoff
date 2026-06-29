# CLAUDE.md — swarm-grpo 프로젝트 컨텍스트

> 이 파일은 새 Claude Code 세션에서 작업을 즉시 이어받을 수 있도록 프로젝트 상태를 기록한다.
> 세션이 끝날 때마다 "현재 상태" 섹션을 업데이트할 것.

---

## 1. 연구 목표 (한 줄)

**NRPO (Neighbor-Relative Policy Optimization)** — GRPO의 그룹 어드밴티지를 "공간 이웃 에이전트"로 재정의하여 swarm formation control에 적용하는 알고리즘 개발 및 논문 작성.

---

## 2. 배경 (압축)

- **M²GRPO** (arXiv:2604.19404): GRPO를 multi-agent RL로 확장한 유일한 swarm 논문 (2026-04 기준).
  - 그룹 = "한 에이전트의 G개 병렬 환경 trajectory". Critic 없이 z-score로 어드밴티지 계산.
  - 약점: episode-level advantage (step 신호 없음), 이웃 정보 미반영, KL 정규화 부재.
- **NRPO 핵심 수식**: $A^i_{j,t} = (r^i_{j,t} - \mu^{\mathcal{N}(i)}_{j,t}) / (\sigma^{\mathcal{N}(i)}_{j,t} + \epsilon)$
  - 그룹 = "같은 step의 공간 이웃 에이전트들" → step-level + cross-agent credit
  - Graph Laplacian consensus 동역학과 수학적으로 동치 (novelty의 핵심 근거)
- **8주 연구 계획**: `docs/nrpo-research-proposal.md`

---

## 3. 전체 구현 로드맵

| Phase | 내용 | 상태 |
|-------|------|------|
| Phase 0 | Docker 환경 설정 | ✅ 완료 |
| Phase 1 | V-formation 환경 구현 | ✅ 완료 |
| Phase 2 | MAPPO sanity check | ✅ 완료 (3 seeds PASS) |
| Phase 3 | MAGRPO 어드밴티지 + M²GRPO 구현 | ✅ 완료 (3 seeds PASS) |
| Phase 4 | NRPO 구현 + N=3 실험 | 🟡 부분 완료 (2/3 seeds, best eval 기준) |
| Phase 5 | 디버깅 | 🔲 필요 시 |
| Phase 6 | 결과 정리 + 3-way 비교 + N=5/7 확장 | 🟡 진행 중 (N=5·N=7 완료, H3 안정성 곡선 확보, 논문 반영 완료) |

세부 완료 기준: `docs/m2grpo-formation-baseline-tasks.md`

---

## 4. 현재 상태 (2026-06-15 기준)

### 완료
- **Docker 환경**: `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` 기반 이미지 빌드 완료.
- **Phase 1 완료 및 검증**: `scripts/verify_env.py` 통과.
- **Phase 2 완료**: MAPPO 3 seeds PASS (50%+ formation error 감소).
- **Phase 3 완료**: M²GRPO 3 seeds PASS (50%+ formation error 감소).
- **Phase 4 부분 완료**: NRPO N=3 full graph — 2/3 seeds best eval PASS (Seeds 0, 2 ✅; Seed 1 구조적 한계).
- **N=5 + KL reg=0.1 완료**: NRPO N=5 3/3 seeds PASS (best eval 72.2% avg) — 돌파구 확인.
- **N=3 + KL=0.1 (Option B) 완료 (2026-06-10)**: 2/3 seeds PASS. Seed 1을 44.1%→46.8%로 소폭 개선했으나 50% 미달 → **N=3 구조적 한계는 KL로 극복 불가** 확정. NRPO의 3/3 PASS는 N≥5에서만 성립.
- **N=7 + KL=0.1 (Option A, H3) 완료 (2026-06-15)**: 3/3 seeds PASS (평균 best 66.6%). **3/3 견실성은 N=5→N=7 지속되나 정점 성능은 N=5에서 포화**(N=7 소폭 하락) + drift 증가. 논문(EN/KO) `tab:nsize` + H3 논의로 반영·재컴파일 완료.
- **논문 N=7 반영 완료 (2026-06-15)**: `docs/paper-{en,ko}/main.pdf` 재생성 (각 7p, undefined ref 0). 남은 일은 figure placeholder 이미지 3종.

### `results/` 디렉토리 전체 인벤토리 (2026-06-10 기준)

| 알고리즘 | Run ID | 설정 | 결과 (best/final) |
|---------|--------|------|------------------|
| MAPPO | `2026-05-22_15-36-06-mappo` | N=5, 500ep | 3/3 PASS, 평균 64.2% (final) |
| M²GRPO | `2026-05-22_15-36-06` | N=5, 1000ep | 2/3 PASS, 평균 67.8% (final) |
| NRPO | `2026-05-22_11-31-02` | N=5, KL 없음, lr_decay=0.1 | 1/3 PASS (57.5/46.1/30.5) |
| NRPO | `2026-05-26_15-03-48` | N=5, KL 없음, 1500ep | 1/3 PASS (58.1/40.1/36.6) |
| NRPO | `2026-05-26_17-30-07` | N=5, KL=0.01 | 1/3 PASS (29.8/49.1/55.5) |
| **NRPO** | **`2026-05-27_17-40-22`** | **N=5, KL=0.1 ★ 대표 결과** | **3/3 PASS (77.8/75.1/63.8)** |
| NRPO | `2026-05-27_19-22-48` | N=3, KL=0.1 | 2/3 PASS (58.7/46.8/74.8) |
| NRPO | `2026-06-10_15-10-22` | N=3, KL=0.1 (Option B 재실행) | 2/3 PASS — `05-27_19-22-48`과 동일(재현성 검증) |
| **NRPO** | **`2026-06-15_10-46-21`** | **N=7, KL=0.1 (Option A, H3)** | **3/3 PASS (76.6/58.9/64.4), 평균 66.6%** |

> ⚠️ `results/nrpo/seed_{0,1,2}/` (run_id 없음)는 5월 초기 N=3 탐색 leftover. 분석 대상 아님.

### Phase 2 결과 — MAPPO (500 episodes, 50k env steps)

최종 하이퍼파라미터: `--reward_scale 0.1 --n_critic_epochs 30 --entropy_coeff 0.0`

| Seed | Init Error | Final Error | 감소율 |
|------|-----------|-------------|--------|
| 0    | 0.607m    | 0.099m      | 83.6% ✅ |
| 1    | 0.620m    | 0.230m      | 62.9% ✅ |
| 2    | 0.594m    | 0.133m      | 77.7% ✅ |

### Phase 3 결과 — M²GRPO (1000 episodes, G=10, 1000k env steps)

최종 하이퍼파라미터: `--n_episodes 1000 --G 10 --reward_scale 0.1 --entropy_coeff 0.0`

| Seed | Init Error | Final Error | 감소율 |
|------|-----------|-------------|--------|
| 0    | 0.607m    | 0.141m      | 76.7% ✅ |
| 1    | 0.620m    | 0.172m      | 72.2% ✅ |
| 2    | 0.594m    | 0.238m      | 60.0% ✅ |

### MAPPO vs M²GRPO 비교 분석 (2026-05-19 확정)

**동일 env_steps(50k) 기준 비교** — M²GRPO ep50 eval vs MAPPO 500ep final:

| Seed | MAPPO (500ep, 50k steps) | M²GRPO (50ep, 50k steps) |
|------|--------------------------|--------------------------|
| 0    | 83.6% 감소               | ~57% 감소 (0.259m)       |
| 1    | 62.9% 감소               | ~40% 감소 (0.374m)       |
| 2    | 77.7% 감소               | ~33% 감소 (0.400m)       |

**결론**: 동일 샘플 예산에서 MAPPO가 M²GRPO보다 유의미하게 빠르게 수렴.
- M²GRPO는 최종 성능은 비슷하지만 **20배 더 많은 env steps 필요**.
- 원인: episode-level advantage의 sparse credit 문제
  → step별 "어느 행동이 기여했는가" 구분 불가 → gradient signal 약함.
- **NRPO 동기 실험적 확인**: step-level advantage가 sample efficiency를 개선할 여지가 있음.

### Phase 4 결과 — NRPO N=3 full graph (1000 episodes, G=10, 1000k env steps)

확정 하이퍼파라미터: `lr=3e-4, adv_clip=5.0, n_epochs=4, reward_scale=0.1`  
평가 기준: **best eval** (학습 중 최저점, best.pt 저장)

| Seed | Init Error | Best Error (ep) | Best 감소율 | Final Error | 판정 |
|------|-----------|----------------|-----------|------------|------|
| 0    | 0.607m    | 0.241m (ep1000) | 60.3%     | 0.241m     | ✅ PASS |
| 1    | 0.620m    | 0.347m (ep1000) | 44.1%     | 0.347m     | ❌ FAIL |
| 2    | 0.594m    | 0.250m (ep850)  | 57.9%     | 0.373m     | ✅ PASS |

**Seed 1 구조적 한계**: mid-training 발산(ep450-500)으로 인해 6번의 실험에서 44.1%가 최고. N=3에서 이웃 수=2이고 리더 보상이 팔로워 평균 오차와 같아 비교가 왜곡됨.

**핵심 발견 — Signal Degradation**: 좋은 정책 달성 시 이웃 보상 std→0 → advantage가 노이즈로 변해 정책 드리프트. 이것이 NRPO 고유의 불안정성 원인이며 논문에서 다룰 finding임.

### N=5 + KL regularization 결과 (2026-05-27 확정) — 돌파구

**확정 하이퍼파라미터**: `lr=3e-4, adv_clip=5.0, kl_coeff=0.1, lr_decay=1.0, kl_ref_update_interval=50`  
**Run ID**: `2026-05-27_17-40-22`

| Seed | Init | Best Error (ep) | Best 감소율 | Final | 판정 |
|------|------|----------------|-----------|-------|------|
| 0 | 0.844m | 0.187m (ep650) | **77.8%** | 0.261m | ✅ PASS |
| 1 | 0.853m | 0.213m (ep550) | **75.1%** | 0.269m | ✅ PASS |
| 2 | 0.871m | 0.315m (ep450) | **63.8%** | 0.459m | ✅ PASS |

**→ 3/3 seeds PASS, 평균 72.2%** — NRPO N=5 최초 3/3 달성

**KL reg의 효과**:
- Seed 1: 46.1% → 75.1% (KL이 mid-training 발산 방지)
- Entropy 감소량: Δ=0.3 (이전 KL 없음: Δ=0.08 — 10배 빠른 학습)
- Signal Degradation 해소: 최고점 달성 후 drift 크게 줄어듦

**⚠️ 동일 footing 재집계 후 정정 (2026-06-18, A2-1 `scripts/aggregate_results.py` → `docs/result_summary.md`, cross-check 7/7):**

기존 "NRPO 72.2% > M²GRPO 67.8%"는 **NRPO=best vs M²GRPO=final이라는 cherry-picked footing**의 산물. 모든 알고리즘을 동일 eval 곡선 기준으로 재계산하면:

| 알고리즘 (N=5) | Best | Last-win | Final | Drift |
|---------|------|---------|-------|-------|
| M²GRPO | **73.0** | **68.6** | **67.8** | 5.2 |
| NRPO+KL=0.1 | 72.2 | 61.3 | 61.6 | **10.7** |
| MAPPO (50k) | 68.8 | 63.0 | 64.2 | 4.6 |

→ **어떤 동일 기준으로도 NRPO는 M²GRPO를 못 이김** (best 동률, final 열세, drift 더 큼).

**H1 기각 (벤치마크 우위 측면).** NRPO의 진짜 기여는 순위가 아니라 **Signal Degradation 규명 + KL이 critic-free drift를 ~2배 완화**(no-KL 20pp → KL=.1 10.7pp). 영어 논문(`docs/paper-en`)은 이 프레임으로 **전면 재포지셔닝 완료**(A2-2, 2026-06-18, 10p, undefined 0). PI 디렉티브: `_workspace/00_director_direction.md`. **한글 논문은 미반영(추후).**

**A3a 완료 (2026-06-18, 재학습 0):** SD noise amplification 정량 증거 추가 — `scripts/analyze_signal_degradation.py` → best.pt 롤아웃에서 "이웃 σ 100× 감소해도 advantage |A|는 O(1) 유지(z-score 스케일 불변=증폭), 증폭계수 1/(σ+ε) 3.6× 증가, clip 3%→10.5%". `docs/sd_metrics.md` + `fig_sd_amp`(EN 논문 Figure 2)로 반영. **A3b(로깅 패치+β=0/0.1 재학습 ~3GPU-h, training-time σ/adv-std/grad-norm 곡선)는 선택·미실행.**

**B 항목 원고 보강 완료 (2026-06-18, EN만, 재학습 0):** B1(Laplacian numerator 한정)·B2(SD noise-amplification 재서술+z-score noise model)·B3(reward λ₃=0 정합+Setup λ표)·B4(loss 최소화 부호 통일)·B5(notation N/𝒩(i)/d_i 정의)·B6(M²GRPO 보수화+shared-MLP controlled comparison)·B7(N-scan agent-count confound 명시)·B8/B9(A2-2에서 완료)·**B10(참고문헌 12→19편, 신규 7편 전부 arXiv/Crossref 검증 완료: vdn/dgn/maac/renbeard/popart/trpo/ippo, Related Work 6블록 확장)**. EN 10p, undefined 0, bibtex clean.

**B11 판정 (2026-06-19):** KAIA 템플릿이 Summary 페이지를 **명시적으로 요구**(삭제 금지) — 우리 페이지는 이미 구조 일치라 유지. 진짜 문제는 **본문 9p로 8p 제한 초과**.

**8p fit 달성 (2026-06-22):** 본문+부록+참고문헌 전부 **8페이지에 종료**(Summary는 9p, KAIA 필수 별도). 방법: **중복 제거 위주** — fig:sd 삭제(fig_sd_amp+fig_sd_train과 중복), tab:kl 삭제(tab:n5의 NRPO 행과 동일), tab:n3 삭제(tab:nsize와 중복, 한 문장 인라인), 초록·Contributions·증폭 문단 압축. fig:sd 참조는 fig:sd_train(a)로 redirect. EN 9p(=본문8+summary1), undefined 0, 에러 0. **fig:concept는 placeholder가 아니라 이미 완성된 TikZ 도식**(reward tensor 행/열 + V-formation)임을 확인 — CLAUDE.md 기존 "placeholder" 표기는 stale였음. (KO 논문 미반영.) 컴파일: `docker compose run --rm latex bash scripts/compile_latex.sh docs/paper-en`.

**최종 적대적 리뷰 + 집필 반영 완료 (2026-06-19, critical-reviewer→writing fixes, 재학습 0):** 리뷰 판정 Weak Reject(경계선). 반영: **M1**(SD를 "NRPO 고유"→"group-relative normalizer-collapse 일반현상, step-level이 최선명 사례"로 격상, PopArt 앵커 — Abstract/Contribution/SD Description) + **M3**(tab:n5에서 MAPPO를 "Reference only–not budget-matched"로 시각 분리, Abstract H3 confound 정렬, Conclusion에 "MAPPO 1M이 이길 수 있으나 기여는 critic-free 영역 한정" 선제) + m2(noise→drift 논리 고리: 경계+clip 비대칭) + m3(Laplacian "explains why"→"interpretation") + m4(KL ablation seed-1 민감성) + m6(N=7 drift 27.9 표기통일) + m7("statistically indistinguishable"→"within seed std ±6.1/±11.4, no test"). **m5 검증 중 entropy Δ 수치 오류 발견**(no-KL 실제 0.24인데 논문 "0.08 near-stagnant", N=3 ">2 collapse" 미입증) → **Learning Dynamics 절 삭제**(거짓 주장 제거). EN 10p, undefined 0, 금지표현 0. 리뷰 리포트: `_workspace/08_reviewer_review.md`. **미반영: M2(=A3b, SD 학습-시점 인과 곡선)는 재학습 필요라 보류.**

**A3b 실행 계획 수립 완료 (2026-06-19) → 새 세션에서 실행 예정:** `docs/a3b-execution-plan.md`. 5 Phase(로깅 패치 TDD → 무영향 검증 → β=0/0.1×3seed 재학습 ~3GPU-h → fig_sd_train 생성 → 논문 반영). **핵심 전제: 로깅은 read-only라 재학습이 원래 best(77.8/75.1/63.8) 재현 → result_summary/tab 숫자 불변, 새 scalar 곡선만 추가.** 페이지 예산(+1 figure)은 8p fit 작업과 결합 필수. 패치 대상 확인됨: `nrpo.py:85`(σ 미반환→return_stats), `nrpo.py:258`(grad_norm 버림), `nrpo.py:270`(result dict), `train_nrpo.py` 로깅부.

**A3b Phase 1–3 완료 (2026-06-22):** 로깅 패치(TDD, `tests/test_nrpo.py` 38/38) + 무영향 검증 + 재학습 완료. Run `2026-06-22_10-49-38_a3b_{kl01,nokl}`. **재현성 게이트 통과**(β=0.1 best 77.83/75.09/63.83 = 원본 → 표 전부 불변). 분석: `docs/a3b-results-analysis.md`(`scripts/analyze_a3b.py`). **⚠️ 핵심: 가설 부분 반증.** KL이 eval drift 2.65× 완화(0.243→0.092m, 동역학 확인)는 ✅이나, 예측한 "grad-norm/adv-std 스파이크를 KL이 억제"는 미관측(adv-std 양쪽 평평=z-score O(1), grad-norm 양쪽 상승·KL이 더 높음, nbr_sigma는 KL에서 더 붕괴). → **SD는 크기 폭발이 아니라 방향성(directional) drift, KL은 복원력(restoring force)으로 작동**(σ가 더 작아도 drift 더 작음=역설적 정합). M2 **부분 해소**. 남은 일: fig_sd_train(정직 패널, 스파이크 그림 금지) + 논문 SD 문단 재서술 + 8p fit.

### Option A — N=7 + KL=0.1 결과 (2026-06-15 확정) — H3 가설 검증

**확정 하이퍼파라미터**: `lr=3e-4, adv_clip=5.0, kl_coeff=0.1, lr_decay=1.0, kl_ref_update_interval=50`  
**Run ID**: `2026-06-15_10-46-21`

| Seed | Init | Best Error (ep) | Best 감소율 | Final | Final 감소율 | 판정 |
|------|------|----------------|-----------|-------|------------|------|
| 0 | 0.927m | 0.217m (ep700) | **76.6%** | 0.474m | 48.9% | ✅ PASS |
| 1 | 0.926m | 0.380m (ep300) | **58.9%** | 0.668m | 27.9% | ✅ PASS |
| 2 | 0.918m | 0.326m (ep350) | **64.4%** | 0.554m | 39.6% | ✅ PASS |

**→ 3/3 seeds PASS, 평균 best 66.6%**

**H3 안정성 곡선 (best eval, KL=0.1) — 핵심 결론:**

| N | 이웃 수 | 평균 best | 최저 시드 | PASS |
|---|--------|----------|----------|------|
| 3 | 2 | 60.1% | 46.8% | 2/3 |
| **5** | 4 | **72.2%** | 63.8% | 3/3 |
| 7 | 6 | 66.6% | 58.9% | 3/3 |

- **2/3→3/3 견실성 전환은 N=5에서 발생하고 N=7에서도 지속** → H3 "N 증가 → 안정성"은 **통과 견실성** 측면에서 성립.
- **단, 정점 성능은 N=5에서 포화** (N=7이 오히려 소폭 낮음) → 단조 성능 측면에서는 H3 불성립.
- **N=7에서 drift 더 큼**: 평균 final 감소 38.8% (N=5는 ~61%). 더 큰 이웃 → 합의 더 빨리 도달 → σ→0 조기 붕괴 → Signal Degradation 조기 시작.
- 논문 반영 완료: `docs/paper-en/main.tex`, `docs/paper-ko/main.tex` 모두 `tab:nsize` 표 + H3 논의 + Abstract/Conclusion/Summary 갱신. PDF 재컴파일 완료 (EN 7p, KO 7p, undefined ref 0).

### 다음 할 일 (2026-06-15 기준)

> Option A(N=7), Option B(N=3+KL), 대표 결과(N=5+KL) 모두 **완료**. 논문 본문도 N=7 반영 완료.

**Option C — 논문 최종화** ⬅️ 남은 핵심 작업

- 현재 데이터로 contribution 충분 (H1 + Signal Degradation + H3 안정성 곡선).
- **데이터 그림 3종 생성·삽입 완료 (2026-06-15)**: `scripts/make_paper_figures.py`로 실제 로그·체크포인트에서 생성 → `docs/paper-{en,ko}/figs/{fig_sd,fig_curves,fig_nsize}.pdf`. EN/KO 양쪽 `\includegraphics`로 교체·재컴파일 (EN 8p, KO 7p).
  - `fig_sd`: Signal Degradation — (a) best.pt 롤아웃의 σ vs formation error 붕괴, (b) no-KL vs KL=0.1 drift gap.
  - `fig_curves`: N=5 학습 곡선(NRPO+KL/M²GRPO/MAPPO) + KL ablation inset.
  - `fig_nsize`: full-width 이웃 수 훑기 — (a) pass-robustness, (b) best-to-final drift gap.
- **`fig:concept` 완료 확인 (2026-06-22)**: placeholder가 아니라 이미 TikZ로 완성된 도식(NRPO 행 vs M²GRPO 열 reward tensor + V-formation 기하). 추가 작업 불필요.
- 영어/한글 PDF는 `docs/paper-en/main.pdf`, `docs/paper-ko/main.pdf`.

결과는 `results/nrpo/{run_id}/seed_{N}/checkpoints/best.pt` (최고 eval) 및 `final.pt`에 저장된다.

### 향후 작업 (Future Work)

**🎯 전략 결정 (2026-06-23): "swarm-formation 도메인 유지 + venue 현실화".** 메인 ML 학회·LLM-RL 재이주는 **off**(자산은 좋으나 도메인↔venue 미스매치, 보완으로 안 풀림). **타깃 = L4DC(1순위, learning↔control 브릿지에 SD+consensus 분석이 정합) + MARL/robot-learning 워크숍(빠른 리허설), RA-L 대안.** 근거·분석: `docs/paper-improve-plane.md`.

**🔬 활성 스레드 (2026-06-25) — 분모 교체 fix → trend-test로 전환:** NRPO가 진 전부=drift(SD)임을 확인하고 **분모 교체**(`compute_nrpo_advantages(sigma_mode='neighbor'|'global'|'running')`, `train_nrpo.py --sigma_mode`) 구현·검증(test 44/44, TDD). cheap-test(`docs/denom-swap-results.md`, N=5·3seed): **fix가 drift 제거**(neighbor 12.4→global **3.9**pp, *메커니즘 인과 확증*)·**best 유지**(global 69.6≈neighbor). **그러나 V-formation서 M²GRPO 못 이김**(global final 65.7 < 67.8; best 69.6 < 73.0). running은 best 붕괴(57.2, EMA 튜닝 필요). → **"V서 이긴다" = Kill**(분모 fix는 drift 부채만 제거, 성능 우위 못 만듦; 원본 best-tie는 불안정성 산물이었음). **win 경로 = large-N + sparse-local formation**(local credit이 스케일서 sharp, M²GRPO self-baseline 열화 가설): `docs/trend-test-plan.md`(주제정의+계획). 위험우선: **N=1000 전 N≤50 sparse 추세부터.** 작업방식 가이드: `docs/research-work-guide.md`.
>
> **trend-test Phase 0 진척 (2026-06-26):** ✅ **0.1**(`make_neighbor_graph` ring/grid sparse, 차수 N-무관, 8 tests, commit `6e970bd`) + ✅ **0.2**(`VFormationEnv` `formation='grid'`+`graph_type`+`k_obs` 국소관측, obs_dim=6+4k N-무관, 20 tests, commit `c747725`) + ✅ **0.3**(2026-06-26): train_nrpo/m2grpo/mappo 셋 다 `--formation`/`--graph_type`/`--k_obs` 플래그 추가 + 모든 `VFormationEnv` 생성부(학습 envs + eval_env)에 전달. **NRPO advantage는 이미 `args.graph_type` 사용 확인**(train_nrpo.py:168, 'full' 하드코딩 *아님* — CLAUDE 노트 stale). smoke `tests/test_trend_integration.py`(N∈{5,50}×3 algo=6 tests, env 생성 kwargs 검증 + obs_dim=22 N-무관 확인) 통과, 전체 65 passed 회귀 없음. **셋 다 하위호환**(플래그 기본 v/full/None=기존 동작). 그 후 **Phase 1**: N-scan{5,10,20,50} 추세 실험(NRPO-global vs M²GRPO vs MAPPO).
>
> **trend-test Phase 1 완료 (2026-06-26~27):** `scripts/run_trend_phase1.sh` 1차 실행 → N=50 비용 과대(seed당 ~4h, 공유 GPU 박스 경합) 발견 → `scripts/resume_trend_phase1.sh`(완료 12 seed 보존, 남은 24 seed를 race-free 12 atomic job으로 flock 동적 큐 재분배, 무거운 N50 잔여 seed만 per-seed run_id `N50_s1`/`N50_s2` 분리)로 **detached 재실행** 후 **36/36 seed 완주**. 결과 `results/trend_phase1/{method}/{run_id}/seed_*`. ⚠️ **m2grpo/mappo 스크립트는 `reduction_pct`(final만) 기록, NRPO만 `reduction_best`/`reduction_final` 둘 다** → matched footing = **final%**.
>
> **🔴 trend-test Phase 2 판정 = KILL (2026-06-27):** `scripts/aggregate_trend_phase1.py` → `docs/trend-phase1-results.md`. **Δ(NRPO−M²GRPO) final% = {−17.8, −22.6, −1.9, −16.0}(N=5→50)** — NRPO가 *모든 N*에서 M²GRPO에 열세, N↑서 유리로 단조 안 기욺, **N=50 win 조건(57.7<73.7) 미충족** → 사전등록 반증 충족 → **large-N sparse-local NRPO 성능우위 방향 폐기**(risk-first cheap-kill 성공, N=1000 안 짓고 종료). 살아남는 보조: σ=global이 N=50서도 NRPO drift 낮게 유지(2.3→0.7)이나 M²GRPO drift 미기록이라 비교우위 미입증.
>
> **🧭 근본 원인 규명 (2026-06-27, `docs/trend-phase1-results.md` 말미):** **결함은 분모(σ)가 아니라 분자.** NRPO 분자 `r^i−μ^N(i)=(L_rw r)_i`는 Laplacian이 `1`을 null space로 가져 **common mode(=과제 목적 r̄↑가 실린 성분) 제거**, differential mode만 남김 → 과제 목적에 구조적으로 blind + credit이 transient 역방향/consensus 0(=SD). M²GRPO는 self-baseline(자기 다른-env 평균)이라 common-mode 개선 신호 보존 → 안 죽음. common mode 제거는 null-space 성질이라 **N 무관**(데이터 정합). "σ 고쳐도 성능 안 오름"이 결정적 단서(분모 고쳐도 분자가 버린 정보 복원 안 됨). **다음 레버 = 분자에 common-mode 복원**: **(B) 하이브리드 advantage** `A^i = self-baseline(common) + β·neighbor(differential shaping)` — NRPO를 *대체*가 아닌 *augmentation*으로 재포지셔닝(정직한 scope novel). 변형: potential-based shaping(정책불변), counterfactual/difference rewards(COMA·WLU). 대안 (A): 전장 교체(바람/해류 속 swarm 등 differential-mode 지배 과제). **다음 실험(미실행, risk-first): (B) 하이브리드를 V-formation서 먼저 red-team.**
>
> **🟢 common-mode 극복 — 아이디어 카탈로그 + A1/C1 구현·실행 중 (2026-06-27):** 보존법칙(순수 상대성→common 블라인드, 극복은 루트A[advantage에 복원]/루트B[목적에서 제거] 둘뿐) 정리 → `docs/common-mode-fix-ideas.md`. risk-first 1순위 = **A1(α-shift: `residual=x_i−α·μ_N`, 공통계수 (1−α)) + C1(Δ-signal: level→improvement)** — 순수 neighbor 유지하며 가장 싸게 "고치면 NRPO 살아나나". **구현 완료(commit `964e1fd`, TDD)**: `compute_nrpo_advantages(alpha, signal_mode)` + `train_nrpo.py --alpha/--signal_mode`, `tests/test_alpha_signal.py` 7개(하위호환 bit-identical + common 복원 불변식 + Δ 정의), 전체 117 passed. **ablation 실행 중(detached, commit `964e1fd`+런처)**: `scripts/run_a1c1_ablation.sh` — **V-formation full-graph N=5**(common-지배=fix 효과 보이는 올바른 무대)서 α{1,0.75,0.5}+0.0 × signal{level,imp} + M²GRPO 기준 = 8 setting×3 seed=24 run, 결과 `results/a1c1/{nrpo,m2grpo}/{run_id}/seed_*`(run_id=a{100|75|50|0}_{lv|imp}, N5), 로그 `logs/a1c1/`. ETA ~3–5h. 계획·사전등록 `docs/a1c1-cheaptest-plan.md`(P-A1 α<1>현NRPO / P-C1 Δ≥level / P-best M²GRPO parity, 천장=parity). 완료 후 `scripts/aggregate_trend_phase1.py` 패턴으로 final% 집계→판정→Go(통계)/Pivot(효과 축만)/Kill(→hybrid B/관점전환).
>
> **🔴 A1C1 판정 + 귀인 = 이웃 아이디어 종합 반증 (2026-06-29, `docs/a1c1-results.md`):** ablation(`scripts/aggregate_a1c1.py`): 최적 a050_imp(α=0.5+Δ) final **85.0** > M²GRPO 67.8 처럼 보였으나 — **적대적 귀인으로 reframe**: raw Δ(이웃X) **87.5** · self+Δ(이웃X) **87.9** 둘 다 neighbor+Δ(85.0) **상회** → **이웃은 레버 아님(오히려 약간 해로움).** 진짜 레버 = **step-level credit**: self+level step(86.5) vs M²GRPO episode(67.8) = **+18.7**. **NRPO/이웃 아이디어 3회 반증**(V원판 + grid 전N + α/Δ로도 무가치) → 이웃-상대 스레드 **종료.** 귀인 안 했으면 "NRPO 승리" 거짓 주장 날 뻔(red-team 성공). **살아있는 단 하나 = step-level critic-free credit**(이웃 무관). 단 ① KL confound(self=train_nrpo KL0.1, M²GRPO=KL없음) ② V reward≈−eval지표라 step credit trivially 정렬(과제특유 의심). **사용자 결정(2026-06-29): step-level 통제 검증.** → `compute_self_advantages(self_level={step,episode})` 추가(TDD, train_nrpo `--self_level`) + **통제 실험 실행 중(detached `selfep`)**: episode-self를 *동일 코드·KL*로(`selfep_lv`, results/a1c1/nrpo/selfep_lv_s*) → step(self_lv 86.5) vs episode(selfep) 차이=순수 step 효과, selfep vs M²GRPO(67.8) 차이=KL artifact 점검. 완료 후 `scripts/aggregate_a1c1.py` 자동 판정. 살면 2nd 과제(reward≠eval지표) 일반화 → "step-level critic-free credit가 episode-level M²GRPO 개선" 논문(이웃 버림).
>
> **🟢 PI 3차 재평가 + 선행조사 + 외란 cheap-test = 양성 경로 처음 열림 (2026-06-29):** `_workspace/00_director_direction_2026-06-29.md`(PI 적대적 재평가) + `_workspace/02_surveyor_litreview.md`(선행조사). **선행조사 결론**: C4(Laplacian 동치)=기존정리(Olfati-Saber 2004)→해석으로 강등, SD=DARLING 2025(arXiv 2509.02534) 선점→인용·구별, Δ=PBRS 정책불변=Ng1999 커버불가→증명/삭제, **C5(common-mode blind)=합성으로만 생존(folklore 공격 中), C5 외란 따름정리(double-dissociation)=유일 완전신규**. → 모든 novelty가 외란 실험 한 곳에 집중. **외란 cheap-test 결과(`docs/disturbance-results.md`, `scripts/aggregate_disturbance.py`)**: VFormationEnv `lambda_disturbance`(공간-공통 보상 shock, 별도 dist_rng→동역학불변; train_nrpo/m2grpo `--lambda_disturbance`; TDD `tests/test_disturbance.py`). λ∈{0,2}×{neighbor σ=global/self step/M²GRPO}×3seed. **이중해리 확인=True**: λ=0 self압승(86.5>nbr65.7), λ=2 **neighbor가 self(+26.0)·M²GRPO(+4.8) 초과, neighbor는 외란에 +0.0 bit-identical 불변**(r_i+c−mean(r_j+c)=r_i−mean r_j), self −46.8 붕괴·M²GRPO −6.8. **약점**: M²GRPO 우위 약함(+4.8 구간겹침; iid외란이 episode-level서 평균상쇄)→**시간상관(AR1/episode-상수) 외란 필요**; 합성 shock "rigged" 비판여지; n=3 단일과제. **go/no-go=Conditional-Go(양성경로)**. 다음(싸게): ① 시간상관 외란 재실행으로 M²GRPO 우위 선명화 ② 살면 seed확장+검정+2nd과제 ③ "예측+검증 double-dissociation" 논문(C4=해석/인용, SD=DARLING인용, Δ삭제).

**핵심 다음 작업 #1 — 통계 유의성 보강 (사전등록 완료, 미실행)**: `docs/statistical-analysis-plan.md`. 현 n=3·검정없음 → **핵심 조건 20 seeds 재실행(약한 조건 10) + paired bootstrap CI/Wilcoxon + effect size + Holm 보정**. 데이터 보기 전 가설·지표·생존규칙 고정. **drift gap(=SD 시그니처)**은 primary(3시드 paired-t 단측 p≈0.027 → 견고 통과 예상), parity·N=5정점 같은 약한 주장은 무차이로 정리 예상(=목표). best의 max-selection 편향 → drift/final primary. eval n_eps 5→20(노이즈↓). pairing 게이트(m2grpo/mappo env-seed 관례) 돌리기 전 검증. ~45–50 GPU-h. A3b 로깅과 통합(20-seed SD 곡선 동시 획득). 살아남는 3주장(drift gap·KL 완화·발산율)만 검정값과 함께 강하게.

**핵심 다음 작업 — 일반성/인과 실험 (계획 완료, 미실행, L4DC 타깃으로 재조정)**: `docs/generality-experiment-plan.md`. SD를 "step-level NRPO 특수"에서 "**group-relative 정규화 일반 현상**"으로 격상 + **인과 개입**으로 규명(L4DC 핵심). 유지: A4(M²GRPO env-다양성 제거로 정규화 붕괴→drift), **A5(σ-floor 개입으로 drift 인과 제어)**, A3(음성 대조군), 5 seeds+검정. 추가: Fiedler↔수렴 경험 연결. 축소: 2nd env 선택. **~20 GPU-h 이하**. 반증가능 P1–P3 사전 등록.

**기타 (우선순위 낮음)**

| 항목 | 내용 | 목적 | 우선순위 |
|------|------|------|:-------:|
| **Mamba backbone ablation** | 현재 전 실험이 고정한 MLP(hidden=64, 2-layer) 대신 Mamba 등 시퀀스 backbone으로 재학습·비교 | 표현력 향상이 advantage estimator 재정의(neighbor/step-level) 효과와 **독립**인지 분리 | 하 |
| H2 (step vs episode) | T=50/100/200에서 NRPO vs NRPO(episode) | step-level dense credit의 long-horizon 우위 직접 검증 | 중 |
| Abl-1 이웃 정의 | Full vs Role-based(팔로워끼리) | N=3 구조적 한계 원인 분리 | 중 |

> **Mamba ablation 방침 (확정)**: backbone은 **의도적으로 MLP 고정** — `docs/m2grpo-formation-baseline-tasks.md` 기본방침·D3대로 *MLP로 (MA)GRPO·NRPO advantage 효과를 먼저 독립 검증*한 뒤 Mamba를 *나중에* 추가한다. 동시에 바꾸면 성능 변화가 advantage 때문인지 backbone 때문인지 confound되기 때문. **단 Signal Degradation은 분모 σ→0 정규화 현상이라 backbone 표현력으로 사라질 것으로 기대하지 않음** → Abl은 *성능* 향상 가능성을 보되 SD 결론은 뒤집지 않을 것이라는 가설(검증 필요). 상세: `docs/research-proposal-v2.md` §7.3 Abl-4.

---

## 5. 프로젝트 파일 구조

```
swarm-grpo/
├── CLAUDE.md                   ← 이 파일 (세션 컨텍스트)
├── Dockerfile                  ← pytorch:2.4.0-cuda12.4-cudnn9-devel 기반
├── docker-compose.yml          ← GPU 마운트, network_mode: host, .:/workspace
├── requirements.txt            ← pettingzoo, gymnasium, matplotlib, tensorboard 등
├── README.md                   ← 빌드/실행 방법
│
├── src/                        ← 구현 코드
│   ├── envs/
│   │   └── v_formation_env.py  ← [Phase 1 완료] VFormationEnv
│   └── (algorithms/, utils/ 예정)
│
├── scripts/
│   └── verify_env.py           ← [Phase 1] 환경 검증 스크립트
│
├── results/
│   └── m2grpo_baseline/        ← 실험 결과 저장 위치
│       ├── init_state.png      ← 초기 상태 시각화
│       ├── final_state.png     ← random rollout 최종 상태
│       └── random_rollout.png  ← reward 곡선
│
└── docs/                       ← 연구 노트 (읽기 전용 참고)
    ├── CLAUDE.md               ← docs 디렉토리 자체 가이드 (별도)
    ├── nrpo-research-proposal.md
    ├── m2grpo-formation-baseline-tasks.md  ← 구현 체크리스트 (핵심 참고)
    └── quick_review/
        └── m2grpo-paper-deep-dive.md
```

---

## 6. 핵심 설계 결정 (코드 작성 전 확정된 사항)

| 항목 | 결정값 | 근거 |
|------|--------|------|
| 에이전트 수 N | 3 (이후 5, 7로 확장) | 단순성, 시각화 용이 |
| 환경 | 자체 작성 `VFormationEnv` | PettingZoo 의존 없이 reward 자유도 확보 |
| Policy backbone | MLP (hidden=64, 2-layer) | Mamba는 ablation으로 나중에 |
| 병렬 환경 G | 10 | M²GRPO 원논문 그대로 |
| Episode horizon T | 100 | formation maintenance는 T=25보다 길어야 |
| Baselines | MAPPO (필수) + Independent PPO | M²GRPO와 비교할 주 기준선 |
| 세계 크기 | 10m × 10m | |
| 최대 속도 | 2.0 m/s | |
| 충돌 거리 d_min | 0.3 m | |
| λ_formation | 1.0 | sweep 필요 |
| λ_collision | 5.0 | sweep 필요 |
| λ_forward | 0.1 | 제자리 최적해 방지 |

---

## 7. VFormationEnv 핵심 스펙 (구현 참고)

**파일**: `src/envs/v_formation_env.py`

```python
from src.envs import VFormationEnv

env = VFormationEnv(n_agents=3, max_steps=100, seed=42)
obs = env.reset()          # dict {0: ndarray(14,), 1: ndarray(14,), 2: ndarray(14,)}
obs, rewards, dones, infos = env.step({0: action0, 1: action1, 2: action2})
# action: ndarray(2,) in [-1, 1]
# rewards: dict {0: float, 1: float, 2: float}
# infos[i]["formation_error"]: float (에이전트 i의 목표 위치 오차)
```

**V-formation 목표 오프셋** (리더 위치 기준):
- Leader (i=0): (0, 0) → 리더의 formation error는 항상 0
- Follower1 (i=1): (-1.0, +0.7) → 뒤 왼쪽
- Follower2 (i=2): (-1.0, -0.7) → 뒤 오른쪽

**관측 벡터 구조** (dim=14):
```
[0:2]   자기 위치 (x, y)
[2:4]   자기 속도 (vx, vy)
[4:6]   formation 목표까지 상대 위치 (dx, dy)
[6:8]   이웃1 상대 위치 (dx, dy)
[8:10]  이웃2 상대 위치 (dx, dy)
[10:12] 이웃1 상대 속도 (dvx, dvy)
[12:14] 이웃2 상대 속도 (dvx, dvy)
```

---

## 8. Docker 실행 방법

**두 개의 서비스**가 있다: GPU 학습용 `swarm-grpo`, PDF/LaTeX 컴파일 전용 `latex`.

```bash
# ── 학습/실험 (GPU 서비스) ──
docker compose run --rm swarm-grpo bash                          # 컨테이너 진입
docker compose run --rm swarm-grpo python scripts/verify_env.py  # 단일 스크립트
docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0

# ── PDF 컴파일 (latex 서비스) — 논문/포스터 빌드는 반드시 이걸 사용 ──
docker compose build latex                                       # 최초 1회 이미지 빌드
docker compose run --rm latex bash scripts/compile_latex.sh docs/paper-en    # full paper
docker compose run --rm latex bash scripts/compile_latex.sh docs/poster-en   # poster
```

**⚠️ PDF 컴파일 방침 (확정)**: 호스트·`swarm-grpo` 이미지에는 TeX 툴체인이 없다. **모든 LaTeX/PDF
컴파일은 전용 `latex` 서비스(`Dockerfile.latex`, 이미지 `swarm-grpo-latex:latest`)로 한다.** 컴파일은
`scripts/compile_latex.sh <dir> [basename]`이 pdflatex→bibtex→pdflatex×2를 돌리고 페이지 수·undefined
ref·에러를 보고한다. `latex` 이미지는 texlive를 구워두므로 매번 재설치 불필요(과거처럼 ad-hoc apt 설치 금지).
texlive 패키지는 `kaia.cls` 요구사항(geometry/times/fix2col/caption/hyperref/graphicx 등)에 맞춰 고정.

**GPU**: NVIDIA RTX 6000 Ada × 4 (각 48GB), CUDA 12.4  
**Python**: 3.11 (pytorch 이미지 기본)  
**PyTorch**: 2.4.0+cu124

---

## 9. Phase 2, 3 완료 요약 (참고용)

`docs/m2grpo-formation-baseline-tasks.md` Phase 2 기준 구현 완료.

```
src/
├── algorithms/
│   ├── __init__.py
│   └── mappo.py          ← ✅ 완료 (Fix 4, 5 포함)
├── utils/
│   ├── __init__.py
│   ├── rollout.py        ← ✅ 완료
│   └── running_stats.py  ← ✅ 완료 (RunningMeanStd)
└── train_mappo.py        ← ✅ 완료
```

**확정 하이퍼파라미터**:
- Shared policy: MLP hidden=64, 2-layer, 직교 초기화
- Centralized value: 전체 에이전트 관측 concat → MLP, 직교 초기화
- GAE λ=0.95, γ=0.99, clip ε=0.2, actor lr=1e-3, critic lr=3e-3
- n_epochs=4 (actor), n_critic_epochs=30 (critic)
- reward_scale=0.1, entropy_coeff=0.0, log_std 초기값=-0.5

**통과 기준**: 500 episodes 내 formation error 50% 이상 감소. → ✅ 3/3 seeds PASS

**Phase 3 완료 (M²GRPO)**:

```
src/
├── algorithms/
│   └── m2grpo.py         ← ✅ 완료 (compute_episode_returns, compute_magrpo_advantages, M2GRPO)
├── utils/
│   └── parallel_envs.py  ← ✅ 완료 (collect_parallel_rollouts)
└── train_m2grpo.py       ← ✅ 완료
tests/
└── test_m2grpo.py        ← ✅ 완료 (16/16 PASS)
```

**확정 하이퍼파라미터**:
- G=10 병렬 환경, T=100, γ=0.99, clip ε=0.2, lr=1e-3, K=4 inner epochs
- SharedActor 재사용 (MAPPO와 동일, critic 없음)
- episode-level advantage: axis=0 열 방향 z-score 정규화

**통과 기준**: 1000 episodes 내 formation error 50% 이상 감소. → ✅ 3/3 seeds PASS

**핵심 발견**: 동일 env_steps 예산에서 M²GRPO가 MAPPO보다 sample-inefficient.
→ episode-level sparse credit이 원인. NRPO step-level advantage의 동기 실험 확인.

---

## 10. 참고 문서 우선순위

1. `docs/m2grpo-formation-baseline-tasks.md` — **구현 체크리스트** (가장 자주 참고)
2. `docs/nrpo-research-proposal.md` — 8주 계획 + NRPO 수식
3. `docs/quick_review/m2grpo-paper-deep-dive.md` — M²GRPO Algorithm 1, 하이퍼파라미터

---

## 11. 주의사항 / 알려진 이슈

- **Docker bridge 서브넷 고갈**: `docker-compose.yml`의 `network_mode: host`로 해결됨. 변경 시 주의.
- **리더(i=0)의 formation error**: 항상 0 (오프셋이 (0,0)이므로 의도된 동작). 리더 보상은 전진(λ₃·vx) + 충돌 페널티만.
- **관측 정규화**: 현재 미적용. reward NaN 발생 시 `RunningMeanStd` wrapper 추가.
- **pycache 파일**: 컨테이너가 Python 3.11을 쓰므로 `cpython-311.pyc` 생성. `.gitignore`에 추가 필요.

---

## 12. 논문 작성 하네스 (Paper Workshop)

> 이 프로젝트에는 연구 주제 탐구부터 논문 완성까지 자동화하는 하네스가 설치되어 있다 — `.claude/agents/` (7) + `.claude/skills/` (8). NRPO 논문 작성(위 Option C)에 활용한다.

**목표:** 주제 탐구 → 선행 조사 → 갭 분석 → 가설 수립 → 실험 설계 → 실험 코드 구현·실행 → 집필 → 심층 리뷰 → 개정까지, 출판 가능한 논문을 6인 에이전트 팀으로 완성한다. (한국어 초안 → 영어 최종)

**트리거:** 논문 작성·연구 진행 관련 요청("논문 쓰자", "주제 정하자", "선행 조사", "갭 분석", "실험 설계", "실험 코드 구현", "초안 써줘", "리뷰해줘") 및 후속/부분 재실행 요청("다시", "수정", "보완", "리뷰 반영")이 오면 `paper-workshop` 스킬을 사용하라. 단순 질문(개념 설명 등)은 직접 응답 가능.

**개별 단계 직접 호출:** 전체 파이프라인 없이 한 단계만 필요하면 해당 스킬을 직접 사용 — `paper-topic-research`(주제·갭·가설), `literature-survey`(선행 조사), `experiment-design`(실험 설계), `experiment-implementation`(실험 코드 구현·실행), `academic-writing`(집필), `paper-deep-review`(리뷰).

**변경 이력:**

| 날짜 | 변경 내용 | 대상 | 사유 |
|------|----------|------|------|
| 2026-06-11 | 초기 구성 (에이전트 5 + 스킬 6) | 전체 | 논문 작성 전 과정 자동화 |
| 2026-06-11 | experiment-engineer 에이전트 + experiment-implementation 스킬 추가, 오케스트레이터 Phase 3.5(실험 구현) 삽입 | agents/experiment-engineer.md, skills/experiment-implementation, skills/paper-workshop, agents/experiment-architect.md | 실험 설계와 결과 정리 사이 "코드 구현·실행" 슬롯 부재 |
| 2026-06-11 | 하네스를 swarm-grpo에 설치, 기존 프로젝트 CLAUDE.md(NRPO 컨텍스트)와 병합 | swarm-grpo/CLAUDE.md | research-papers 하네스를 NRPO 논문 작성에 재사용 |
| 2026-06-16 | research-director 에이전트 + research-direction 스킬 추가, 오케스트레이터에 전략 체크포인트(Phase 2.5 방향 검토·Phase 4.5 go/no-go) + 단독 방향검토 분기 삽입, "5인/6인"→"7인" drift 정정 | agents/research-director.md, skills/research-direction, skills/paper-workshop | 역량 갭 #8 "전체 연구 방향 검토·디렉팅"(PI) 전담 부재 |
| 2026-06-22 | §4 "향후 작업(Future Work)" 표 신설 + Mamba backbone ablation 기록(MLP 고정 통제 방침·SD 불변 가설 포함) | CLAUDE.md §4, docs/research-proposal-v2.md §7.3·§9·changelog | baseline-tasks 방침(MLP 먼저, Mamba는 나중 ablation)을 추적되는 향후 작업으로 승격 |
