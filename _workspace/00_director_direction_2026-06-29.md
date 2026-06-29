# 00 · 연구 방향 재평가 (PI, 3차) — 적대적 전면 감사

> 작성 2026-06-29 · research-director · 앞선 2차(2026-06-18) 갱신 위에 **신규 실험(2026-06-26~29) 반영**.
> 톤: 냉철·공격적. 미화 금지. 핵심 질문 = **가장 정직하게 어떤 논문이 가능한가.**
> 신규 증거: `docs/{a1c1-results,trend-phase1-results,nrpo-rootcause-explained-ko,common-mode-fix-ideas,denom-swap-results}.md`,
> `results/{trend_phase1,a1c1}/`, `docs/paper-en/main.tex`(현 abstract).

---

## 0. 헤드라인 — "메커니즘 논문"의 토대마저 흔들렸다

2차(6-18)에서 이미 "NRPO가 M²GRPO를 이긴다"는 사망했고, 논문은 **"Signal Degradation(SD) 메커니즘 + 분석적 KL이 critic-free drift를 ~2배 완화"**로 후퇴해 살아남았다. 그게 마지막 방어선이었다.

**이번 세션(6-26~29)이 그 방어선의 두 기둥을 동시에 때렸다:**

1. **SD는 σ(분모)를 바꾸면 사라진다.** `denom-swap`: σ=neighbor(붕괴) → σ=global이면 drift 12.4→3.9pp. **즉 SD는 "수렴 근처 collapse하는 within-group std로 정규화하지 말라"는 정규화 함정**이지, 심오한 발견이 아니다. 분석적 KL이 "복원력"으로 SD를 완화한다는 논문의 핵심 셀링포인트는, **더 단순한 한 줄 수정(global σ)으로도 달성**된다 → KL의 *고유* 가치가 약해진다.
2. **KL의 순수 효과는 작다(+3.3).** A1C1 통제(`selfep_lv` KL=0.1=86.6 vs KL=0=83.3). 논문이 자랑한 "KL이 best 44.9→72.2, drift 20→10.7"은 **하필 가장 병적인 σ=neighbor 설정에서만** 그렇게 커 보인다. 정상 설정(self-baseline, global σ, lr 3e-4)에선 KL 없이도 83%.
3. **분자(이웃) 자체가 불필요·해롭다.** 귀인: raw Δ(이웃X) 87.5 · self+Δ 87.9 ≥ neighbor+Δ 85.0. step-level도 레버 아님(step−episode=−0.1). **논문의 주인공(NRPO=이웃-상대)은 self-baseline에 지배당하고, M²GRPO 대비 +15.5는 mundane 튜닝(lr·clip; M²GRPO ±14.8=under-tuned).**

→ **재해석:** 논문이 연구 대상으로 삼은 *방법(neighbor-relative)*은 (a) 아무도 써선 안 되고 (b) 그것의 "실패 모드(SD)"는 단순 정규화 함정이며 (c) "해결책(KL)"은 정상 설정에선 거의 불필요하고 더 단순한 대안이 있다. **연구 대상 전체가 자기-반증의 무게로 주저앉았다.**

---

## 1. 기여 감사 — 한 줄씩, 그리고 공격

| # | 주장(논문 현재) | 증거 | 적대적 공격 | 생존? |
|---|---|---|---|---|
| C1 | NRPO가 M²GRPO를 이긴다 | — | 2차에 이미 사망. 신규 실험으로 관 못질(grid 전 N, 귀인). | ☠️ 사망 |
| C2 | SD = group-relative 정규화의 일반 실패모드 | drift 10.7 vs 4.6–5.2 | "일반"인데 단일 과제·단일 방법서만 시연. denom-swap이 "그냥 나쁜 σ 선택"임을 폭로. 일반성 미입증. | 🟡 약함(정규화 함정 수준) |
| C3 | 분석적 KL이 SD를 완화(고유 기여) | best 44.9→72.2, drift 20→10.7 | 그 큰 효과는 병적 σ=neighbor서만. global σ가 더 싸게 동일 달성. 통제 시 KL 순효과 +3.3. | 🟡 약함(고유성 상실) |
| C4 | Laplacian 동치 $r-\mu=(L_{rw}r)$ + consensus 연결 | 증명 | **이게 유일하게 단단한 지적 자산.** 단 "Laplacian이 1을 null space로" 는 교과서. 신규성=GRPO-credit에 적용+common mode 제거 함의. 선행(COMA/difference-reward/PBRS) 점검 필요. | 🟢 비교적 단단(단 novelty 확인 요) |
| C5 (신규) | **이웃-상대(L_rw) credit은 common mode=협력 과제 목적을 구조적으로 제거 → cooperative formation서 원리적으로 실패** | rootcause 분석 + 귀인(self≫neighbor) | 가장 흥미로운 *음성* 결과. 하지만 (a) 단일 과제 (b) 건설적 대안 없음(복원하면 그냥 기존 self-baseline) (c) "negative-only" | 🟢 지적으로 최강, 그러나 음성 |

**가장 약한 고리 = 전부 단일 과제(V-formation), reward≈−eval지표(=credit이 trivial).** SD·KL·귀인·메커니즘 시연 *전부*가 이 하나의 쉬운 장난감 과제에 얹혀 있다. 어떤 선택적 venue 리뷰어도 "single toy task, reward=metric"으로 단칼에 벨 수 있다. **이것이 프로젝트의 단일 최대 취약점.**

---

## 2. 가장 정직한 답 — 어떤 논문이 가능한가

### 가능한 것 (정직)
**워크숍/하위 control-ML급 *음성·메커니즘* 단편**, 단 재프레이밍 필수:
> "Spatial-neighbor group-relative credit이 cooperative formation에서 *원리적으로* 실패하는 이유: common/differential mode(=Laplacian null-space) 분해. 이웃-상대 advantage는 과제 목적이 실린 common mode를 제거하고 등수(differential)만 남겨 credit이 transient서 역방향·consensus서 소멸(SD)한다. 광범위 귀인(neighbor vs self vs raw-Δ vs step/episode vs KL)으로 *advantage 공식이 아니라 baseline의 common-mode 보존 여부*가 결정적임을 보인다."
- 주인공을 "NRPO(방법)"에서 "**메커니즘(C5)**"으로 교체. SD·KL은 보조 증거로 강등. 귀인 표를 honest scope로 전면 배치.
- 이게 현 자산으로 *정직하게* 도달 가능한 **최대치**. 그리고 솔직히 **워크숍/단편 천장**이다.

### 불가능한 것 (정직)
- "NRPO/neighbor가 MARL credit을 개선/이긴다" — ☠️.
- "분석적 KL이 critic-free RL의 핵심 해결책" — global σ가 더 싸게 함 → 고유성 부족, 메인 클레임 불가.
- 메인 ML 학회(NeurIPS/ICML/ICLR main track) 어느 프레임으로도 — 단일 장난감 과제 + 음성 + 지배당한 방법.

### 천장을 올리는 *유일한* 길 (고위험·고수익)
**differential-mode 지배 과제(외란/바람 속 formation)에서 neighbor-relative가 실제로 *이기면*** → 음성이 **이중 해리(double dissociation) 양성**으로 전환: "common-mode 과제선 지고, differential-mode 과제선 이긴다 + 왜인지 증명." 이게 유일하게 "positive + 메커니즘" 논문이 되는 경로.
- 위험: 이웃이 *모든 검증된 곳에서* 죽었다 → 외란서도 질 수 있음(나쁜 돈 쫓기). 그리고 새 3D/외란 env = 큰 엔지니어링.
- 위험우선: **2D V-formation에 공통 외란 항만 얹어** neighbor vs self를 *싸게* 먼저 친다(며칠). 이기면 그때 큰 env 투자.

---

## 3. 다음 수 우선순위

| 후보 | 임팩트(검증된 기여↑) | 비용 | 위험 | 판정 |
|------|------|------|------|------|
| **외란 cheap-test** (2D+공통외란, neighbor vs self, 3seed) | **높음** — 유일한 양성 전환 경로. 이기면 음성→positive 이중해리 | 낮음(며칠, 기존 env+force항) | 중(이웃 전적 부진) | **進行 1순위** |
| **선행조사** (common-mode 제거 / difference-reward / PBRS / consensus-RL서 C4·C5가 기존인가) | 높음 — novelty 생사 결정 | 낮음(반나절) | 낮음 | **進行 1순위(병행)** |
| **음성/메커니즘 워크숍 논문 집필**(재프레이밍) | 중 — 정직한 천장 산출물 | 중 | 낮음 | 보류(외란 결과·선행 후 결정) |
| 2nd 일반 과제(외란 아님, 일반성용) | 중 — single-task 구멍 메움 | 중 | 낮음 | 보류(워크숍 가면 필요) |
| M²GRPO 공정 재튜닝(lr 3e-4) capstone | 낮음 — "튜닝 아티팩트" 확정뿐(음성 강화) | 낮음 | 낮음 | 선택(집필 시 1run) |
| 통계 보강(20seed) | **낮음** — 죽은 주장에 정밀도 부여 무의미 | 큼 | — | **중단** |
| hybrid(A2)·N=1000 확장 | 낮음 — 이미 기각된 분자 방향 | 큼 | 높음 | **중단** |

---

## 4. 디렉티브 + go/no-go

**프로젝트 판정: No-go(현 양성 프레임) / Conditional-Pivot.**
- **현 논문을 "방법 기여"로 투고: No-go.** 자산이 음성·단일과제·지배당한 방법.
- **다음 2주는 "양성 전환이 가능한가"를 싸게 판정하는 데 쓴다:**
  1. (experiment-engineer) **외란 cheap-test**: 2D V-formation에 공간상관 공통 외란(드리프트 force) 추가 → neighbor(σ=global) vs self-baseline vs M²GRPO, 3 seed, matched final%. **성공기준: neighbor가 self/M²GRPO를 *의미 있게* 초과.** 안 되면 외란 경로도 kill.
  2. (literature-surveyor) **선행조사**: "Laplacian/consensus가 common mode 제거", difference-rewards/COMA/WLU, potential-based shaping, GRPO-for-MARL credit. **C4·C5가 이미 알려졌는지.** novelty가 죽으면 워크숍 논문도 위태.
- **그 후 분기:**
  - 외란 양성 + novelty 생존 → **positive 이중해리 논문**(experiment-design→academic-writing). 진짜 기여.
  - 외란 음성 BUT novelty 생존 → **음성/메커니즘 워크숍 단편**(재프레이밍, 외란 음성도 "어디서도 안 이김"의 증거로 편입) + 2nd 과제로 일반성.
  - novelty 사망(선행에 다 있음) → **No-go/Stop.** 학습 banked, 정직하게 종료.

---

## 5. 리스크·대안(Plan B/C)

- **R1 (가장 큼)**: 단일 과제 의존. 외란이든 일반과제든 **2번째 과제 없이는** 어떤 주장도 "V-formation 한정"이다. → 어떤 양성/음성 논문도 ≥2 과제 필수.
- **R2**: 외란 cheap-test도 neighbor가 질 위험 — 그러면 이웃 아이디어는 *모든 곳*에서 죽음. 그건 깔끔한 종료 신호(나쁜 돈 그만).
- **R3**: novelty 선점. C5(common-mode 제거)가 difference-reward/COMA에 사실상 포함이면 기여 등급 "약함"으로 추락 → 집필 전 반드시 확인.
- **Plan B (음성 워크숍)**: positive 실패 시. 정직한 천장. ~2 과제 + 재프레이밍.
- **Plan C (Stop)**: novelty까지 죽으면. 누적 자산은 *방법론 교훈*(risk-first cheap-kill, matched footing, 귀인의 위력)으로 내부 banked. 미화하지 말고 접는다.

---

## 한 줄 결론
**현 데이터로 정직하게 가능한 최대치는 "워크숍급 음성·메커니즘 단편"이고, 그조차 단일 과제·novelty 미확인이라 불안정하다. 진짜 양성 논문의 유일한 문은 "외란(differential-mode) 과제서 neighbor가 실제로 이기는가"이며, 그걸 *싸게 먼저* 쳐야 한다(+선행조사 병행). 둘 다 실패면 정직하게 종료한다. 죽은 주장에 통계·확장 자원 투입은 금지.**
