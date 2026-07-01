# 02 · 선행조사 — NRPO 핵심 자산(C4/C5/SD/Δ) 적대적 novelty 검증

> 작성 2026-06-29 · literature-surveyor · 의뢰: `00_director_direction_2026-06-29.md` §4 디렉티브 2 (novelty 생사 판정).
> 방식: 6개 선행영역 4-way fan-out(difference-reward·COMA / PBRS·consensus-Laplacian / GRPO-collapse·PopArt / value-decomposition·common-mode). **arXiv/DOI로 resolve 확인된 것만 인용.** 미검증 ID는 명시.
> 톤: 적대적 — "이미 있다"를 먼저 찾으러 감.

---

## 0. 한 줄 결론 (생사 판정)

- **C4(Laplacian 동치)** = 정리(theorem)로는 **사실상 신규성 없음**. `r_i − mean_{j∈N(i)} r_j = (L_rw r)_i` 는 `L_rw=D⁻¹L` 정의에 의한 **한 줄짜리 교과서 항등식**(Olfati-Saber 2004, Ren-Beard 2005). 논문에 "동치 정리"로 내세우면 TAC-literate 리뷰어가 padding으로 벤다. → **해석/진단(interpretation)으로 강등 필수.**
- **C5(common-mode 제거 = 협력목적 구조적 blind + 외란 따름정리)** = **어떤 단일 선행에도 그대로 진술돼 있지 않음**(두 C5-전담 에이전트가 독립적으로 동일 결론). 단 두 빌딩블록 — (a) difference-reward *factoredness*(Wolpert & Tumer) "잘못된 baseline은 협력목적과 misalign", (b) consensus null-space folklore "L이 all-ones 공통모드를 죽인다" — 은 **각각 기존**. → **신규성 = 두 블록의 합성 + RL-credit 진단 + 외란 따름정리.** 정직하게 scope하면 **논문급으로 생존(부분 신규)**, 단 difference-reward/consensus 커뮤니티 리뷰어에겐 "folklore 재조합" 공격 리스크 **중(medium)**. **외란 따름정리는 어디서도 못 찾음 = 가장 신선한 조각.**
- **SD(Signal Degradation)** = 핵심 *메커니즘*("작은 std로 나누면 미세 노이즈가 O(1)로 증폭")은 **이미 명시적으로 존재**(DARLING 2509.02534 §6.3). → 메커니즘 자체를 발견으로 주장 금지. 신규 잔여 = (수렴-구동) *시간적 late-training drift* + multi-agent step-level 사례 + KL ~2× 완화.
- **Δ = PBRS(정책 불변 shaping)** = ⚠️ **Ng 1999가 커버 안 함.** 에이전트-간(spatial) 차이는 상태/시간 potential 차이가 아니다(γ·Φ(s′)−Φ(s) 형태 아님). **정책 불변 보장이 그냥 transfer 안 됨** → 별도 증명 없으면 주장 철회/약화. **가장 위험한 claim.**

**종합:** 정직하게 살아있는 논문급 자산은 **C5(합성 진단 + 외란 따름정리)** 하나. C4는 그 진단의 *수학적 도구*(기여 아님). SD·Δ는 보조이며 각각 선점/미증명 리스크가 있어 메인 셀링포인트로 못 씀.

---

## 1. 자산별 판정 표

| 자산 | 가장 가까운 선행 | 겹침 정도 | 근거 (저자·연도·ID, **resolve 확인**) | 우리 신규성 잔여 |
|---|---|---|---|---|
| **C4** Laplacian 동치 `r−μ=(L_rw r)` | Olfati-Saber & Murray 2004; Ren & Beard 2005 (consensus local residual = Lx) | **완전(정리로서)** — 정의에 의한 표준 항등식 | DOI **10.1109/TAC.2004.834113**; DOI **10.1109/TAC.2005.846556** | 항등식 자체는 0. *남는 것:* L을 **상태가 아닌 보상 벡터**에 적용해 credit blindness를 *진단*한 RL 해석(약하지만 미발견) |
| C4 (다른 Laplacian-RL과 혼동 방어) | Machado 2017 proto-value/options; Wu-Tucker-Nachum 2018; Mahadevan 2007 | **직교** | arXiv **1703.00956**; arXiv **1810.04586** | 이들은 *상태-전이 그래프*의 Laplacian *고유벡터*(표현학습). 우리는 *에이전트 그래프* Laplacian *연산자*를 보상에 적용 → 깔끔히 구별 가능 |
| **C5** common-mode 제거 = 협력목적 blind | **Wolpert & Tumer 2000 (factoredness/WLU)** | **부분(가장 큰 위협)** | arXiv **cs/9908014** (verified) | factoredness는 "잘못된 baseline=misalign"의 *정성적* 원리 + counterfactual *해법*. **neighbor-MEAN을 나쁜 baseline으로 분석한 진술 없음**; common/differential 선형대수 분해 없음 |
| C5 (구성적 반대극) | COMA (Foerster 2018) | **부분/직교** | arXiv **1705.08926** (verified) | COMA baseline은 *자기 행동* marginalize(unbiased, 협력신호 보존). neighbor-mean은 *타 에이전트 보상* 차감 — 반대 연산. common-mode 진술 없음 |
| C5 (정책 bias 인식) | Castellini et al. 2020 (Dr.Reinforce); Li, Xie, Lu 2022 (Difference Advantage Estimation, ICML) | **부분** | arXiv **2012.11258** (verified); **PMLR v162** (arXiv ID 미검증→PMLR 인용) | Li2022: "credit-assignment shaping → policy bias 트레이드오프" 인식 = C5의 'misalignment' 절반과 가장 가까움. 단 common-mode/null-space 메커니즘 없음 |
| C5 (수학 기반: null-space) | consensus 제어 folklore (L의 null space = all-ones = agreement/common mode) | **부분(folklore)** | arXiv **1911.06398**, **1808.03022**; Olfati-Saber 류 | `L1=0`, 공통모드 differential 좌표서 unobservable = 표준 제어이론. *남는 것:* 상태→**보상/advantage**로의 이전 해석 |
| C5 **외란 따름정리** (common-mode가 외란이면 neighbor-relative가 유리) | — (검색 무수확) | **없음** | — | **미발견 = 신규.** double-dissociation(common-mode 과제선 패, differential-mode 과제선 승) 진술 없음 |
| **SD** noise 증폭 (작은 std → O(1)) | **DARLING (Li et al. 2025) §6.3**; Wang-Zhang-Gao 2025 (value est.) | **부분(메커니즘 완전 겹침)** | arXiv **2509.02534** (verified); arXiv **2505.19247** (제목/저자 verified, 본문 인용 재확인 필요) | DARLING: "작은 차이가 order-1로 magnify" = 우리 증폭 주장 그대로. 단 *cross-prompt difficulty-weighting* 프레임(LLM, dense reward). 우리: *수렴-구동 late-training drift* + multi-agent step-level + KL 완화 → 잔여 신규 |
| SD (반대 실패모드: 0분산→소실) | Dr.GRPO (Liu et al. 2025); Advantage Collapse (2026) | **직교/반대** | arXiv **2503.20783** (verified); arXiv **2605.21125** (listing verified) | 이들은 0-variance group → advantage=0 → **gradient 소실**. 우리는 **noise 증폭→drift**. 정반대 — foil로 명시 인용해 구별하면 우리 프레임 선명 |
| SD (정규화 anchor) | PopArt (van Hasselt 2016) | **직교** | arXiv **1602.07714** (verified) | scale 불변 목적, std→0 증폭/ drift 논의 없음. 유추 anchor로만 |
| GRPO 정의 | DeepSeekMath; DeepSeek-R1 | 직교 | arXiv **2402.03300**; **2501.12948** (canonical) | z-score advantage 정의처. SD 진술 없음 |
| **Δ = PBRS** 정책불변 shaping | **Ng, Harada, Russell 1999** | ⚠️ **부분이나 보장 transfer 안 됨** | ACM DL **10.5555/645528.657613** | PBRS = 상태에 대한 시간차 potential(γΦ(s′)−Φ(s)). 우리 Δ=동시각 에이전트-간 차이 → **PBRS 인스턴스 아님.** 정책불변 별도 증명 필요. (Wiewiora 2003 arXiv **1106.5267**; Devlin-Kudenko 2012 ACM **10.5555/2343576.2343638**) |

---

## 2. 보조 직교 선행 (위협 아님, 완전성 위해 인용)

| 논문 | ID (verified) | 왜 직교 |
|---|---|---|
| VDN (Sunehag 2017) | 1706.05296 | joint value를 **합산** 분해 — 공통목적 *보존*. mean 차감 없음(반대 연산) |
| QMIX (Rashid 2018) | 1803.11485 | monotonic mixing(IGM 보존). 공통 보상항 제거 안 함 |
| SHAQ (Wang 2021) | 2105.15013 | Shapley efficiency = credit 합 = global value(공통목적 보존) |
| Shapley Counterfactual Credits (Li 2021) | 2106.00285 | marginal contribution, global 신호 보존 |
| Mean-Field MARL (Yang 2018) | 1802.05438 | neighbor *행동* 평균(상호작용 근사), 보상 mean-baseline 아님 |
| Zhang-Yang-Başar networked MARL (2018) | 1802.08757 | consensus를 *critic 파라미터*에 적용(추정 합의=together). 우리는 *보상*에 L 적용(differential=apart) — 의도 정반대, 명시 구별 필요 |
| "Your Group-Relative Advantage Is Biased" (2026) | 2601.08521 | 제목은 위협적이나 GRPO bias=prompt difficulty(single-agent LLM). common-mode 무관 |
| Action-dependent baselines (Wu 2018) | 1803.07246 | action-독립 baseline은 unbias. neighbor-mean도 자기행동 독립이라 unbiased지만 *바로 그 항이 공통모드를 벗긴다* — 우리 논지 지지하나 진술은 없음 |
| 그래프 기반 credit (Explicit Credit/Dependence Graphs) | 2601.21523 (format verified) | 그래프 구조로 credit 보간하나 "neighbor-mean advantage=L_rw r" 항등식 진술 없음 |

> ⚠️ **본문 미확인(abstract/listing 기반)**: 2505.19247(본문 추출 불가, 인용 전 재확인), 2605.21125·2602.05548·2601.21523(arXiv listing format만 확인). Li 2022 ICML은 **arXiv ID 미검증 → PMLR v162 proceedings로 인용**.

---

## 3. 계보 / 포지셔닝 맵

```
[difference-reward 계보]                  [consensus 제어 계보]
Wolpert&Tumer 2000 (factoredness/WLU)     Olfati-Saber&Murray 2004 (Lx=local residual)
  └ Agogino&Tumer (difference rewards)       └ Ren&Beard 2005 (1∈null L iff spanning tree)
     └ COMA 2018 (counterfactual baseline)      └ null-space folklore (공통모드 unobservable)
        └ Castellini 2020 / Li 2022 (bias 인식)        1808.03022 / 1911.06398
              \                                      /
               \  "잘못된 baseline → misalign"    "L이 all-ones 공통모드 죽임"
                \      (정성적, self-counterfactual 처방)  /  (상태에 적용)
                 ▼                                  ▼
            ★ C5 = 두 계보의 합성: neighbor-MEAN(=GRPO식 zero-row-sum) advantage가
              팀보상을 differential 부분공간에 사영 → 공통모드(=협력목적)에 구조적 blind.
              + 외란 따름정리(미발견). + RL-credit 해석(C4).

[GRPO/정규화 계보]  DeepSeekMath 2024 → Dr.GRPO 2503.20783(0분산→소실) / DARLING 2509.02534(작은std→증폭)
   → SD는 DARLING 메커니즘의 'late-training 수렴-구동 + step-level + KL완화' 사례
```

---

## 4. 미해결 한계 = 우리 신규성 잔여 (strategist 입력)

1. **C5 합성 진술 부재** — 어떤 선행도 "group-relative(zero-row-sum) advantage가 팀보상의 common mode(=협력목적)에 구조적으로 blind"를 명시하지 않음. factoredness는 *해법*만, consensus는 *상태*에만, GRPO-bias는 *prompt difficulty*만. → **합성 + 명시적 정리화가 우리 몫.**
2. **외란 따름정리 완전 미발견** — common-mode가 제어불가 외란일 때 differential-mode 사영이 *유리*로 뒤집힌다는 double-dissociation 예측을 진술/검증한 선행 0건. → **가장 신선. 단 검증(외란 cheap-test) 필요 — 미검증이면 conjecture로만.**
3. **SD 시간적 프레임** — "정규화기 std가 *정책 수렴 때문에* 줄어 late-training drift" 인과 진술 미발견(기존은 cross-prompt/early-training/0분산-소실). → 좁은 신규 잔여.
4. **KL ~2× drift 완화** — group-relative late-drift에 대한 analytic-KL 완화 정량 진술 미발견(단 director 2차 감사: global-σ가 더 싸게 동일 달성 → *고유성* 자체가 내부적으로 약함. 선행과 별개로 주의).

---

## 5. 정직하게 포지셔닝 가능한 기여 문장 (제안)

1. **(C5 메인)** "우리는 difference-reward factoredness(Wolpert & Tumer, 2000)와 consensus 제어(Olfati-Saber & Murray, 2004)가 *암시하되 명시한 적 없는* 성질을 group-relative(GRPO식/neighbor-mean) advantage에 대해 명시화·정리화한다: zero-row-sum advantage 연산자는 팀보상 벡터를 differential(비공통) 부분공간에 사영하여, 정책 gradient를 common-mode 협력목적에 대해 구조적으로 blind하게 만든다."

2. **(C5 따름정리 — 가장 신선)** "따름정리로, 우리는 regime 역전을 예측·검증한다: common mode가 과제 목적이 아니라 *제어 불가 외란*일 때, 동일한 differential-mode 사영이 오히려 유리해진다. group-relative credit에 대한 common-mode/differential-mode 지배 과제 간 이 double-dissociation은 선행에 진술된 바 없다." *(주의: 외란 실험 양성일 때만 'verified', 아니면 conjecture로.)*

3. **(C4 — 기여 아닌 도구)** "이 진단을 가능케 하는 항등식 `r_i − mean_{j∈N(i)} r_j = (L_rw r)_i` 자체는 표준 그래프-Laplacian 정의의 직접 귀결이며(우리 기여 아님), 우리는 이를 *상태 합의*가 아닌 *보상-credit*에 적용한 해석으로만 사용한다."

4. **(SD — 선점 인정)** "정규화기 std→0 시 noise가 O(1)로 증폭된다는 메커니즘은 LLM-RL에서 이미 관측됐다(DARLING, 2025). 우리 기여는 이를 *수렴-구동 late-training drift*로, multi-agent step-level 사례에서 특성화하고 0분산→gradient-소실(Dr.GRPO)과 구별하는 것이다."

---

## 6. 적대적 리뷰 대비 — 반드시 선제 인용·구별할 논문

- **must-cite + 구별**: Wolpert & Tumer cs/9908014, COMA 1705.08926, Castellini 2012.11258, Li 2022(PMLR v162) — "우리는 이들이 engineering으로 우회한 실패모드를 *진단*한다."
- **must-cite + 구별**: Olfati-Saber 2004 / Ren-Beard 2005 — "동치는 표준 항등식(기여 아님), 우리는 RL-credit 해석만."
- **must-cite + 구별(foil)**: DARLING 2509.02534, Dr.GRPO 2503.20783 — "증폭 메커니즘은 기존, 소실(opposite)과 구별."
- **must-cite + 방어**: Machado 1703.00956 — "Laplacian-RL은 상태그래프 spectrum, 우리는 에이전트그래프 operator-on-reward."
- **위험 claim 철회/증명**: Δ=PBRS 정책불변 주장은 Ng 1999로 커버 불가 → 자체 증명하거나 삭제.
</content>
</invoke>
