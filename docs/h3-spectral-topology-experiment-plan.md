# H3 Spectral 검증 실험 계획서 (Track 2) — 고정 N, Topology 변화

> **작성일**: 2026-06-11
> **가설 (research proposal §200)**: **H3** — NRPO는 이웃 그래프의 spectral connectivity (Fiedler value $\lambda_2$)와 학습 속도가 양의 상관을 가진다.
> **목적**: $\lambda_2$를 **team size N · 이웃 수(std 안정성) · task 난이도**에서 **분리**하여 H3를 falsifiable하게 시험한다. Option A(N-scaling)가 원리적으로 못 하는 검증을 담당한다.
> **선행**: `docs/option-a-n7-experiment-plan.md` §2.2 (왜 N-scaling으로는 불가능한가)

---

## 1. 왜 이 실험은 "깨끗한" spectral 검증인가 (코드 근거)

`src/` 구조가 우연히 이상적이다:

| 요소 | graph_type에 의존? | 근거 |
|------|-------------------|------|
| 환경 관측 obs | ❌ **항상 all-to-all 고정** | `v_formation_env.py:251` — `neighbors = [j for j in range(N) if j != i]`. 환경은 `graph_type`을 모름 |
| 정책/환경/task | ❌ 무관 | obs_dim·dynamics·reward 모두 N에만 의존 |
| **advantage 연산자** | ✅ **여기만 의존** | `neighbor_graph` → `compute_nrpo_advantages`로만 흐름 (`nrpo.py:81`). $r^i - \mu^{\mathcal N(i)} = (L_{rw}r)_i$ |

→ **고정 N에서 `graph_type`만 바꾸면, 변하는 것은 credit-assignment 연산자 $L_{rw}$(따라서 $\lambda_2$)뿐**이고 obs·정책·task는 byte-identical. 에이전트는 여전히 모두를 *관측*하지만, advantage는 그래프 이웃만 비교한다. **연결성 효과의 깨끗한 분리가 코드 수정 없이 성립** (그래프 생성 함수만 확장).

---

## 2. 남은 단 하나의 교란변수 — degree, 그리고 이를 죽이는 설계

Topology를 바꾸면 $\lambda_2$와 함께 **degree(이웃 수)**도 보통 같이 변한다. 이웃 수는 §Option A의 **std-stability 메커니즘**의 원인이므로, 이것이 H3의 가장 강력한 대안 가설이다.

> **핵심 질문**: 학습이 좋아지는 게 (A) λ₂(연결성/credit 혼합) 때문인가, (B) 이웃 수↑로 $\sigma^{\mathcal N(i)}$가 안정돼서인가?

이를 가르려면 **degree를 고정한 채 λ₂만 다른** 두 그래프가 필요하다.

### 2.1 왜 N=8인가 (N=7로는 불가능)

N=7은 소수라 degree-4 circulant $C_7(1,2),\,C_7(1,3),\,C_7(2,3)$가 **모두 동형**(unit group이 distance를 순환) → 같은 λ₂. 분리 불가.

**N=8**에서는 degree-4 circulant이 두 동형류로 갈린다: $C_8(1,2) \not\cong C_8(1,3)$ → **같은 degree=4, 다른 λ₂**. 이 쌍이 실험의 결정타다.

### 2.2 Topology 세트 (모두 고정 N=8, min-degree ≥ 2)

> degree-1 노드(star의 잎, path의 끝)는 이웃 1명 → $\sigma$가 단일값 위 std로 **퇴화**(비-spectral 실패) → 제외.

| Topology | degree | $\lambda_2(L)$ (조합) | $\lambda_2(L_{rw})=\lambda_2(L)/d$ (정규화·NRPO 실제) | 역할 |
|----------|--------|----------------------|------------------------------------------------------|------|
| ring $C_8$ | 2 | $2-\sqrt2 \approx 0.586$ | $0.293$ | Tier A 저연결 끝점 |
| **$C_8(1,2)$** | **4** | $\approx 2.586$ | $0.646$ | **Tier B 쌍 (저 λ₂)** |
| **$C_8(1,3)$** | **4** | $4.0$ | $1.0$ | **Tier B 쌍 (고 λ₂)** |
| full $K_8$ | 7 | $8.0$ | $1.143$ | Tier A 고연결 끝점 |

**중요**: degree-4 쌍 $C_8(1,2)$ vs $C_8(1,3)$은 조합 $L$ 기준(2.59 vs 4.0)으로도, 정규화 $L_{rw}$ 기준(0.646 vs 1.0)으로도 **같은 방향으로 λ₂가 다르다**. → §Option A에서 제기한 "L vs L_rw 정규화 모호성"이 이 쌍에서는 **결론을 바꾸지 않는다** (양쪽 다 C(1,3) > C(1,2)). 견고함.

---

## 3. 실험 설계 (2-tier)

### Tier A — λ₂ wide-range 단조성 (degree 함께 변함, 1차 관찰)

- Topology: ring → $C_8(1,2)$ → $C_8(1,3)$ → full (λ₂ 단조 증가)
- 측정: λ₂ vs 학습속도/best의 **Spearman 순위상관**
- 한계: degree 동반 변동 → 단독으론 H3 입증 불가. Tier B의 맥락 제공용.

### Tier B — degree 고정, λ₂만 변화 (**결정적 검증**)

- Topology: $C_8(1,2)$ vs $C_8(1,3)$ — **둘 다 degree 4** (이웃 수=std 표본 수=4로 동일)
- seed로 paired 비교 (동일 seed → 동일 init/난이도, 그래프만 차이)
- **판정 논리**:
  - $C_8(1,3)$(고 λ₂)이 유의하게 빠르거나 우수 → **H3 지지** (이웃 수 동일하므로 std-stability로 설명 불가, 순수 연결성 효과)
  - 차이 없음 → **H3 반증 / std-stability가 진짜 원인** (Option A 곡선은 이웃 수 효과였다는 결론 강화)

---

## 4. 코드 변경 명세 (TDD)

### 4.1 `src/algorithms/nrpo.py` — `make_neighbor_graph` 확장 (backward compatible)

현재 `'full'`만 지원(`nrpo.py:49` raise). 확장:

```python
def make_neighbor_graph(n_agents, graph_type="full"):
    # 'full'                       → 기존 동작 유지
    # 'ring'                       → circulant offsets {1}  (=C_N(1))
    # 'circulant:1,2' / ':1,3' ... → 파싱한 offset 집합으로 ±연결
    # (star/line은 degree-1 퇴화로 미지원 — 명시적 에러 권장)
```

- 무방향: `A[i,j]=A[j,i]=1` for `j=(i±off) mod N`
- 대칭, 대각=0 보장

### 4.2 `src/algorithms/nrpo.py` — `fiedler_value(adjacency)` 헬퍼 신규

- 조합 $L=D-A$와 정규화 $L_{rw}$ 양쪽 $\lambda_2$ 반환 (로그·표 기록용)
- `numpy.linalg.eigvalsh` 사용, 두 번째 최소 고유값

### 4.3 `src/train_nrpo.py` — 인자 확장

- 기존 `--graph_type`에 새 값 허용 (`ring`, `circulant:1,2` 등)
- 학습 시작 로그·`experiment.md`에 `λ₂(L)`, `λ₂(L_rw)`, degree 자동 기록

### 4.4 TDD 작업 목록

| ID | 테스트 | 통과 기준 |
|----|--------|----------|
| T2.1 | `make_neighbor_graph` 대칭·대각0·degree 정확 | ring→deg2, C(1,2)/C(1,3)→deg4, full→deg N−1 |
| T2.2 | 연결성(connected) | 각 그래프 라플라시안 λ₂ > 0 |
| T2.3 | `fiedler_value` 해석값 일치 | ring $C_8$=0.586, $K_8$=8.0, $C_8(1,3)$=4.0 (±1e-4) |
| T2.4 | $C_8(1,2)\not\cong C_8(1,3)$ 확인 | λ₂가 2.586 vs 4.0로 다름 |
| T2.5 | `compute_nrpo_advantages`가 새 그래프로 동작 | shape·NaN 없음, 기존 16 테스트 회귀 통과 |

> CLAUDE.md 규칙(TDD): 테스트 먼저 작성 → 실패 확인 → 구현 → 통과.

---

## 5. 실행 매트릭스 및 명령

- **고정**: N=8, KL=0.1, lr=3e-4, lr_decay=1.0, adv_clip=5.0, G=10, `n_episodes=1500` (N=8 난이도 ↑ 대비; 첫 run에서 수렴 확인 후 조정)
- **seeds**: 0–4 (**5 seeds** — 상관/paired 검정 통계력 확보)
- **조건**: 4 topology × 5 seed = **20 runs** (~40–60분/run → 순차 ~15–20h, 분할 실행 권장)

```bash
RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)
for GT in full "circulant:1,3" "circulant:1,2" ring; do
  docker compose run --rm swarm-grpo bash -c "
    for seed in 0 1 2 3 4; do
      python src/train_nrpo.py --seed \$seed --n_agents 8 \
        --graph_type '$GT' --kl_coeff 0.1 --lr_decay 1.0 \
        --n_episodes 1500 \
        --run_id ${RUN_ID}_\$(echo '$GT' | tr ':,' '__') \
        --note 'Track2 H3: N=8 topology=$GT';
    done"
done
```

> Tier B만 먼저 빠르게 보려면 `circulant:1,2`·`circulant:1,3` 두 조건만 실행 (10 runs).

---

## 6. 측정 지표 및 분석

| 지표 | 정의 | H3에서의 의미 |
|------|------|--------------|
| **수렴 속도** (1차) | 50% 감소 최초 도달 episode | H3의 직접 종속변수 (낮을수록 빠름) |
| 학습 곡선 AUC | eval 곡선 면적 | 속도+안정 통합 (노이즈에 강함) |
| best 감소율 | 최종 성능 | 보조 |
| 드리프트 best−final | 안정성 | 보조 |

**분석**:
1. **Tier A**: (λ₂, 수렴속도) **Spearman 순위상관** — 4점 단조성 1차 확인.
2. **Tier B (결정)**: $C_8(1,2)$ vs $C_8(1,3)$ seed-paired 차이 → **Wilcoxon signed-rank** (n=5). degree 동일이므로 유의 차 = 순수 λ₂ 효과.
3. λ₂는 $L$·$L_{rw}$ 양쪽으로 보고하되, Tier B 결론은 정규화에 불변(§2.2)임을 명시.

---

## 7. 반증 기준 (falsifiability) — 이 실험의 핵심 가치

| 결과 | 결론 |
|------|------|
| Tier B에서 고-λ₂가 유의하게 우수 | **H3 지지** — spectral connectivity가 std-stability와 **독립적으로** 학습을 견인 |
| Tier B 차이 없음 + Tier A 상관은 있음 | **H3 반증** — 외견상 상관은 degree(이웃 수)의 std-stability 효과였음. Option A 해석이 옳았다는 강한 증거 |
| 둘 다 무관 | NRPO 학습이 advantage 그래프 위상에 둔감 → 별도 발견 |

→ **어떤 결과든 명확한 과학적 진술**이 나오는 설계. 특히 "H3 반증"도 가치 있는 결과(메커니즘을 std-stability로 확정).

---

## 8. 리스크 및 대응

| 리스크 | 징후 | 대응 |
|--------|------|------|
| 효과 크기 작음 → seed 노이즈에 묻힘 | Tier B 분산 큼 | seed 5→8 확대, AUC 지표 사용 |
| ring(deg2)에서 std 불안정 | advantage 폭발/발산 | adv_clip 유지, ring은 Tier A 참고용으로만 |
| N=8 비대칭 formation (leader+3쌍+1) | — | task는 모든 topology에 동일 → 교란 아님(상수) |
| 1500ep 부족 | best가 끝에서 갱신 | 2000ep 재실행 또는 전 조건 동일 연장 |
| shared policy + 고정 obs로 효과 희석 | 위상 차이 미미 | 예상된 보수적 설정. 효과 없으면 그 자체가 결론(§7) |

---

## 9. 작업 체크리스트

- [ ] T2.1–T2.5 테스트 작성 → 실패 확인 (TDD)
- [ ] `make_neighbor_graph` ring/circulant 확장 + `fiedler_value` 구현 → 테스트 통과
- [ ] `train_nrpo.py` 인자·로깅 확장 (λ₂, degree 기록)
- [ ] **Tier B 우선 실행** (circulant:1,2 / 1,3 × 5 seed) — 결정적 결과 빠른 확보
- [ ] Tier A 보강 (ring, full 추가)
- [ ] Spearman(Tier A) + Wilcoxon(Tier B) 분석
- [ ] §7 표로 H3 판정 → `docs/phase-4-experiments-log.md` §3.4 H3 행 갱신
- [ ] 결과를 `docs/paper-draft.md`에 반영 (지지면 spectral 기여, 반증이면 std-stability 확정)

---

## 10. 다음 단계

- **Tier B에서 H3 지지 시**: 연속 λ₂ 축 강화 — 고정 degree에서 Watts–Strogatz rewiring sweep(더 큰 N, 예: N=12, degree 4, p∈{0,0.25,0.5,1.0})로 λ₂를 연속 변화 → 회귀 기울기 추정. spectral 기여를 main theorem 옆 실증으로 승격.
- **H3 반증 시**: 논문은 spectral 주장을 빼고 **"neighbor-count가 NRPO 안정성의 결정 요인"**으로 단일·강건하게 서술 (Option A 곡선 + Signal Degradation 증명 + 이 반증). 오히려 더 깔끔한 narrative.
- 어느 경로든 Option C(논문 최종 작성)에 직접 투입.
