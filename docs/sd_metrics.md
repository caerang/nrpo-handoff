# Signal Degradation — noise-amplification metrics (A3a, no retraining)

> 자동 생성: `scripts/analyze_signal_degradation.py`. N=5 β=0.1 best.pt 롤아웃 40 에피소드.
> advantage는 이웃 보상의 z-score(스케일 불변) → 보상 차이가 소멸해도 |A|는 O(1) 유지 = 증폭.

| 조건 | neighbor σ | raw reward dev. $|r-\mu|$ | advantage $|A|$ | amp. factor $1/(\sigma+\epsilon)$ | % clipped |
|------|-----------|--------------------------|-----------------|-----------------------------------|-----------|
| poorly-formed (error 상위 25%) | 0.5136 | 0.6042 | 1.309 | 4.7 | 3.0 |
| well-formed (error 하위 25%) | 0.0764 | 0.0793 | 1.398 | 16.9 | 10.5 |

**핵심:** formation이 좋아지면 보상 차이 $|r-\mu|$는 7.6배 줄지만(→0), advantage $|A|$는 거의 그대로(O(1)) 유지된다. 증폭계수 $1/(\sigma+\epsilon)$는 3.6배 증가. 즉 z-score 정규화가 noise 수준의 보상 차이를 full-scale 그래디언트로 되돌려 policy drift(기존 `fig_sd`(b))를 유발한다.
