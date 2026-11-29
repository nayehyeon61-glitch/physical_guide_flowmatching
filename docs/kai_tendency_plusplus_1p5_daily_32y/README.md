# 32년 학습(1980–2011) KAI ++ 결과: 원본 KAI vs ++ blend vs core 단독

전체 결과 요약 문서: [`docs/kai_tendency_plusplus_1p5_daily_32y.md`](../kai_tendency_plusplus_1p5_daily_32y.md)

ERA5 일평균 1.5°, 테스트 2017년 IC 119개, 선행 1–10일. 학습 연도 1980–2011, 검증 2016.

- **KAI**: 원본 KAI (7.6M 파라미터)
- **++ blend**: 롤아웃 미세조정 KAI(kai_ro)에 U-Net core 두 개(u64, seed 0/1)를 섞은 것 (`blend_core_plus_u64+core_plus_u64_s1@kai_ro`)
- **core 단독**: U-Net core 하나 (`core_plus_u64`, 2.9M 파라미터)

## 요약 (선행 1 / 3 / 5 / 10일)

| 모델 | 65채널 nRMSE | z500 RMSE (m²/s²) | 평균 ACC |
|---|---|---|---|
| KAI | 0.096 / 0.191 / 0.301 / 0.542 | 57.5 / 182 / 371 / 819 | 0.979 / 0.924 / 0.816 / 0.397 |
| ++ blend | 0.096 / 0.183 / 0.277 / 0.448 | 55.1 / 178 / 346 / 685 | 0.980 / 0.930 / 0.836 / 0.468 |
| core 단독 | 0.131 / 0.236 / 0.330 / 0.479 | 76.2 / 240 / 428 / 745 | 0.964 / 0.884 / 0.760 / 0.390 |

- **++ blend vs KAI**: 650칸(65채널 × 10일) 중 602칸 좋아짐, 43칸 나빠짐. 나빠진 칸은 대부분 1–2일 선행의 t, u, v 중·상층(−1~−3 %)이고, 3일부터는 거의 모든 채널이 좋아집니다(10일에 +15~+20 %).
- **core 단독 vs KAI**: 228칸 좋아짐, 366칸 나빠짐. 1–5일에는 크게 나쁘고(−30~−60 %), 약 7일부터 KAI를 앞섭니다(10일에 +8~+15 %). 예외는 sp, skt, z50, t50으로 처음부터 좋습니다.

## 그림 (`figures/all/`, `scripts/plot_kai_blend_core_all.py`로 생성)

| 파일 | 내용 |
|---|---|
| `all1_heatmap_numbered.png` | 65채널 × 선행 RMSE 개선율(%) 히트맵, 숫자 포함: ++ blend vs KAI, core vs KAI |
| `all2_heatmap_by_level.png` | 같은 값을 변수 × 기압면 격자로 (점 = 95 % 구간이 0을 포함) |
| `all3_heatmap_by_group.png` | 변수 그룹(z, q, t, u, v, 지표) 평균 개선율 |
| `all4_heatmap_acc.png` | 65채널 × 선행 ACC 차이(×100) |
| `all5_rmse_{z,q,t,u,v,surface}.png` | 채널별 RMSE(물리 단위) vs 선행 그래프, 세 모델 + 기후값/지속성 |
| `all6_acc_{z,q,t,u,v,surface}.png` | 채널별 ACC vs 선행 그래프 |
| `all7_gain_profile.png` | 선행 1/3/5/7/10일의 개선율 연직 프로파일 |
| `all8_gain_vs_lead.png` | 기압면별 개선율 vs 선행 |
| `all9_skill_summary.png` | 65채널 nRMSE, 평균 ACC와 KAI 대비 개선 |

다시 만들기:

    .venv/bin/python scripts/plot_kai_blend_core_all.py runs/kaiplus_1p5_daily_32y docs/kai_tendency_plusplus_1p5_daily_32y/figures/all 1980-2011

`figures/cmp*.png`는 KAI, 미세조정 KAI, ++ blend 세 모델의 기존 비교 그림입니다(`scripts/plot_kai_pp_compare.py`). 전체 변수 표는 `variable_table_pp.md`에 있습니다.
