# 03_results: 32년 결과 파일

| 파일 | 내용 |
|---|---|
| `32년_학습_결과_정리.pdf` | 10쪽 결과 보고서 (11-30 전달) |
| `variable_table_pp.md` | 65채널 x 10개 모델 RMSE(물리 단위)와 kai_ro 대비 이득 (원 문서 복사본, score_pp.json에서 생성) |
| `summary_32y.json` | 핵심 수치 기계용 (다섯 변수 RMSE, 이득, 64채널 평균, nRMSE, ACC, gap) |
| `damping_split_5var.csv` | 다섯 변수 x 비교 x 선행 이득 (%, 근사) |
| `figures/fig1_rmse.png` | 2x2: z500, t850, u850, t2m RMSE vs 선행 |
| `figures/fig2_gain.png` | 2x2: msl RMSE, ++ blend vs KAI, ++ blend vs 감쇠 대조, core vs 감쇠 대조 |
| `figures/fig3_years.png` | 4년 vs 32년 |
| `figures/all1_heatmap_numbered.png`, `all9_skill_summary.png` | 원 문서 그림 |
| `scripts/` | 다시 만들기: `python3 parse.py <variable_table_pp.md> t32.json`, `python3 calc.py`, `python3 figs.py`, `python3 build.py` → `report.html` → Playwright `page.pdf` (Noto Sans KR TTF 필요). 경로는 scripts/ 안에서 실행 기준. `calc.py`의 표 경로는 고쳐서 쓰기 |

정확한 값으로 바꾸려면 owner 서버의 `runs/kaiplus_1p5_daily_32y/score_pp.json`이 필요합니다.
