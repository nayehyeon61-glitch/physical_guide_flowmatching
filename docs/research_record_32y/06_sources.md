# 원 자료 위치

## GitHub (`nayehyeon61-glitch/physical_guide_flowmatching`)

| 브랜치 | 커밋 | 내용 |
|---|---|---|
| `claude/project-thread-wjjayb` | e5fa318 (11-29 20:31 KST) | 32년 결과 요약 `docs/kai_tendency_plusplus_1p5_daily_32y.md` |
| 같은 브랜치 | 11-29 20:25 KST | 32년 전체 변수 그림, `scripts/plot_kai_blend_core_all.py` |
| 같은 브랜치 | 6a4acb4 | 4년 ++ u64 결과 (`docs/kai_tendency_plusplus.md` 9절) |
| 같은 브랜치 | 9fa17fd, 13cfe60 | 32년 명령, `CORE=0` / `PLUS=0` 옵션 |
| `claude/project-thread-f8ks9d` | 2093d5e | 칼만 섬 + 버전 드라이버 `scripts/run_kai_island_plus.sh` |
| `claude/project-thread-4v9pfa` | 263c6d9 | cmp10 (NeuralGCM 1/3/5/7/10일, D3 재학습 큐) |
| `claude/project-thread-43gbu8` | 8fe05fc, c84e2db | step 22 ClimODE 쌍 비교 |
| (step 23) | d96f5cd, 09ed768 | NeuralGCM 2.8° 쌍 비교, 같은 정보 시험 |
| `claude/project-thread-v2zibi` | 9e61b35 | step 27 WB2 최신 모델 표 |
| `claude/project-thread-3wr5p9` | (이 폴더) | 연구 기록 폴더 |

## owner 서버 (git에 없음)

- `runs/kaiplus_1p5_daily_32y/`: `driver.out`, `score_pp.log`, `score_pp.json`, `gap_pp.log`, 체크포인트, 예보 캐시
- `runs/kaiplus_1p5_daily/`: 4년 실행

## 프로젝트 공유 폴더

- `kai_tendency/result_32y/`: 이 기록의 PDF와 그림 원본
- `cmp10/`: NeuralGCM 일평균 결과
- `step22/`, `step23/`, `step24/`, `step25/`, `step27/`: 기준 결과 원본
- `paper/`: 논문 초안 v1–v5 (blend_band)
- `gpu/`: GPU 명령서 (`kai_island_plus_1p5_GPU_commands.md` 등)
- `PINN_FlowMatching_NeurIPS_KO.pdf`: 주 가정 논문
