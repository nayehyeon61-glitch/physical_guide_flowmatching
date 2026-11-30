# E07–E10: 계획된 실험 (아직 실행 안 함)

각 항목은 실행을 시작할 때 `_TEMPLATE.md`로 별도 파일을 만듭니다.

| ID | 이름 | 질문 | 판정 기준 (실행 전) | 명령 / 위치 | 상태 |
|---|---|---|---|---|---|
| E07 | 칼만 섬 + 버전 32년 | 5.625°의 칼만 섬 구조 이득(단순 blend 대비 6–10일 +0.5~+1.1 %)이 1.5° 32년에서도 남나 | D3 vs S (단순 blend) 같은 매끄러움에서 6–10일 +; D3 vs D2 두 번째 | `YEARS=32 bash scripts/run_kai_island_plus.sh` (커밋 2093d5e, 브랜치 f8ks9d; 32년 KAI 재사용) | planned (드라이버만, GPU 미실행, 예상 ~5일) |
| E08 | core 폭 확대 | gap 1.6 %인 core가 폭으로 좋아지나 | core 단독 val < 0.161, blend의 감쇠 대조 대비 몫 증가 | `ARCH=u96` 또는 u128, 같은 반복 | planned |
| E09 | 선행별 선택 | 1–2일 손실 43칸을 없앨 수 있나 | 650칸 중 나빠진 칸 0, 3–10일은 ++ blend 수준 유지. 선택은 2016에서 | 채점 단계에서 원본 KAI 기반 blend와 ++ blend를 선행별로 고름 | planned |
| E10 | cmp10: D3 2020 재학습 + NeuralGCM 1/3/5/7/10일 | NeuralGCM과 같은 연도·같은 채점으로 비교 | 같은 매끄러움 비교 포함 | `scripts/run_cmp10_queue.sh` (브랜치 4v9pfa) | running (다른 스레드, NeuralGCM 18 IC 끝남) |
| E11 | 연도 맞바꾸기 | 2016/2017 역할을 바꿔도 결론이 같나 | ++ blend vs 감쇠 대조 부호 유지 | 가중치 2017, 채점 2016 | planned |
