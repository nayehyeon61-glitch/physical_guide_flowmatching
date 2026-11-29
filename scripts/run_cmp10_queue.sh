#!/usr/bin/env bash
# 1/3/5/7/10-day comparison baseline (owner 2026-11-29: "1/3/5/7/10의 비교 기준을 만들 수 있을까요?").
# One restartable CPU queue, every step skipped when its marker exists, trainings resume from <tag>.part:
#   ngcm_full    NeuralGCM 2.8 deg deterministic (public checkpoint, trained 1979-2017) from ERA5 0.25 deg / 37 levels,
#                2020, 18 ICs (12 UTC of day 10, 30, ..., 350), 246 h with 6-hourly output (daily means of day 1-10)
#   D3 chain     the best 5.625 deg model (docs/kai_island_plus.md sec. 1) retrained from scratch on 2012-2015:
#                kai_x8 -> kai_x8ro -> core_gndmz8 -> Kalman table (2016) -> core_s2memx -> B2 -> matrix island -> B3
#                -> late KAI correction D2 / D3 / S, forecasts of 2020 (and 2017 as the reproduction check), every
#                second day as start date (so the NeuralGCM start days are included)
#   ngcm_coarse  NeuralGCM from our 5.625 deg / 12-level IC (the information our models get)
#   table        scripts/cmp_leads_table.py: one table, one ACC definition, equal-smoothing rows
#
#   setsid nohup bash scripts/run_cmp10_queue.sh >> runs/cmp10/queue.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9> runs/cmp10/queue.lock
flock -n 9 || { echo "[cmp10] queue already running"; exit 0; }
DATA=data/era5_5p625
OUT=runs/cmp10/d3
NG=runs/cmp10
mkdir -p "$OUT"
THREADS=${THREADS:-4}
TY="2012 2013 2014 2015"; VAL=2016
step() {  # step <name> <done file> <command...>
    local name=$1 mark=$2; shift 2
    if [ -e "$mark" ]; then echo "[cmp10] $name: done, skipped"; return; fi
    echo "[cmp10] $name: start $(date -u +%m-%d_%H:%M) UTC"
    if "$@" >> "$NG/logs/$name.log" 2>&1; then
        [ -e "$mark" ] || touch "$mark"; echo "[cmp10] $name: done $(date -u +%m-%d_%H:%M) UTC"
    else
        echo "[cmp10] $name FAILED, see $NG/logs/$name.log"; tail -n 15 "$NG/logs/$name.log"; exit 1
    fi
}
mkdir -p "$NG/logs" "$NG/marks"
M=$NG/marks

# 0. data (6-hourly WB2 64x32, daily-mean cache is built by the KAI scripts)
step data "$M/data" python scripts/wb2_to_kai.py --out $DATA --all-hours --years 2020 2016 2017 $TY

# 1. NeuralGCM from its own ERA5 IC
NGA="--era5 $DATA/era5_data --model v1/deterministic_2_8_deg --year 2020 --ic-offset 5 --ic-stride 10 --cpu"
NGA="$NGA --threads $THREADS --hours 246 --out-step 6 --save-fields --cache $NG/ngcm_cache"
step ngcm_full "$M/ngcm_full" python scripts/run_neuralgcm_eval.py $NGA --out $NG/ngcm_full

# 2. the D3 chain
run_chain() {  # run_chain <test year>
    local TEST=$1
    D="--data $DATA/kai6h --cache $DATA/kaiday --era5 $DATA/era5_data --out $OUT --train-years $TY"
    D="$D --val-year $VAL --test-year $TEST --device cpu --threads $THREADS --leads 10 --ic-stride 2"
    R="python scripts/run_kai_tendency.py $D"
    K="python scripts/diag_island_kalman.py $D --n1 5 --lib-stride 5 --chunk 4"
    CT="--arm core --core-norm gn --core-gfeat --core-gdycore --core-mem 8 --core-mz --log-every 100 --resume"
    TAB="$OUT/kal_tab_core_gndmz8_5_${VAL}_s5_d1234o_kaix8ro.npz"
    KAL="--kalman kai_x8ro --gain corr --amps 0 --kal-days 1 2 3 4 --kal-open"
    B2="isn-core_gndmz8+core_s2memx-Kcorrd1234okaix8ro-err0-m1"
    B3="isn-core_gndmz8+core_s2memx-Kcorrd1234okaix8ro+incfull-err0-m1"
    fc() { echo "$OUT/fc_$1_$2.npy"; }
    step kai_x8 "$OUT/kai_x8.pt" $R --arm kai --tag kai_x8 --iters 16000 --log-every 200 --resume
    step kai_x8ro "$OUT/kai_x8ro.pt" $R --arm kai --tag kai_x8ro --init kai_x8 --rollout 2 3 --lr 3e-4 --iters 1000 --resume
    step core_gndmz8 "$OUT/core_gndmz8.pt" $R $CT --tag core_gndmz8 --iters 3000 --batch 8 --core-lr 4e-4
    step table "$(fc core_gndmz8 $VAL)" $K --tag core_gndmz8 $KAL --year $VAL --kai-fc --no-runs \
        --json "$OUT/island_core_gndmz8_$VAL.json"
    step "core1_$TEST" "$(fc core_gndmz8 $TEST)" $K --tag core_gndmz8 $KAL --year $TEST --kai-fc --no-runs \
        --json "$OUT/island_core_gndmz8_$TEST.json"
    step core_s2memx "$OUT/core_s2memx.pt" $R $CT --init core_gndmz8 --joint core_gndmz8 --joint-freeze \
        --joint-kalman kai_x8ro --kal-fixed --kal-table "$TAB" --tag core_gndmz8_f --joint-tag core_s2memx \
        --iters 1200 --batch 4 --accum 2 --curriculum 2 4 5 5 --core-lr 3e-4
    for y in $VAL $TEST; do
        step "B2_$y" "$(fc "$B2" $y)" $K --tag core_gndmz8 --stage2 core_s2memx $KAL --year $y --no-central \
            --json "$OUT/island_B2_$y.json"
    done
    step "matrix_$TEST" "$OUT/isl_inc_full_$TEST.npy" python scripts/island_matrix_gain.py $D --core-fc core_gndmz8 \
        --meas kai_x8ro --table "$TAB" --name full --fold 10 --json "$OUT/island_matrix_full_$TEST.json"
    step "B3_$VAL" "$(fc "$B3" $VAL)" $K --tag core_gndmz8 --stage2 core_s2memx $KAL --year $VAL --no-central \
        --isl-inc "$OUT/isl_inc_full_${VAL}cv.npy" --json "$OUT/island_B3_$VAL.json"
    step "B3_$TEST" "$(fc "$B3" $TEST)" $K --tag core_gndmz8 --stage2 core_s2memx $KAL --year $TEST --no-central \
        --isl-inc "$OUT/isl_inc_full_$TEST.npy" --json "$OUT/island_B3_$TEST.json"
    FB="python scripts/make_full_blend.py $D --meas kai_x8ro"
    step "D2_$TEST" "$(fc fb10-m8_s2memx-kaix8ro $TEST)" $FB --base "$B2" --name fb10-m8_s2memx-kaix8ro
    step "D3_$TEST" "$(fc fb10-m8_s2memx_incfull-kaix8ro $TEST)" $FB --base "$B3" --name fb10-m8_s2memx_incfull-kaix8ro
    step "S_$TEST" "$(fc fb10-m8-kaix8ro $TEST)" $FB --base core_gndmz8 --name fb10-m8-kaix8ro
}
run_chain 2020

# 3. NeuralGCM from our coarse IC
step ngcm_coarse "$M/ngcm_coarse" python scripts/run_neuralgcm_eval.py $NGA --coarse-ic --out $NG/ngcm_coarse

# 4. the reproduction check on 2017 (the D3 numbers of 2026-11-18: day 10 nRMSE .454, ACC .378)
run_chain 2017
echo "[cmp10] queue finished $(date -u +%m-%d_%H:%M) UTC"
