#!/usr/bin/env bash
# The 32-year ++ model (runs/kaiplus_1p5_daily_32y: kai, kai_ro, core_plus_u64, core_plus_u64_s1) scored on other
# test years (default 2018 2020), each year on its own free GPU, in its own folder runs/kaiplus_1p5_daily_32y_test<Y>
# (checkpoints linked, nothing in the base folder is written). Data of the years is built first on the CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
unset LD_LIBRARY_PATH
source .venv/bin/activate
BASE=runs/kaiplus_1p5_daily_32y
YEARS=${YEARS:-"2018 2020"}
GPUS=${GPUS:-"0 2 4 6"}
LOG=runs/test_years.log
say() { echo "[testyears] $* $(date '+%m-%d %H:%M')" | tee -a $LOG; }
need=""; for y in $YEARS; do [ -e data/era5_1p5_daily/kaiday/$y.npy ] || need="$need $y"; done
if [ -n "$need" ]; then
    say "data$need: start"
    python runs/thp_off.py python scripts/local_era5_to_kai.py --src /lustre/home/mahmed/ERA5_0p25_DAILY --src-daily \
        --out data/era5_1p5_daily --grid 1.5 --daily-mean --years $need --workers 8 >> runs/test_years_data.log 2>&1 \
        || { say "data FAILED, see runs/test_years_data.log"; exit 1; }
    say "data: end"
fi
one() {  # one <year>: wait for a GPU with nobody on it, then the score of scripts/run_kai_plusplus.sh on that year
    local y=$1 out=${BASE}_test$1 g f
    mkdir -p $out
    for f in kai.pt kai_ro.pt core_plus_u64.pt core_plus_u64_s1.pt; do [ -e $out/$f ] || ln -s ../$(basename $BASE)/$f $out/$f; done
    [ -e $out/stats.npz ] || cp $BASE/stats.npz $out/stats.npz
    while :; do
        for g in $GPUS; do GPU_ID=$g bash scripts/gpu_free.sh true > /dev/null 2>&1 && break 2; done
        sleep 120
    done
    say "$y: GPU $g, score start"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g OUT=$out TEST_YEAR=$y ARCH=u64 PLUS=0 TRAIN=0 GAP=0 \
        python runs/thp_off.py bash scripts/run_kai_plusplus.sh >> $out/driver.out 2>&1
    say "$y: EXIT $? ($out/variable_table_pp.md)"
}
for y in $YEARS; do one $y & sleep 240; done   # 4 minutes apart: the second sees the first one's process on its GPU
wait
say "ALL DONE"
