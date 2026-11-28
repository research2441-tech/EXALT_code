#!/usr/bin/env bash
# Full reproduction: data -> flow tables -> segments -> all experiments -> statistics -> figures.
# QUICK=1 ./run_all.sh  runs one seed of five models (about 30 min on a 2-core CPU).
set -euo pipefail
mkdir -p results figs logs
NT=${NT:-2}
./download_data.sh
[ -f data/cic_flows.parquet ]  || python prep_cic.py data data/cic_flows.parquet
[ -f data/unsw_flows.parquet ] || python prep_unsw.py data/unsw/raw_data.parquet data/unsw_flows.parquet
[ -f data/unsw_seg.pkl ] || python build_segments.py
if [ "${QUICK:-0}" = "1" ]; then
  MAIN=exalt,ltc_semi_fixed,gru,cfc,lgbm; SEEDS=0
else
  MAIN=exalt,ltc_semi_fixed,gru,lstm,cfc,ltc_rk4_fixed,ltc_euler_fixed,transformer,odernn,ncde,lgbm; SEEDS=0,1,2
fi
for DS in cic unsw; do
  NT=$NT python run.py $DS m $MAIN $SEEDS --robust | tee -a logs/main_$DS.log
done
if [ "${QUICK:-0}" != "1" ]; then
  for DS in cic unsw; do
    NT=$NT python run.py $DS abl ltc_exp_fixed,exalt_semi,exalt_nowarp,exalt_nogap,exalt_single,exalt_nodelta,exalt_euler 0,1,2 | tee -a logs/abl_$DS.log
  done
  for F in WebAttack Botnet BruteForce PortScan; do NT=$NT python run.py cic loafo_$F exalt,ltc_semi_fixed,gru,lgbm 0 --holdout $F; done
  for F in Worms Shellcode Backdoor Reconnaissance; do NT=$NT python run.py unsw loafo_$F exalt,ltc_semi_fixed,gru,lgbm 0 --holdout $F; done
  for DS in cic unsw; do
    for L in 8 16 64; do NT=$NT python run.py $DS sensL$L exalt 0 --L $L; done
    for H in 16 32 128; do NT=$NT python run.py $DS sensH$H exalt 0 --H $H; done
  done
fi
python latency.py
python analysis.py
python sig.py
python condition_analysis.py
python fig_arch.py
python -c "import json, figs2; figs2.fig_onset(); figs2.fig_loafo(); figs2.fig_sens_cost(json.load(open('results/main_table.json')))"
echo "done: tables in results/, figures in figs/"
