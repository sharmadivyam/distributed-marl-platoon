#!/usr/bin/env bash
# Run on laptop A after the two-laptop check works. Runs the same NeurComm drive (test road 100000)
# on one laptop and on two laptops, then prints the numbers for the report (Table 5.4):
# placement, reward, whether every step is identical, and time per step.
#   bash mpi/two_laptops/report_numbers.sh            (add NET=en0 in front if you needed it before)
set -e
cd /Users/Shared/platoon
PY=/Users/Shared/platoon/.venv/bin/python
# a long timeout, so a slow Wi-Fi message is waited for instead of counted as late
ARGS=(--controller neurcomm --seed 100000 --timeout-ms 5000 --crash-timeout-ms 10000)
mkdir -p mpi/logs
echo "== 1/2 one laptop (9 processes here)"
mpirun --oversubscribe -np 9 "$PY" mpi/platoon_mpi.py "${ARGS[@]}" --log mpi/logs/one_laptop_nc.jsonl
echo
echo "== 2/2 two laptops (road + cars 1-4 here, cars 5-8 on laptop B)"
bash mpi/two_laptops/run_two_laptops.sh "${ARGS[@]}" --log mpi/logs/two_laptops_nc.jsonl
echo
"$PY" mpi/two_laptops/compare_logs.py mpi/logs/one_laptop_nc.jsonl mpi/logs/two_laptops_nc.jsonl
