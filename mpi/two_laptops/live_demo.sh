#!/usr/bin/env bash
# Live demo on two laptops. On laptop A, in two terminals:
#   1) bash mpi/two_laptops/live_demo.sh page                     # opens the live page
#   2) bash mpi/two_laptops/live_demo.sh run neurcomm --brake-at 30   # one run in real time (60 s)
# On laptop B (optional, to show its 4 car processes working):
#   /Users/Shared/platoon/.venv/bin/python /Users/Shared/platoon/mpi/two_laptops/watch_cars.py
# Any platoon_mpi.py options can follow the controller, e.g. --delay 5 --fallback radar.
set -e
cd /Users/Shared/platoon
LOG=mpi/logs/live.jsonl
mkdir -p mpi/logs
case "${1:-}" in
  page)
    pkill -f "simulator.server --port 8769" 2>/dev/null && sleep 1   # replace an older live page
    exec .venv/bin/python -m simulator.server --port 8769 --open --follow "$LOG" ;;
  run)
    shift
    CTRL="${1:-neurcomm}"; shift || true
    exec bash mpi/two_laptops/run_two_laptops.sh --controller "$CTRL" --realtime --timeout-ms 5000 \
         --crash-timeout-ms 10000 --log "$LOG" "$@" ;;
  *)
    echo "usage: bash mpi/two_laptops/live_demo.sh page | run [controller] [options]"; exit 1 ;;
esac
