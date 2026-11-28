#!/usr/bin/env bash
# Run on laptop A, inside /Users/Shared/platoon:
#   bash mpi/two_laptops/run_two_laptops.sh                 # quick check: which machine runs which rank
#   bash mpi/two_laptops/run_two_laptops.sh --controller ia2c --log mpi/logs/two_laptops_ia2c.jsonl
set -e
cd /Users/Shared/platoon
HOSTS=mpi/two_laptops/hosts
[ -f "$HOSTS" ] || { echo "Create $HOSTS from hosts.example first"; exit 1; }
mkdir -p mpi/logs
# NET=en0 bash ... sends all MPI traffic over that interface (Wi-Fi is usually en0). Without it Open MPI
# picks one itself, and a VPN or the AirDrop interface can make the start hang.
NETOPT=()
[ -n "${NET:-}" ] && NETOPT=(--mca btl_tcp_if_include "$NET" --prtemca oob_tcp_if_include "$NET")
if [ $# -eq 0 ]; then
  echo "== 1) Can MPI start processes on both laptops?"
  mpirun "${NETOPT[@]}" --hostfile "$HOSTS" -np 9 --map-by slot scutil --get LocalHostName | sort | uniq -c
  exit 0
fi
echo "== Platoon across two laptops (road + cars 1-4 on A, cars 5-8 on B)"
mpirun "${NETOPT[@]}" --hostfile "$HOSTS" -np 9 --map-by slot \
       /Users/Shared/platoon/.venv/bin/python /Users/Shared/platoon/mpi/platoon_mpi.py "$@"
