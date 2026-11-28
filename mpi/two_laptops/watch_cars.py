"""
Shows which car processes of the platoon are running on THIS laptop, live (for the demo on laptop B).

    /Users/Shared/platoon/.venv/bin/python /Users/Shared/platoon/mpi/two_laptops/watch_cars.py

Every process started by MPI has its rank in its environment (OMPI_COMM_WORLD_RANK); rank 0 is the
road and rank i is car i.
"""
import re
import subprocess
import time


def machine():
    try:
        return subprocess.run(['scutil', '--get', 'LocalHostName'], capture_output=True, text=True).stdout.strip()
    except OSError:
        return 'this laptop'


def processes():
    out = subprocess.run(['ps', '-axwwE', '-o', 'pid=,%cpu=,etime=,command='], capture_output=True,
                         text=True).stdout
    found = []
    for line in out.splitlines():
        if 'platoon_mpi.py' not in line or 'watch_cars' in line:
            continue
        m = re.search(r'OMPI_COMM_WORLD_RANK=(\d+)', line)
        ctrl = re.search(r'--controller (\w+)', line)
        pid, cpu, etime = line.split()[:3]
        if m:
            found.append((int(m.group(1)), pid, cpu, etime, ctrl.group(1) if ctrl else '?'))
    return sorted(found)


def main():
    name = machine()
    while True:
        procs = processes()
        lines = ['\033[2J\033[H', '%s: platoon processes running here' % name, '']
        if not procs:
            lines.append('  (none yet: start the run on laptop A)')
        for rank, pid, cpu, etime, ctrl in procs:
            what = 'the road' if rank == 0 else 'car %d' % rank
            lines.append('  %-9s  rank %d  pid %-6s  CPU %5s%%  running %s  (%s)' % (what, rank, pid, cpu, etime, ctrl))
        lines += ['', 'Ctrl+C to stop watching']
        print('\n'.join(lines), flush=True)
        time.sleep(0.5)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
