"""
Compares two MPI run logs of the same drive (one laptop against two laptops) and prints the
numbers for the report.

    python mpi/two_laptops/compare_logs.py mpi/logs/one_laptop_nc.jsonl mpi/logs/two_laptops_nc.jsonl
"""
import json
import sys


def load(path):
    frames, summary = [], None
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if 'frame' in rec:
                frames.append(rec['frame'])
            elif 'summary' in rec:
                summary = rec['summary']
    if summary is None:
        raise SystemExit('%s has no summary: the run did not finish' % path)
    return frames, summary


def main():
    (f1, s1), (f2, s2) = load(sys.argv[1]), load(sys.argv[2])
    same = len(f1) == len(f2) and all(a == b for a, b in zip(f1, f2))
    first_diff = next((i for i, (a, b) in enumerate(zip(f1, f2)) if a != b), None)
    rows = [('Machines', s1['machines'], s2['machines']),
            ('Placement', s1['placement'], s2['placement']),
            ('Average reward', '%.2f' % s1['avg_reward'], '%.2f' % s2['avg_reward']),
            ('Collision', s1['collision_t'] or 'none', s2['collision_t'] or 'none'),
            ('V2V messages / data', '%d / %d KB' % (s1['msgs_sent'], s1['bytes_sent'] // 1000),
             '%d / %d KB' % (s2['msgs_sent'], s2['bytes_sent'] // 1000)),
            ('Late messages (stale reads)', s1['stale_reads'], s2['stale_reads']),
            ('Time per control step', '%.2f ms' % s1['ms_per_step'], '%.2f ms' % s2['ms_per_step'])]
    print('%-30s %-38s %s' % ('', 'one laptop', 'two laptops'))
    for name, a, b in rows:
        print('%-30s %-38s %s' % (name, a, b))
    print()
    if same:
        print('Every one of the %d steps is IDENTICAL on one and on two laptops.' % (len(f1) - 1))
    else:
        print('The runs differ (first difference at step %s). Check that both laptops use the same '
              'package versions, and that there were no stale reads.' % first_diff)


if __name__ == '__main__':
    main()
