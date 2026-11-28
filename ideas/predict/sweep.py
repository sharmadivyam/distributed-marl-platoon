"""
Idea 2 on MPI: late or lost messages, same 10 test seeds and settings as mpi/experiments.py
(--test-seeds 10), with the new prediction fallbacks. The old results (last value, radar) are read
from mpi/results/*_10seeds.csv, not re-run. Logs go to ideas/predict/logs/, results to ideas/results/.

    python ideas/predict/sweep.py
"""
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PROG = os.path.join(REPO, 'mpi', 'platoon_mpi.py')
LOGS = os.path.join(HERE, 'logs')
OUT = os.path.join(REPO, 'ideas', 'results')
PREDICTOR = os.path.join('ideas', 'predict', 'model', 'predictor.pt')
SEEDS = [100000 + 10 * k for k in range(10)]
SWEEPS = {'delay': [1, 2, 3, 5, 10], 'drop': [0.1, 0.2, 0.3, 0.5]}
# (controller, name, flags)
VARIANTS = [
    ('neurcomm', 'predict_physics', {'fallback': 'predict'}),
    ('neurcomm', 'predict_learned', {'fallback': 'predict', 'predictor': PREDICTOR}),
    ('neurcomm', 'radar_predict_learned', {'fallback': 'radar_predict', 'predictor': PREDICTOR}),
    ('ia2c', 'predict_physics', {'fallback': 'predict'}),
    ('ia2c', 'radar_predict_physics', {'fallback': 'radar_predict'}),
]


def run(job):
    controller, name, flags, kind, value, seed = job
    log = os.path.join(LOGS, '%s_%s_%s%s_seed%d.jsonl' % (controller, name, kind, value, seed))
    cmd = ['mpirun', '--oversubscribe', '-np', '9', sys.executable, PROG, '--controller', controller,
           '--seed', str(seed), '--fast-faults', '--timeout-ms', '5000', '--log', log, '--' + kind, str(value)]
    for k, v in flags.items():
        cmd += ['--' + k, str(v)]
    if not (os.path.exists(log) and '"summary"' in open(log).read()[-200000:]):
        subprocess.run(cmd, cwd=REPO, check=True, capture_output=True)
    with open(log) as f:
        s = [json.loads(line)['summary'] for line in f if line.startswith('{"summary"')][0]
    return s['avg_reward'], s['collision_t'] is not None


def main():
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, n, f, kind, v, s) for c, n, f in VARIANTS for kind, vals in SWEEPS.items() for v in vals
            for s in SEEDS]
    print('%d MPI runs' % len(jobs), flush=True)
    with ThreadPoolExecutor(3) as pool:
        res = list(pool.map(run, jobs))
    groups = {}
    for (c, n, _, kind, v, _), (r, crash) in zip(jobs, res):
        groups.setdefault((kind, c, n, v), []).append((r, crash))
    rows = []
    for kind in SWEEPS:          # old fallbacks, from the existing results
        with open(os.path.join(REPO, 'mpi', 'results', '%s_sweep_10seeds.csv' % kind)) as f:
            for r in csv.DictReader(f):
                if r['controller'] in ('ia2c', 'neurcomm'):
                    rows.append({'sweep': kind, 'controller': r['controller'], 'fallback': r['fallback'],
                                 'value': float(r['value']), 'mean_reward': float(r['mean_reward']),
                                 'collisions': int(r['collisions'])})
    for (kind, c, n, v), rs in groups.items():
        rows.append({'sweep': kind, 'controller': c, 'fallback': n, 'value': float(v),
                     'mean_reward': round(sum(r for r, _ in rs) / len(rs), 2),
                     'collisions': sum(x for _, x in rs)})
    rows.sort(key=lambda r: (r['sweep'], r['controller'], r['fallback'], r['value']))
    path = os.path.join(OUT, 'predict_sweep.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', path)
    for kind in SWEEPS:
        for c in ('neurcomm', 'ia2c'):
            print('\n%s, %s (mean reward over 10 seeds, crashes in brackets)' % (kind, c))
            names = sorted({r['fallback'] for r in rows if r['controller'] == c})
            vals = sorted({r['value'] for r in rows if r['sweep'] == kind})
            print('  %-24s' % 'fallback' + ''.join('%12s' % v for v in vals))
            for n in names:
                cells = {r['value']: r for r in rows if r['sweep'] == kind and r['controller'] == c and r['fallback'] == n}
                print('  %-24s' % n + ''.join('%12s' % ('%.1f (%d)' % (cells[v]['mean_reward'], cells[v]['collisions'])
                                                       if v in cells else '-') for v in vals))



def plot():
    """ideas/results/predict_delay.png: NeurComm's reward vs message delay, old and new fallbacks."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with open(os.path.join(OUT, 'predict_sweep.csv')) as f:
        rows = [r for r in csv.DictReader(f) if r['sweep'] == 'delay' and r['controller'] == 'neurcomm']
    clean = [float(r['mean_reward']) for r in rows if r['fallback'] == 'last' and float(r['value']) == 0][0]
    lines = [('last', 'old: reuse the last message', '#a3a8ae', '-'),
             ('radar', 'old: radar for the front car\'s speed', '#52514e', '-'),
             ('predict_physics', 'new: physics guess only', '#9ec5f0', '--'),
             ('radar_predict_learned', 'new: radar + learned prediction', '#2a78d6', '-')]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axhline(clean, color='#3a9a5b', lw=1, ls=':', label='no delay (%.1f)' % clean)
    for key, label, color, ls in lines:
        pts = sorted((float(r['value']) * 0.1, float(r['mean_reward'])) for r in rows if r['fallback'] == key)
        if key != 'last' and key != 'radar':
            pts = [(0.0, clean)] + pts
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=color, lw=2.2, marker='o', ms=4, label=label)
    ax.set_xlabel('message delay [s]')
    ax.set_ylabel('NeurComm avg reward per step\n(10 seeds, higher is better)')
    ax.set_title('Idea 2: predicting late messages (NeurComm on MPI)', loc='left', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e6e6e6')
    ax.legend(frameon=False, fontsize=8.5, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'predict_delay.png'), dpi=150)
    print('wrote ideas/results/predict_delay.png')


if __name__ == '__main__':
    if '--plot' not in sys.argv:
        main()
    plot()
