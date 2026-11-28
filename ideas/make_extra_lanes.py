"""
Records the extra demo lanes for the new ideas and writes ideas/demo_extra.json. The existing demo
(mpi/demo_sections.json and mpi/logs/sections/) is not touched: the server adds these lanes to the
sections with the same title.

    python ideas/make_extra_lanes.py
    python -m simulator.server --port 8767 --sections mpi/demo_sections.json --extra ideas/demo_extra.json

Without --extra the page is exactly the old one. To drop an idea, remove it from IDEAS and rerun.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'mpi'))
from make_demo_sections import PROG, SECTIONS  # noqa: E402  (same sections, same faults)

LOGS = os.path.join('ideas', 'logs', 'sections')
PREDICTOR = os.path.join('ideas', 'predict', 'model', 'predictor.pt')
# idea 3: the robust fine-tune that scored best on the validation seeds (ideas/robust/pick_checkpoint.py)
ROBUST_RUNS = os.path.join('ideas', 'robust', 'runs', 'ft_robust_lr5e-05_seed23')
ALL_SECTIONS = [key for key, *_ in SECTIONS]


def set_flag(flags, name, value):
    """flags with --name set to value (replaced if it is already there)."""
    out = list(flags)
    if name in out:
        out[out.index(name) + 1] = value
    else:
        out += [name, value]
    return out


# key, sections it appears in, controller, label, how it changes the section's flags
IDEAS = [
    ('predict', ['delay', 'delay_radar', 'drop'], 'neurcomm',
     'NEW (idea 2): NeurComm + radar + learned prediction',
     lambda f: set_flag(f, '--fallback', 'radar_predict') + ['--predictor', PREDICTOR]),
    ('robust', ALL_SECTIONS, 'neurcomm', 'NEW (idea 3): Robust NeurComm, fine-tuned with late/lost messages',
     lambda f: list(f) + ['--nc-runs', ROBUST_RUNS]),
]


def record(job):
    key, section, controller, label, flags = job
    log = os.path.join(LOGS, '%s_%s.jsonl' % (section, key))
    if '--timeout-ms' not in flags:
        flags = ['--timeout-ms', '5000'] + flags
    cmd = ['mpirun', '--oversubscribe', '-np', '9', sys.executable, PROG, '--controller', controller,
           '--log', log, '--lane-label', label] + flags
    full = os.path.join(REPO, log)
    if not (os.path.exists(full) and '"summary"' in open(full).read()[-300000:]):
        subprocess.run(cmd, cwd=REPO, check=True, capture_output=True)
    return log


def main():
    by_key = {key: (title, flags) for key, title, _, flags, _ in SECTIONS}
    jobs = [(key, sec, controller, label, change(by_key[sec][1]))
            for key, secs, controller, label, change in IDEAS for sec in secs]
    with ThreadPoolExecutor(3) as pool:
        logs = list(pool.map(record, jobs))
    extra = {}
    for (_, sec, *_), log in zip(jobs, logs):
        extra.setdefault(by_key[sec][0], []).append(log)
    out = [{'title': title, 'logs': logs} for title, logs in extra.items()]
    with open(os.path.join(HERE, 'demo_extra.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('recorded %d extra lanes, wrote ideas/demo_extra.json' % len(jobs))


if __name__ == '__main__':
    main()
