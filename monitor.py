"""Read-only cluster monitor. Uses the same credentials as vay.py."""
import argparse
import os
import sys
import time
from collections import Counter

from vay import post


def clean(value, limit=60):
    return ''.join(c if c.isprintable() else ' ' for c in str(value))[:limit]


def render(snapshot, job_id=None):
    workers, jobs = snapshot['workers'], snapshot['jobs']
    counts = Counter(j['state'] for j in jobs)
    summary = '  '.join(f'{state} {n}' for state, n in sorted(counts.items()))
    online = sum(bool(w['online']) for w in workers)
    lines = [f'VAY Compute   {online}/{len(workers)} workers online',
             f'Latest {len(jobs)} jobs   {summary}', '', 'WORKER                HEALTH    CPU   GPU']
    for w in workers:
        health = 'online' if w['online'] else 'offline'
        lines.append(f"{clean(w['name'], 20):20}  {health:8}  {w['cpu']:3}   {clean(w['gpu'] or '-', 38)}")
    lines.extend(['', '    ID  STATE       TASK        TRY  EPOCH   WORKER'])
    for j in jobs:
        if job_id is not None and j['id'] != job_id:
            continue
        epoch = str(j['step']) + '/20' if j['task'] == 'train' else '-'
        lines.append(f"{j['id']:6}  {j['state']:10}  {j['task']:10}  {j['attempt']:3}  "
                     f"{epoch:6}  {clean(j['worker'] or '-', 25)}")
        if job_id is not None:
            lines.extend(['', 'Recent output'])
            lines.extend(clean(line, 120) for line in j['log'].splitlines()[-12:])
    if job_id is not None and not any(j['id'] == job_id for j in jobs):
        lines.append(f'Job {job_id} is outside the latest results or does not exist.')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=int, help='Focus on a job and show recent logs')
    parser.add_argument('--once', action='store_true', help='Print one snapshot')
    args = parser.parse_args()
    if not os.getenv('VAY_TOKEN'):
        parser.error('Set VAY_TOKEN first')
    while True:
        try:
            frame = render(post('/status'), args.job)
        except OSError as error:
            frame = 'Coordinator unavailable: ' + clean(error)
            if args.once:
                raise SystemExit(frame)
        if sys.stdout.isatty() and not args.once:
            print('\033[2J\033[H', end='')
        print(frame, flush=True)
        if args.once:
            return
        time.sleep(2)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
