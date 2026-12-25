"""VAY Compute • single coordinator and pull-based workers."""
import argparse
import json
import os
import secrets
import socket
import sqlite3
import subprocess
import time
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

LEASE = 30


def connect(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS workers(
        name TEXT PRIMARY KEY, cpu INTEGER, gpu TEXT, seen REAL);
    CREATE TABLE IF NOT EXISTS jobs(
        id INTEGER PRIMARY KEY, task TEXT, cpu INTEGER, gpu INTEGER,
        state TEXT DEFAULT 'queued', worker TEXT, attempt INTEGER DEFAULT 0,
        expires REAL, step INTEGER DEFAULT 0, value REAL DEFAULT 0, log TEXT DEFAULT '');
    """)
    return db


def dispatch(db, route, data, now):
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""UPDATE jobs SET state=CASE WHEN attempt>=3 THEN 'failed' ELSE 'queued' END,
                   log=log || 'Lease expired. ' WHERE state='running' AND expires<=?""", (now,))
        if route == '/cancel':
            job_id = data['id']
            if type(job_id) is not int or not 0 < job_id < 2**63:
                raise ValueError
            db.execute("""UPDATE jobs SET state='cancelled', expires=NULL,
                       log=substr(log || 'Cancelled by operator.', -4096)
                       WHERE id=? AND state IN ('queued','running')""", (job_id,))
            row = db.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
            return dict(id=job_id, state=row['state'] if row else 'missing')
        if route == '/status':
            workers = db.execute("SELECT *, seen>? AS online FROM workers", (now-LEASE,))
            jobs = db.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT 100")
            return dict(workers=list(map(dict, workers)), jobs=list(map(dict, jobs)))
        if route == '/submit':
            task, cpu, gpu = data['task'], data['cpu'], data['gpu']
            if task not in ('train', 'container') or type(cpu) != int or not 1 <= cpu <= 512:
                raise ValueError
            if type(gpu) != int or gpu not in (0, 1) or (task == 'train' and (gpu or cpu != 1)):
                raise ValueError
            return dict(id=db.execute("INSERT INTO jobs(task,cpu,gpu) VALUES(?,?,?)",
                                      (task, cpu, gpu)).lastrowid)

        name = data['name']
        if not isinstance(name, str) or not 1 <= len(name) <= 100 or not name.isprintable():
            raise ValueError
        if route == '/poll':
            cpu, gpu = data['cpu'], data['gpu']
            if type(cpu) != int or cpu < 1 or not isinstance(gpu, str) or (gpu and not gpu.isprintable()):
                raise ValueError
            db.execute("INSERT OR REPLACE INTO workers VALUES(?,?,?,?)", (name, cpu, gpu, now))
            if db.execute("SELECT 1 FROM jobs WHERE worker=? AND state='running'", (name,)).fetchone():
                return {}
            row = db.execute("""SELECT id FROM jobs WHERE state='queued' AND cpu<=?
                AND gpu<=? AND (task='train' OR ?)
                ORDER BY gpu DESC, id LIMIT 1""", (cpu, int(bool(gpu)), bool(data['docker']))).fetchone()
            if not row:
                return {}
            job = db.execute("""UPDATE jobs SET state='running', worker=?, attempt=attempt+1,
                expires=? WHERE id=? RETURNING *""", (name, now+LEASE, row[0])).fetchone()
            return dict(job)

        if route != '/report':
            raise ValueError
        job = db.execute("""SELECT * FROM jobs WHERE id=? AND worker=? AND attempt=?
                         AND state='running'""", (data['id'], name, data['attempt'])).fetchone()
        if not job:
            return dict(accepted=False)
        state = data['state']
        if state not in ('running', 'done', 'failed'):
            raise ValueError
        if state == 'failed' and job['attempt'] < 3:
            state = 'queued'
        db.execute("UPDATE workers SET seen=? WHERE name=?", (now, name))
        db.execute("""UPDATE jobs SET state=?, expires=?, step=?, value=?,
                   log=substr(log || ?, -4096) WHERE id=?""",
                   (state, now+LEASE, int(data['step']), float(data['value']),
                    str(data['log'])[:1024], job['id']))
        return dict(accepted=True)


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def do_POST(self):
        if not secrets.compare_digest(self.headers.get('Authorization', '').encode(),
                                      ('Bearer ' + self.server.token).encode()):
            return self.send_error(401)
        try:
            size = int(self.headers['Content-Length'])
            if not 0 < size <= 16384:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            result = dispatch(self.server.db, self.path, data, time.time())
        except (KeyError, TypeError, ValueError, OverflowError, sqlite3.ProgrammingError):
            return self.send_error(400)
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def post(route, **fields):
    url = os.getenv('VAY_URL', 'http://127.0.0.1:8765')
    req = urllib.request.Request(url.rstrip('/') + route, json.dumps(fields).encode(),
                                 {'Authorization': 'Bearer ' + os.environ['VAY_TOKEN'],
                                  'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=8) as response:
        return json.load(response)


def discover():
    try:
        return subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                       timeout=4, text=True).splitlines()[0].strip()
    except (OSError, IndexError, subprocess.SubprocessError):
        return ''


def execute(job, name, image):
    def report(state, message):
        return post('/report', id=job['id'], name=name, attempt=job['attempt'],
                    state=state, step=job['step'], value=job['value'], log=message)['accepted']

    if job['task'] == 'train':
        # Gradient descent on mean squared error for y = 3x.
        while job['step'] < 20:
            gradient = sum(2*x*(job['value']*x - 3*x) for x in range(1, 6)) / 5
            job['value'] -= 0.02 * gradient
            job['step'] += 1
            if not report('done' if job['step'] == 20 else 'running',
                          f"epoch {job['step']} weight {job['value']:.6f}\n"):
                return
            time.sleep(0.5)
        return

    if job['task'] != 'container' or not image or image.startswith('-'):
        raise ValueError('Unsupported workload')
    container = 'vay-' + secrets.token_hex(10)
    cmd = ['docker', 'run', '--rm', '--name', container, '--pull=never',
           '--network=none', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
           '--pids-limit=128', '--memory=1g', '--cpus', str(job['cpu']), '--user=65534:65534',
           '--tmpfs=/tmp:size=64m', '--log-driver=none']
    if job['gpu']:
        cmd.extend(['--gpus', 'device=0'])
    proc = subprocess.Popen(cmd + [image], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output = bytearray()

    def drain():
        for chunk in iter(lambda: proc.stdout.read1(1024), b''):
            output.extend(chunk)
            del output[:-1024]

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        while True:
            try:
                code = proc.wait(timeout=5)
                reader.join()
                proc.stdout.close()
                report('done' if code == 0 else 'failed', f'exit {code}: {output.decode(errors='replace')}\n')
                return
            except subprocess.TimeoutExpired:
                if not report('running', bytes(output).decode(errors='replace') or '.'):
                    return
                output.clear()
    finally:
        if proc.poll() is None:
            subprocess.run(['docker', 'rm', '-f', container], timeout=10)
            proc.wait(timeout=10)


def worker(name, image):
    gpu = discover()
    while True:
        try:
            job = post('/poll', name=name, cpu=os.cpu_count() or 1, gpu=gpu, docker=bool(image))
            if job:
                execute(job, name, image)
            else:
                time.sleep(2)
        except (OSError, subprocess.SubprocessError) as error:
            print(error, flush=True)
            time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['serve', 'worker', 'submit', 'status', 'cancel'])
    parser.add_argument('--name', default=socket.gethostname())
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--image', help='Locally approved Docker image')
    parser.add_argument('--task', choices=['train', 'container'], default='train')
    parser.add_argument('--cpu', type=int, default=1)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--id', type=int, help='Job number to cancel')
    args = parser.parse_args()
    if args.action == 'cancel' and (args.id is None or not 0 < args.id < 2**63):
        parser.error('cancel requires a positive --id')
    token = os.getenv('VAY_TOKEN', '')
    if len(token) < 32 or not token.isascii():
        parser.error('Set VAY_TOKEN to at least 32 random ASCII characters')
    if args.action == 'serve':
        server = HTTPServer((args.bind, 8765), Handler)
        server.token = token
        server.db = connect('cluster.db')
        server.serve_forever()
    elif args.action == 'cancel':
        result = post('/cancel', id=args.id)
        print(json.dumps(result))
        if result['state'] != 'cancelled':
            raise SystemExit(1)
    elif args.action == 'worker':
        worker(args.name, args.image)
    elif args.action == 'submit':
        print(post('/submit', task=args.task, cpu=args.cpu, gpu=int(args.gpu)))
    else:
        print(json.dumps(post('/status'), indent=2))
