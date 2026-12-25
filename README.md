# VAY Compute

Run independent jobs across computers you control. A coordinator keeps a persistent SQLite queue. Workers pull work over HTTP, so only the coordinator needs a listening port.

**Developer preview · Python 3.12+ · MIT**

## Try two workers on Windows

From the repository root in PowerShell, start a local cluster. The child processes inherit the same randomly generated token.

```powershell
$env:VAY_TOKEN = python -c "import secrets; print(secrets.token_hex(32))"
$server = Start-Process python -ArgumentList 'vay.py serve' -PassThru
Start-Sleep 1
$first = Start-Process python -ArgumentList 'vay.py worker --name desktop' -PassThru
$second = Start-Process python -ArgumentList 'vay.py worker --name laptop' -PassThru
python vay.py submit
python vay.py submit
python vay.py status
```

Run `python vay.py status` again after 12 seconds. Each job fits a line to five synthetic samples. Look for two completed jobs with weights near 3. The status response includes the latest 100 jobs, rolling logs, worker capabilities and heartbeat health.

```powershell
Stop-Process -Id $first.Id,$second.Id,$server.Id
```

## Try two workers on Linux

From the repository root, run this block in Bash with Python 3.12+ available as `python3` and port 8765 free. Use a fresh checkout for an empty queue. The subshell keeps the token local and stops the workers and coordinator on exit. The job history remains in `cluster.db`.

```bash
(
  set -e
  export VAY_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
  export VAY_URL=http://127.0.0.1:8765
  python3 vay.py serve &
  server=$!
  workers=()
  trap 'kill "${workers[@]}" "$server" 2>/dev/null || true; wait' EXIT
  sleep 1
  python3 vay.py worker --name desktop &
  workers+=("$!")
  python3 vay.py worker --name laptop &
  workers+=("$!")
  python3 vay.py submit
  python3 vay.py submit
  sleep 12
  python3 vay.py status
)
```

Look for two jobs with `state` set to `done` and `value` near 3. If the jobs are still running, increase the 12-second wait before checking status on the next run.

## Add a physical machine

Keep the coordinator on loopback. Use an existing SSH connection with local forwarding from the second machine, for example `ssh -N -L 8765:127.0.0.1:8765 user@coordinator`. In another terminal on that machine, set VAY_TOKEN to the same secret through a trusted channel and run `python vay.py worker --name laptop`. Give each worker a unique name. VAY_URL defaults to http://127.0.0.1:8765.

All token holders can submit jobs, read results and report work. Use only with mutually trusted machines. HTTP is unencrypted. Keep the service off the public internet and never commit tokens or cluster.db.

## Run an approved Docker workload

On a worker with Docker and Linux containers, pre-pull a trusted image with a self-contained default command. For a smoke test use `docker pull hello-world` followed by `python vay.py worker --name docker01 --image hello-world`. Submit with `python vay.py submit --task container --cpu 1`. Container workers should all have the same approved image since the queue does not distinguish images. Prefer digest-pinned images for repeatable runs.

Add `--gpu` to the submission for an NVIDIA workload. This requires a compatible image, nvidia-smi and a working NVIDIA Docker runtime. Only device 0 is supported. The worker supplies the image locally. Submitters cannot specify shell commands, images or mounts. Containers run offline as a non-root user with a read-only root, writable temporary storage and a 1 GiB memory cap. Return small results through stdout. Logs are sampled and truncated.

## Cancel a job

Find the job number with `python vay.py status`, then run `python vay.py cancel --id 1` using your job number. Anyone with the cluster token can cancel work. Queued jobs leave the queue immediately. Running workers stop on the next rejected report, normally within five seconds for containers. Cancellation cannot undo external effects. The last checkpoint stays visible and cancelled jobs never retry. Repeating a cancellation is safe. Completed, failed and unknown jobs return a nonzero exit code.

## Scheduling and recovery

- Each worker runs one job at a time. A poll registers logical CPU count and the first detected NVIDIA GPU. Eligible GPU jobs take priority, then submissions run in arrival order.
- Workers renew 30-second leases. The next request requeues expired jobs or marks them failed after three attempts. Late results from earlier attempts are rejected. Design jobs for at-least-once execution.
- Stop a worker mid-training and leave another running. After the lease expires the next worker restores the last completed epoch and weight. Containers restart from scratch.
- Run `python -m unittest -v` for scheduler and worker tests. The Docker test uses a simulated executable on POSIX.

## Roadmap

Shared datasets and output artifacts, application-defined container checkpoints, per-worker credentials, a React dashboard, a Rust worker using gRPC, and PostgreSQL with Redis for larger queues. The current prototype distributes independent jobs. It does not split a single model across GPUs.

## Live terminal monitor

With VAY_TOKEN and VAY_URL configured as for the CLI, run `python monitor.py` in another terminal. The table refreshes every two seconds. Press Ctrl+C to exit without stopping any jobs. Use `python monitor.py --job 1` for the last twelve lines of a job's rolling output or `python monitor.py --once` for a single snapshot. Counts and job lookup cover the latest 100 jobs. CPU and GPU columns show reported hardware, not utilization.
