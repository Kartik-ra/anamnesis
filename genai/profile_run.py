# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""Compute profile of one pipeline stage (problem statement section 15).

Runs a command and samples, for the whole process tree: resident memory (peak and average), CPU use
(in cores), and the GPU 3D-engine use of those processes from Windows performance counters.
usage: python profile_run.py <label> <out.json> -- <command ...>
The result is appended to out.json as {label, wall_s, peak_mem_mb, avg_mem_mb, avg_cpu_cores, avg_gpu_pct, ...}."""
import json
import os
import subprocess
import sys
import threading
import time

import psutil


def gpu_pct(pids):
    """Sum of 3D-engine utilisation of these processes, from the Windows 'GPU Engine' counters."""
    if not pids:
        return None
    ps = ("$c = Get-Counter '\\GPU Engine(*engtype_3D)\\Utilization Percentage' -ErrorAction SilentlyContinue;"
          "$c.CounterSamples | ForEach-Object { $_.InstanceName + '=' + $_.CookedValue }")
    try:
        out = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return None
    tot = 0.0
    for line in out.splitlines():
        name, _, val = line.partition('=')
        if any(name.startswith(f'pid_{p}_') for p in pids):
            tot += float(val or 0)
    return tot


def main():
    label, out_path = sys.argv[1], sys.argv[2]
    cmd = sys.argv[sys.argv.index('--') + 1:]
    if os.path.exists(cmd[0]):  # Windows cannot launch a relative path written with forward slashes
        cmd[0] = os.path.abspath(cmd[0])
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    root = psutil.Process(proc.pid)
    mem, cpu, gpu = [], [], []
    done = threading.Event()

    def gpu_loop():
        while not done.is_set():
            try:
                pids = [root.pid] + [c.pid for c in root.children(recursive=True)]
            except psutil.Error:
                break
            g = gpu_pct(pids)
            if g is not None:
                gpu.append(g)
            done.wait(1.0)

    th = threading.Thread(target=gpu_loop, daemon=True)
    th.start()
    last_cpu = {}
    while proc.poll() is None:
        try:
            procs = [root] + root.children(recursive=True)
            rss, c = 0, 0.0
            for p in procs:
                try:
                    rss += p.memory_info().rss
                    t = p.cpu_times()
                    tot = t.user + t.system
                    c += tot - last_cpu.get(p.pid, tot)
                    last_cpu[p.pid] = tot
                except psutil.Error:
                    pass
            mem.append(rss)
            cpu.append(c / 0.25)
        except psutil.Error:
            pass
        time.sleep(0.25)
    wall = time.time() - t0
    done.set()
    th.join(timeout=25)
    short = ' '.join(os.path.basename(c) if os.path.isabs(c) else c for c in cmd)  # no local folder names in results
    row = {'label': label, 'command': short, 'exit_code': proc.returncode, 'wall_s': round(wall, 2),
           'peak_mem_mb': round(max(mem) / 2 ** 20, 1) if mem else None,
           'avg_mem_mb': round(sum(mem) / len(mem) / 2 ** 20, 1) if mem else None,
           'avg_cpu_cores': round(sum(cpu[1:]) / max(1, len(cpu) - 1), 2) if cpu else None,
           'logical_cores': psutil.cpu_count(),
           'avg_gpu_3d_pct': round(sum(gpu) / len(gpu), 1) if gpu else None,
           'peak_gpu_3d_pct': round(max(gpu), 1) if gpu else None}
    rows = json.load(open(out_path)) if os.path.exists(out_path) else []
    rows = [r for r in rows if r['label'] != label] + [row]
    json.dump(rows, open(out_path, 'w'), indent=1)
    print(json.dumps(row))


if __name__ == '__main__':
    main()
