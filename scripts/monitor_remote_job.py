"""Run one project job and monitor its own NVML process memory, never other users."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('command',nargs=argparse.REMAINDER);args=p.parse_args()
    command=args.command[1:] if args.command and args.command[0]=='--' else args.command
    if not command:raise ValueError('Missing command')
    job=subprocess.Popen(command)
    peak=0;errors=0;samples=0;breach=False
    try:
        while job.poll() is None:
            result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,capture_output=True)
            if result.returncode:errors+=1
            for line in result.stdout.splitlines():
                try:pid,mb=map(int,[s.strip() for s in line.split(',')])
                except ValueError:continue
                if pid==job.pid:
                    peak=max(peak,mb);samples+=1
                    if mb*1024**2>=20_000_000_000:
                        job.terminate();breach=True
            time.sleep(1)
        code=job.wait()
    finally:
        if job.poll() is None:job.terminate();job.wait()
        out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps({'pid':job.pid,'peak_process_memory_mib':peak,'samples':samples,'monitor_errors':errors,'limit_bytes':20_000_000_000,'limit_breached':breach,'command':command,'returncode':job.returncode},indent=2))
    if breach or code:raise SystemExit(code or 1)


if __name__=='__main__':main()
