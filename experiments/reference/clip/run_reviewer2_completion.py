"""Finish the queued reviewer-2 suite after existing probe/compute jobs.

Waits only for jobs explicitly launched for this suite; stops if a prerequisite
fails. Leaves original features and checkpoints untouched.
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from run_reviewer2_experiments import ROOT,OUT,VARIANTS,stamp,write_json


def status(stage,**kw):
    d=dict(stage=stage,pid=os.getpid(),updated_utc=stamp(),**kw)
    write_json(OUT/'suite_status.json',d);print(json.dumps(d),flush=True)


def alive(pid):
    p=Path(f'/proc/{pid}/stat')
    return p.exists() and p.read_text().split()[2]!='Z'


def wait_for(marker, launch, label):
    status('waiting',prerequisite=label)
    pid=json.loads(launch.read_text())['pid']
    while not marker():
        if not alive(pid): raise RuntimeError(f'{label} exited without completion marker; check its log')
        time.sleep(20)


def command(cmd,name,gpus):
    status(name,command=cmd,gpus=gpus)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='GNU',PYTHONUNBUFFERED='1')
    with (OUT/f'{name}_pipeline.log').open('a') as f:
        subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def main():
    with (OUT/'suite.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            wait_for(lambda:all((OUT/n/'evaluation_complete.json').exists() for n in VARIANTS),
                     OUT/'branches_launch.json','all seven frozen-branch probes')
            # Ensure the previous writer has released the shared pipeline lock.
            with (OUT/'pipeline.lock').open('a') as pipeline_lock:
                fcntl.flock(pipeline_lock,fcntl.LOCK_EX)
            command([sys.executable,'-u',str(ROOT/'run_reviewer2_experiments.py'),'crop'],
                    'raw_crop_complete','0,1,2,3,4,5,6,7')
            command([sys.executable,str(ROOT/'report_reviewer2.py')],'report','0')
            status('complete')
        except BaseException as exc:
            status('failed',error=repr(exc));raise


if __name__=='__main__':main()
