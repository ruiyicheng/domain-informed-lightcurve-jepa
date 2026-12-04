"""Run each compute condition in a fresh process on the same visible GPU."""
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
from run_reviewer2_experiments import ROOT,OUT,stamp,write_json

conditions=[('exp21','inference',1000),('astromer2','inference',200),('falco','inference',200),
            ('astromer2','inference',1000),('falco','inference',1000),
            ('exp21','training',1000),('astromer2','training',1000),('falco','training',1000)]

def summarize():
    rows=[]
    for name,task,length in conditions:
        p=OUT/'compute'/f'{name}_{task}_{length}'/'summary.json'
        if not p.exists(): continue
        d=json.loads(p.read_text());m=d['metadata'];key='total_ms' if task=='inference' else 'step_ms'
        rows.append(dict(model=name,task=task,length=length,parameters=m['parameters'],batch_size=m['batch_size'],
            mean_ms=d[key]['mean'],p95_ms=d[key]['p95'],serial_items_per_s=d['serial_items_per_s'],
            encoder_mean_ms=d.get('encoder_ms',{}).get('mean'),
            peak_allocated_mib=d['peak_allocated_mib']['max'],peak_reserved_mib=d['peak_reserved_mib']['max']))
    pd.DataFrame(rows).to_csv(OUT/'compute_summary.csv',index=False)

def main():
    try:
        for name,task,length in conditions:
            path=OUT/'compute'/f'{name}_{task}_{length}';path.mkdir(parents=True,exist_ok=True)
            if (path/'summary.json').exists():continue
            write_json(OUT/'compute_status.json',dict(stage='running',model=name,task=task,length=length,updated_utc=stamp()))
            cmd=[sys.executable,'-u',str(ROOT/'benchmark_reviewer2_compute.py'),'--model',name,'--task',task,
                 '--length',str(length),'--out',str(path)]
            with (path/'run.log').open('a') as f:
                subprocess.run(cmd,cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT)
            summarize()
        write_json(OUT/'compute_complete.json',dict(completed_utc=stamp(),conditions=len(conditions)))
        write_json(OUT/'compute_status.json',dict(stage='complete',updated_utc=stamp()))
    except BaseException as exc:
        write_json(OUT/'compute_status.json',dict(stage='failed',error=repr(exc),updated_utc=stamp()));raise

if __name__=='__main__':main()
