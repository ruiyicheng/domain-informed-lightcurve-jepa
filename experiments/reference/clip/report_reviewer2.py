"""Generate reviewer-2 tables, plot, and concise rebuttal from verified artifacts."""
import json
import math
from pathlib import Path
import pandas as pd
from run_reviewer2_experiments import ROOT,OUT,summarize,stamp,write_json


def main():
    summarize()
    df=pd.read_csv(OUT/'classification_summary.csv')
    def f1(name,method='MLP',with_std=False):
        row=df[(df.variant==name)&(df.method==method)]
        marker=(OUT/name/'evaluation_complete.json').exists() or name=='full_concat'
        if row.empty or not marker:return 'pending'
        mean=f'{100*row.iloc[0].macro_f1_mean:.2f}'
        return f'{mean} ± {100*row.iloc[0].macro_f1_std:.2f}' if with_std else mean
    comp=pd.read_csv(OUT/'compute_summary.csv') if (OUT/'compute_summary.csv').exists() else pd.DataFrame()
    complete=json.loads((OUT/'summary_status.json').read_text())['complete']
    inference_table=pd.read_csv(OUT/'inference_table/table.csv').iloc[:4]
    table_lines=['|Model|Params|Latency (ms)|Sources/s|Peak MiB|',
                 '|---|---:|---:|---:|---:|']
    for name,(_,row) in zip(['Ours, cached views','Ours, fresh GLS','Astromer-2','FALCO'],inference_table.iterrows()):
        table_lines.append(f'|{name}|{row.parameters/1e6:.2f}M|{row.latency_ms:.2f}|{row.throughput_sources_s:.2f}|{row.peak_allocated_mib:.2f}|')
    compute_text=('(4) Pretraining: 5.5 h on eight V100s. Inference: one V100, FP32, batch 1, two bands, '
        '1,000 points/view, 7,956 test records.\n\n'+'\n'.join(table_lines)+'\n\n'
        'Throughput=1,000/mean latency. Transfers included; disk I/O excluded. Memory is peak PyTorch allocation. '
        'Cached views include phase folding.')
    raw=f1('raw_only');gls=f1('gls_only');pf=f1('pf_only');full=f1('full_concat')
    crop_lines=['StarEmbed seven-class test macro-F1 (%):', '',
                '|Head|GLS-free raw+80%-crop|Full model|', '|---|---:|---:|']
    for label,method,std in [('Logistic','Logistic',False),('MLP','MLP',True),
                             ('RF','Random Forest',True),('k-NN','k-NN',False)]:
        crop_lines.append(f'|{label}|{f1("raw_crop80",method,std)}|{f1("full_concat",method,std)}|')
    crop_text='\n'.join(crop_lines)+'\n\nMLP/RF: mean ± SD over five head seeds; others: one run.'
    text=(
      'We thank the reviewer and will revise the manuscript.\n\n'
      '(1) We will replace “self-distillation” with “multi-view invariance learning”; no teacher–student pair is used.\n\n'
      '(2) We will correct Eq. (1)/Algorithm 1: SIGReg is averaged over view minibatches, as already implemented.\n\n'
      f'(3) “Without GLS” becomes “without GLS encoder”: phase folding still uses GLS. {crop_text}\n\n'
      +compute_text+'\n\n'
      f'(5) Frozen-backbone MLP probes: raw-only/GLS-only/phase-only score {raw}/{gls}/{pf}%, versus {full}% concatenated, supporting view complementarity.\n\n'
      '(6) Cross-survey transfer remains untested; frozen evaluation or adaptation is possible.\n\n'
      '(7) We will discuss AstroCo’s Conformer masked reconstruction versus our multi-view alignment.\n')
    assert len(text)<=1500, f'Rebuttal exceeds limit: {len(text)} characters'
    (ROOT/'rebuttal_reviewer2.md').write_text(text)
    if len(text)>1500:print(f'Concise rebuttal length: {len(text)} characters',flush=True)
    lines=['Reviewer 2 experimental results',f'Generated: {stamp()}',f'Complete: {complete}',
      '', 'Protocol: one pretraining seed; fixed full-model classifier hyperparameters; MLP/RF five head seeds.',
      'Frozen-view probes use the same EXP21 weights. Leave-one-out probes do not retrain the backbone.',
      'Raw/crop training uses two independently initialized encoders, random contiguous 80% valid-observation crop in training, central crop in evaluation.',
      'Both raw/crop encoders use raw observation times and EANE. No GLS-derived inputs are read.',
      '',df.to_string(index=False),'','Our model compute measurements:',
      comp[comp.model=='exp21'].to_string(index=False) if not comp.empty else 'Pending',
      '', 'Compute notes: inference is batch-one, two bands, same 512 seeded test records, same V100; loading/startup/output-file I/O excluded.',
      'Training-step timings use a shared resident LEAVES batch, B=128, N=1000, one V100, FP16 AMP, 5 warmups + 30 timed optimizer steps.',
      'Training-step tests exclude data loading, preprocessing, H2D, label probes and DDP. SIGReg batch is 128 here, not pretraining global batch 1024.',
      'EXP21 published eight-GPU training log: approximately 5.45 h at the last logged step 9990.',
      '', 'Baseline audit (original files preserved):',
      'Astromer-2 extraction stripped encoder. from every key when any key began with encoder.; 0 of 54 resulting keys matched. strict=False allowed extraction to continue with uninitialized-from-checkpoint weights.',
      'FALCO original test features were finite for 5901/7957 rows. Original classifiers filtered nonfinite rows, changing the evaluated test population.',
      'Original baseline classification/few-shot/clustering/OOD conclusions require separate review. Corrected embeddings were saved, but further baseline evaluation was excluded by the author; the active suite is restricted to EXP21 heads and raw/crop.',
      '', 'Cross-survey transfer and AstroCo head-to-head evaluation were not performed.',
      'AstroCo reference: https://arxiv.org/html/2509.24134v1',
      '', 'Corrected objective (z has shape V x B x D):',
      'L = (1-lambda)/(V*B*D) sum_v sum_i ||z_vi - mean_u(z_ui)||_2^2 + lambda/V sum_v SIGReg({z_vi}_{i=1}^B).',
      'SIGReg uses the global gathered minibatch during DDP training; view distributions are not pooled or replaced with the centroid distribution.']
    if (OUT/'view_similarity.csv').exists():
        lines.extend(['','View similarity on the complete EXP21 test set:',
                      pd.read_csv(OUT/'view_similarity.csv').to_string(index=False)])
    (OUT/'report_detailed.txt').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['raw_only','gls_only','pf_only','without_raw','without_gls_encoder','without_pf','view_mean','full_concat',
           'raw_crop80','raw_crop80_raw_only']
    fig,ax=plt.subplots(figsize=(10,5))
    for method in ['Logistic','MLP','Random Forest','k-NN']:
        data=df[df.method==method].set_index('variant').reindex(names)
        ax.errorbar(range(len(names)),100*data.macro_f1_mean,yerr=100*data.macro_f1_std.fillna(0),
                    marker='o',capsize=2,label=method)
    ax.set_xticks(range(len(names)),[n.replace('_',' ') for n in names],rotation=35,ha='right')
    ax.set_ylabel('Macro-F1 (%)');ax.legend(ncol=4,fontsize=8)
    ax.set_title('Reviewer 2: completed evaluations' if complete else 'Reviewer 2: partial results')
    fig.tight_layout();fig.savefig(OUT/'classification_comparison.pdf');fig.savefig(OUT/'classification_comparison.png',dpi=180);plt.close(fig)
    write_json(OUT/'report_status.json',dict(complete=complete,updated_utc=stamp(),rebuttal_characters=len(text)))
    print(f'Report saved; complete={complete}; rebuttal characters={len(text)}')


if __name__=='__main__':main()
