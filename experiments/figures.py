"""Render figures and matched summaries from archived observations."""
from pathlib import Path
import statistics as st
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
root=Path(__file__).resolve().parents[1]/'results'
def read(name):return json.loads((root/(name+'.json')).read_text())
def save(i):
    plt.tight_layout()
    plt.savefig(root/f'p{i}.png',dpi=160)
    plt.close()
def panels():
    return plt.subplots(1,3,figsize=(13,3.8))[1]
a,b,c=panels()
d=read('paths')
a.imshow(d['pattern'],cmap='gray')
a.plot(d['path'],range(20),color='red')
a.set_title('Seam before removal')
b.plot(*zip(*d['curve']))
b.set(xlabel='Cell cost',ylabel='Minimum cost')
for freq in (2,8):
    for noise in (.02,.2):
        c.plot([.01,.1,1],[st.mean(r[-1] for r in d['waves'] if r[:3]==[freq,g,noise]) for g in (.01,.1,1)],'o-',label=f'{freq}π, σ={noise}')
c.set(xscale='log',xlabel='Temperature',ylabel='Mean occupancy change')
c.legend()
save(1)
a,b,c=panels()
summary=[]
for key,ax in [('puzzle',a),('expression',b)]:
    rows=read('p2_cpu')[key]
    groups=sorted(set((x['mode'],x['heuristic'],x['width']) for x in rows))
    def name(x):return (x['mode'],x['heuristic'],x['width'])
    for group in groups:
        rates=[]
        for budget in [16,128,1024]:
            pool=[x for x in rows if x['budget']==budget and x.get('solvable',True)]
            subset=[x for x in pool if name(x)==group]
            common=set.intersection(*[{(x.get('generation_steps'),x['seed']) for x in pool if name(x)==g and x['success']} for g in groups])
            lengths=[x['path_length'] for x in subset if (x.get('generation_steps'),x['seed']) in common and key=='puzzle']
            rates.append(st.mean(x['success'] for x in subset))
            summary.append([key,group,budget,rates[-1],len(common),st.mean(lengths) if lengths else None,
                sum(x['elapsed_seconds'] for x in rows if name(x)==group and x['budget']==budget),
                sum(x['stop_reason']=='exhausted' and not x['success'] for x in subset)])
        ax.plot([16,128,1024],rates,'o-',label=' '.join(str(i) for i in group if i))
    ax.set(title=key,xscale='log',xlabel='Expansions',ylabel='Success fraction')
a.legend(fontsize=6)
online=read('p2_gpu')['online']
modes=['cpu','single','batch','transfer_only']
c.bar(modes,[st.median(x['median_ms'] for x in online if x['mode']==m) for m in modes])
c.set(yscale='log',ylabel='Median solve time (ms)')
save(2)
(root/'matched.json').write_text(json.dumps(summary))
a,b,c=panels()
g=read('graphs_streams')
for branches in [1,8]:
    for policy in ['keep','recompute']:
        pts=[(r[3][0],sum(r[3][1:])) for r in g['profiles'] if r[:2]==[branches,policy]]
        a.plot(*zip(*pts),'o-',label=f'{branches} {policy}')
a.legend()
a.set(xlabel='Live slots',ylabel='Forward operations')
for method in ['framework','all','limited']:
    rows=[x for x in read('p3_gpu')['cases'] if x['method']==method and x['batch']==128]
    b.plot([8,32,64],[x['peak_extra_bytes']/2**20 for x in rows],'o-',label=method)
    c.plot([8,32,64],[x['median_ms'] for x in rows],'o-',label=method)
b.set(xlabel='Layers',ylabel='Peak increment (MiB)')
c.set(xlabel='Layers',ylabel='Median ms',yscale='log')
b.legend()
save(3)
a,b,c=panels()
for method in ('full','sdpa_auto',32,128,256):
    for m,ax in [(1,a),(0,b)]:
        rows=[x for x in read('p4_gpu')['cases'] if (x['block'] or x['method'])==method and (x['m']==1)==bool(m)]
        ax.plot([r['n'] for r in rows],[r['median_ms'] for r in rows],'o-',label=str(method))
        ax.set(xlabel='Keys',ylabel='Median ms',yscale='log',title='M=1' if m else 'M=N')
        if not m:c.scatter([r['peak_extra_bytes']/2**20 for r in rows],[r['median_ms'] for r in rows],label=str(method))
a.legend()
c.set(xlabel='Peak increment (MiB)',ylabel='Median ms',yscale='log',title='All configurations available')
save(4)
a,b,c=panels()
for kind,n,k,p,bound,err,freq in read('p5_cpu')['tests']:
    if n==10000 and k<3:
        ax=a if k==1 else b
        ax.plot(freq,'.',label=kind)
        ax.axhline(p,color='gray')
        ax.set(xlabel='Position' if k==1 else 'Pair index',ylabel='Frequency')
a.legend()
table=[]
for x in read('p5_gpu')['exploration']+read('p5_gpu')['holdout']:
    order=sorted(range(128),key=x['gap_10_11_by_query'].__getitem__)
    table.append([x['dataset'],x['dimension'],x['projection_seed'],x['index_bytes']+x['projection_bytes'],x['query_reused_index']['median_ms'],x['mean_recall_at_10'],st.mean(x['distance_relative_errors']),*[st.mean(x[key][j] for j in subset) for subset in [order[:64],order[64:]] for key in ['neighbor_error','recall_by_query']]])
for kind in ['gaussian','clustered']:
    c.plot([32,64,128],[st.mean(r[5] for r in table if r[:2]==[kind,d] and r[2]<4) for d in (32,64,128)],'o-',label=kind)
c.set(xlabel='Projection dimension',ylabel='Recall@10')
c.legend()
(root/'retrieval.json').write_text(json.dumps(table))
save(5)
