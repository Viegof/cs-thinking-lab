"""Check both archived sweeps independently of experiment drivers."""
from pathlib import Path
import json, itertools, math, statistics
ROOT=Path(__file__).resolve().parent

def timing(row):
    assert len(row['ms'])==row.get('repeats',3)
    assert all(math.isfinite(t) and t>0 for t in row['ms'])
    assert statistics.median(row['ms'])==row['median_ms']
    if 'baseline_bytes' in row:assert row['peak_extra_bytes']>=0

def validate(folder):
    def read(key):return json.loads((ROOT/folder/(key+'.json')).read_text())
    def grid(rows,keys,expected):
        coords=[tuple(r[k] for k in keys.split()) for r in rows]
        assert len(set(coords))==len(coords) and set(coords)==set(expected)
    p=read('p1_gpu')['cases']
    grid(p,'batch m n gamma method',[(b,m,n,g,t) for b,(m,n),g,t in itertools.product(
        (1,8,32),[(16,16),(32,48)],(.1,1.),['cpu','gpu_individual','gpu_batch','gpu_batch_with_transfer'])])
    for r in p:
        timing(r)
        assert r['finite'] and max(r['max_abs_errors'])<2e-4
    a=read('p2_gpu')
    assert len(a['trace'])==4096
    grid(a['replay'],'device size',itertools.product(['cpu','cuda'],[1,32,256]))
    grid(a['online'],'mode steps seed',itertools.product(['cpu','single','batch','transfer_only'],[8,16,32],range(10)))
    for r in a['replay']+a['online']:timing(r)
    assert max(r['error'] for r in a['replay'])<2e-4
    for r in a['online']:
        assert r['expanded']<=128 and sum(r['batch_sizes'])==r['evaluations']
    b=read('p3_gpu')['cases']
    grid(b,'depth batch method',itertools.product([8,32,64],[128,256],['framework','all','limited']))
    for r in b:
        timing(r)
        assert r['finite'] and max(r['max_abs_errors'])<2e-6
        n=r['depth']
        assert r['recomputed_forward_ops']==(n*(n+1)//2 if r['method']=='limited' else 0)
    c=read('p4_gpu')['cases']
    grid(c,'m n method block',[(m,n,t,w) for n in (256,1024,2048) for m in (1,n)
        for t,w in [('full',None),('sdpa_auto',None),('blocked',32),('blocked',128),('blocked',256)]])
    for r in c:
        timing(r)
        assert r['max_abs_error']<2e-6
    d=read('p5_gpu')
    grid(d['exploration'],'dataset dimension projection_seed',itertools.product(['gaussian','clustered'],[32,64,128],range(4)))
    assert len(d['holdout'])==(2 if folder=='results' else 0)
    for r in d['exact']:timing(r)
    for r in d['exploration']+d['holdout']:
        for k in ('build','query_reused_index','one_shot'):timing(r[k])
        assert len(r['distance_relative_errors'])==1000 and len(r['recall_by_query'])==128
        assert math.isclose(statistics.mean(r['recall_by_query']),r['mean_recall_at_10'])
        assert all(0<=x<=1 for x in r['recall_by_query'])
    e=read('p2_cpu')
    assert len(e['puzzle'])==len(e['expression'])==810
    assert len(read('search_audit')['labels'])==31
    f=read('graphs_streams')
    assert len(f['finite'])==2880 and len(f['profiles'])==14
    assert len(read('p5_cpu')['counts'])==684
    w=read('paths')
    assert len(w['waves'])==120 and len(w['fixed'])==3
    for _,t in w['fixed']:timing(t)
    print(folder,'OK')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    for folder in ('results','recheck'):validate(folder)
