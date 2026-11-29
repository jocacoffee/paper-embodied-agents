import json,numpy as np,sys,collections
sys.path.insert(0,'src')
from hem.evaluation.task_metrics import _norm
ot=json.load(open('data/processed/object_types.json'))
probes={json.loads(l)['episode_id']:json.loads(l) for l in open('data/processed/probes.jsonl')}
cnt={sc:collections.Counter(t.replace(' ','').lower() for t in d.values()) for sc,d in ot.items()}
def ok(r):
    if r['grounded']==1: return True
    put=[p['target'] for p in (r['plan'] or []) if str(p.get('action','')).lower()=='putobject']
    if not put: return False
    t=str(put[-1] or ''); sc=probes[r['episode_id']]['scene']
    if '|' in t: return False
    return cnt.get(sc,{}).get(_norm(t),0)==1
rng=np.random.default_rng(0)
def ci(d):
    n=len(d);b=d[rng.integers(0,n,(10000,n))].mean(1);return d.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
files={'9B':['generation_test.jsonl','generation_test_placebo.jsonl'],'14B':['generation_test_qwen3-14b-random.jsonl'],'Ministral':['generation_test_ministral3-8b.jsonl'],'Son-off':['generation_test_sonnet55_off.jsonl'],'Son-on':['generation_test_sonnet55_on.jsonl'],'Gemini':['generation_test_gemini31pro.jsonl']}
for name,fs in files.items():
    S={}
    for f in fs:
        for l in open('experiments/results/'+f):
            r=json.loads(l)
            if r['family']!='experience_generalization': continue
            S.setdefault(r['system'],{})[r['episode_id']]=r['success']*ok(r)
    eps=sorted(S['oracle']); g=lambda s:np.array([S[s][e] for e in eps],float)
    nm=g('no_memory');al=nm==1
    o,d,h=g('oracle'),g('oracle_diluted'),g('hybrid')
    u=ci(o-d);rt=ci(d-h)
    out=f"{name}: nm {nm.mean():.2f} O {o.mean():.2f} D {d.mean():.2f} H {h.mean():.2f} use {u[0]:.2f}[{u[1]:.2f},{u[2]:.2f}] ret {rt[0]:.2f}[{rt[1]:.2f},{rt[2]:.2f}] gates {np.maximum(nm,h).mean():.2f}/{np.maximum(nm,d).mean():.2f} al n={al.sum()} hyb {h[al].mean():.2f}"
    if 'random' in S:
        rd=g('random');m=ci(rd[al]-h[al]);out+=f" rand {rd[al].mean():.2f} r-h {m[0]:+.2f}[{m[1]:+.2f},{m[2]:+.2f}] overall r-nm {rd.mean()-nm.mean():+.3f}"
    if 'oracle_random' in S:
        orr=g('oracle_random');a=ci(o-orr);b=ci(orr-d);out+=f" dlen {a[0]:.2f}[{a[1]:.2f},{a[2]:.2f}] dcont {b[0]:.2f}[{b[1]:.2f},{b[2]:.2f}]"
    print(out)
rows=[json.loads(l) for l in open('experiments/results/generation_test.jsonl') if json.loads(l)['family']=='interaction_experience']
S=collections.defaultdict(list)
for r in rows: S[r['system']].append(r['success']*ok(r))
print('L2',{k:round(float(np.mean(v)),2) for k,v in S.items()})
