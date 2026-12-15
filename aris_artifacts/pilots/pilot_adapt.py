import json, numpy as np
from pathlib import Path
D=Path(r"D:\aris\data\beir\scifact")
corpus=[json.loads(l) for l in open(D/"corpus.jsonl",encoding="utf-8")]
queries=[json.loads(l) for l in open(D/"queries.jsonl",encoding="utf-8")]
qrels={}
for fn in (D/"qrels").glob("*.tsv"):
    for i,l in enumerate(open(fn,encoding="utf-8")):
        if i==0: continue
        q,d,r=l.strip().split("\t")
        if int(r)>0: qrels.setdefault(q,{})[d]=int(r)
qids=[q["_id"] for q in queries if q["_id"] in qrels]
def ndcg(rank, rel, k=10):
    dcg=sum((2**rel.get(d,0)-1)/np.log2(i+2) for i,d in enumerate(rank[:k]))
    ideal=sorted(rel.values(),reverse=True)[:k]
    idcg=sum((2**r-1)/np.log2(i+2) for i,r in enumerate(ideal))
    return dcg/idcg if idcg>0 else 0.0
def ev(S,name):
    nd=[]
    for i in range(S.shape[0]):
        s=S[i]; cand=np.argpartition(-s,10)[:10]; cand=cand[np.argsort(-s[cand])]
        nd.append(ndcg([corpus[j]["_id"] for j in cand], qrels[qids[i]]))
    print(f"{name:38s} {np.mean(nd):.4f}")
a=np.load(r"D:\aris\cache\minilm_scifact.npz"); b=np.load(r"D:\aris\cache\e5small_scifact.npz")
S1=a["QE"]@a["DE"].T; S2=b["QE"]@b["DE"].T
def zq(S): return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
Z1,Z2=zq(S1),zq(S2)
ev(0.4*Z1+0.6*Z2,"fixed 0.4/0.6")
# confidence per query from z scores: top1 - mean top10; std of top100
def conf(Z,k=10):
    part=-np.partition(-Z,k,axis=1)[:,:k]
    return part[:,0]-part[:,1:].mean(1)
c1,c2=conf(Z1),conf(Z2)
print("corr conf", np.corrcoef(c1,c2)[0,1])
for scale in [0.5,1,2,4,8]:
    w = 1/(1+np.exp(-(c1-c2)*scale))
    S = w[:,None]*Z1 + (1-w[:,None])*Z2
    ev(S, f"sigmoid weight scale={scale}")
for scale in [1,2,4]:
    w = np.exp(scale*c1)/(np.exp(scale*c1)+np.exp(scale*c2))
    S = w[:,None]*Z1+(1-w[:,None])*Z2
    ev(S, f"boltzmann weight scale={scale}")
# disagreement: top10 jaccard per query
ov=[]
for i in range(S1.shape[0]):
    o1=set(np.argsort(-S1[i])[:10]); o2=set(np.argsort(-S2[i])[:10])
    ov.append(len(o1&o2)/10)
ov=np.array(ov); print("mean top10 overlap", ov.mean())
for thr in [0.1,0.2,0.3,0.4,0.5]:
    # when overlap low, trust the model with higher confidence; when high, uniform
    w = np.where(ov<thr, 1/(1+np.exp(-(c1-c2)*2)), 0.5)
    ev(w[:,None]*Z1+(1-w[:,None])*Z2, f"disagree-gate thr={thr}")
