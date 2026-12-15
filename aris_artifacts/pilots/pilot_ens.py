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
qids=[q["_id"] for q in queries if q["_id"] in qrels]; qt={q["_id"]:q["text"] for q in queries}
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
    print(f"{name:32s} {np.mean(nd):.4f}")
    return np.mean(nd)
a=np.load(r"D:\aris\cache\minilm_scifact.npz"); b=np.load(r"D:\aris\cache\e5small_scifact.npz")
S1=a["QE"]@a["DE"].T; S2=b["QE"]@b["DE"].T
ev(S1,"minilm"); ev(S2,"e5small")
def zq(S): return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
ev(zq(S1)+zq(S2),"z sum")
for w in [0.3,0.4,0.5,0.6,0.7]: ev(w*zq(S1)+(1-w)*zq(S2), f"w={w}")
# RRF top100
rrf=np.zeros_like(S1)
for i in range(S1.shape[0]):
    for S in (S1,S2):
        o=np.argsort(-S[i])[:100]
        for r,j in enumerate(o): rrf[i,j]+=1/(60+r+1)
ev(rrf,"RRF")
# softmax
def sm(S,T=0.05): e=np.exp((S-S.max(1,keepdims=True))/T); return e/e.sum(1,keepdims=True)
ev(sm(S1)+sm(S2),"softmax sum T=0.05")
