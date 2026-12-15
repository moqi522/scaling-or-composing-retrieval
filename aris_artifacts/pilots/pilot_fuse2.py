import json, numpy as np, time
from pathlib import Path
from rank_bm25 import BM25Okapi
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
    print(f"{name:40s} {np.mean(nd):.4f}")
# BM25
t=time.time()
toks=[(d["title"]+" "+d["text"]).lower().split() for d in corpus]
bm=BM25Okapi(toks)
SB=np.array([bm.get_scores(qt[q].lower().split()) for q in qids], dtype=np.float32)
print("bm25 %.1fs"%(time.time()-t)); np.save(r"D:\aris\cache\bm25_scifact.npy", SB)
ev(SB,"BM25")
a=np.load(r"D:\aris\cache\minilm_scifact.npz"); b=np.load(r"D:\aris\cache\e5small_scifact.npz")
S1=a["QE"]@a["DE"].T; S2=b["QE"]@b["DE"].T
def zq(S): return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
Z1,Z2=zq(S1),zq(S2); Zb=zq(SB)
ev(0.4*Z1+0.6*Z2,"dense z 0.4/0.6")
ev(0.5*Zb+0.5*(0.5*Z1+0.5*Z2),"dense avg + bm25 0.5/0.5")
for wb in [0.1,0.2,0.3,0.4,0.5,0.6]:
    ev(wb*Zb+(1-wb)*(0.4*Z1+0.6*Z2), f"bm25={wb} + dense-z")
# top-K truncation z-fusion
for K in [10,20,50,100,200]:
    def ztk(S,K):
        out=np.full_like(S,-1e9)
        for i in range(S.shape[0]):
            idx=np.argpartition(-S[i],K)[:K]
            v=S[i,idx]; out[i,idx]=(v-v.mean())/(v.std()+1e-9)
        return out
    ev(0.4*ztk(S1,K)+0.6*ztk(S2,K), f"z top-{K} fusion")
# z on rank-truncated + rank for rest? skip
# RRF top-K with dense + bm25
def rrf_scores(S,k=60,topk=100):
    out=np.zeros_like(S)
    for i in range(S.shape[0]):
        o=np.argsort(-S[i])[:topk]
        for r,j in enumerate(o): out[i,j]=1/(k+r+1)
    return out
ev(rrf_scores(SB)+rrf_scores(S1)+rrf_scores(S2), "RRF bm25+minilm+e5")
