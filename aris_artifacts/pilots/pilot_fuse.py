import json, numpy as np
from pathlib import Path
from scipy.special import ndtri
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
    print(f"{name:40s} {np.mean(nd):.4f}")
a=np.load(r"D:\aris\cache\minilm_scifact.npz"); b=np.load(r"D:\aris\cache\e5small_scifact.npz")
S1=a["QE"]@a["DE"].T; S2=b["QE"]@b["DE"].T
n=S1.shape[1]
def zq(S): return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
def minmax(S): return (S-S.min(1,keepdims=True))/(S.max(1,keepdims=True)-S.min(1,keepdims=True)+1e-9)
def qnorm(S):
    out=np.empty_like(S)
    for i in range(S.shape[0]):
        order=np.argsort(np.argsort(S[i]))
        p=(order+0.5)/S.shape[1]
        out[i]=ndtri(p)
    return out
def rankpct(S):
    out=np.empty_like(S)
    for i in range(S.shape[0]):
        order=np.argsort(np.argsort(S[i]))
        out[i]=order/(S.shape[1]-1)
    return out
def rrf(S,k=60):
    out=np.zeros_like(S)
    for i in range(S.shape[0]):
        order=np.argsort(-S[i])[:100]
        for r,j in enumerate(order): out[i,j]=1/(k+r+1)
    return out
def softmax(S,T):
    e=np.exp((S-S.max(1,keepdims=True))/T); return e/e.sum(1,keepdims=True)
def em_post(S, iters=15):
    # fit two 1D gaussians to each query's scores (init top10 vs rest)
    out=np.empty_like(S)
    for i in range(S.shape[0]):
        x=S[i]; mu1=np.sort(x)[-10:].mean(); mu0=x.mean(); s1=s0=x.std()+1e-6; p1=0.02
        for _ in range(iters):
            g1=p1*np.exp(-0.5*((x-mu1)/s1)**2)/(s1*np.sqrt(2*np.pi))
            g0=(1-p1)*np.exp(-0.5*((x-mu0)/s0)**2)/(s0*np.sqrt(2*np.pi))
            r=g1/(g1+g0+1e-30)
            p1=r.mean(); mu1=(r*x).sum()/(r.sum()+1e-9); mu0=((1-r)*x).sum()/((1-r).sum()+1e-9)
            s1=np.sqrt((r*(x-mu1)**2).sum()/(r.sum()+1e-9))+1e-6; s0=np.sqrt(((1-r)*(x-mu0)**2).sum()/((1-r).sum()+1e-9))+1e-6
        out[i]=r
    return out
Z1,Z2=zq(S1),zq(S2)
ev(0.4*Z1+0.6*Z2,"z avg tuned (0.4)")
for w in [0.5]: ev(w*zq(S1)+(1-w)*zq(S2),"z avg 0.5")
ev(minmax(S1)+minmax(S2),"minmax sum")
ev(qnorm(S1)+qnorm(S2),"quantile-normal sum")
ev(rankpct(S1)+rankpct(S2),"rank pct sum (Borda)")
ev(rrf(S1)+rrf(S2),"RRF k60")
for k in [10,20,40,100]: ev(rrf(S1,k)+rrf(S2,k), f"RRF k={k}")
for T in [0.02,0.05,0.1,0.2]: ev(softmax(S1,T)+softmax(S2,T), f"softmax T={T}")
P1,P2=em_post(S1),em_post(S2)
ev(P1+P2,"EM posterior sum")
for w in [0.3,0.4,0.5,0.6]: ev(w*P1+(1-w)*P2, f"EM post w={w}")
