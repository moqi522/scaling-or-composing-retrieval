import json, time, numpy as np, os
from pathlib import Path
from sentence_transformers import SentenceTransformer
D = Path(r"D:\aris\data\beir\scifact")
corpus = [json.loads(l) for l in open(D/"corpus.jsonl", encoding="utf-8")]
queries = [json.loads(l) for l in open(D/"queries.jsonl", encoding="utf-8")]
qrels = {}
for fn in (D/"qrels").glob("*.tsv"):
    for i,l in enumerate(open(fn, encoding="utf-8")):
        if i==0: continue
        q,d,r = l.strip().split("\t")
        if int(r)>0: qrels.setdefault(q,{})[d]=int(r)
qids=[q["_id"] for q in queries if q["_id"] in qrels]; qt={q["_id"]:q["text"] for q in queries}
tit=[d["title"] for d in corpus]; txt=[d["text"][:2000] for d in corpus]
def ndcg(rank, rel, k=10):
    dcg=sum((2**rel.get(d,0)-1)/np.log2(i+2) for i,d in enumerate(rank[:k]))
    ideal=sorted(rel.values(),reverse=True)[:k]
    idcg=sum((2**r-1)/np.log2(i+2) for i,r in enumerate(ideal))
    return dcg/idcg if idcg>0 else 0.0
def ev(S,name):
    nd=[]
    for i,qid in enumerate(qids):
        idx=np.argpartition(-S[i],10)[:10]; idx=idx[np.argsort(-S[i][idx])]
        nd.append(ndcg([corpus[j]["_id"] for j in idx], qrels[qid]))
    print(f"{name:34s} {np.mean(nd):.4f}")
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", cache_folder=r"D:\aris\models")
t=time.time()
TE = m.encode(tit, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
XE = m.encode(txt, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
QE = m.encode([qt[q] for q in qids], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
print("encode %.1fs"%(time.time()-t))
z=np.load(r"D:\aris\cache\minilm_scifact.npz"); QF, DF = z["QE"], z["DE"]
St = QE@TE.T; Sx = QE@XE.T; Sf = QF@DF.T
ev(St,"title-only"); ev(Sx,"text-only"); ev(Sf,"concat(full)")
def zq(S): return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
ev(zq(St)+zq(Sx), "z(title)+z(text)")
for w in [0.2,0.3,0.4,0.5,0.6,0.7]:
    ev(w*zq(St)+(1-w)*zq(Sx), f"w={w} z-title + z-text")
for w in [0.2,0.3,0.4,0.5,0.6,0.7]:
    ev(w*St+(1-w)*Sx, f"w={w} raw title+text")
# title repeated in concat
tr = m.encode([(d["title"]+" ")*2 + " " + d["text"][:2000] for d in corpus], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
ev(QE@tr.T, "title x2 + text")
