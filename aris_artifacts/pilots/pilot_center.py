import json, time, numpy as np, os
from pathlib import Path
from sentence_transformers import SentenceTransformer
os.environ.setdefault("HF_ENDPOINT","https://hf-mirror.com")
D = Path(r"D:\aris\data\beir\scifact")
cache = Path(r"D:\aris\cache"); cache.mkdir(exist_ok=True)
corpus = [json.loads(l) for l in open(D/"corpus.jsonl", encoding="utf-8")]
queries = [json.loads(l) for l in open(D/"queries.jsonl", encoding="utf-8")]
qrels = {}
for fn in (D/"qrels").glob("*.tsv"):
    for i,l in enumerate(open(fn, encoding="utf-8")):
        if i==0: continue
        q,d,r = l.strip().split("\t")
        if int(r)>0: qrels.setdefault(q,{})[d]=int(r)
qids = [q["_id"] for q in queries if q["_id"] in qrels]
qtext = {q["_id"]: q["text"] for q in queries}
didx = {d["_id"]: i for i,d in enumerate(corpus)}
docs = [ (d["title"]+" "+d["text"])[:2000] for d in corpus]
def ndcg(rank, rel, k=10):
    dcg = sum((2**rel.get(d,0)-1)/np.log2(i+2) for i,d in enumerate(rank[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2**r-1)/np.log2(i+2) for i,r in enumerate(ideal))
    return dcg/idcg if idcg>0 else 0.0
def evaluate(S, qids, qrels, corpus, name):
    # S: (nq, ndocs)
    nd=[]
    for i,qid in enumerate(qids):
        idx = np.argpartition(-S[i], 10)[:10]
        idx = idx[np.argsort(-S[i][idx])]
        rank=[corpus[j]["_id"] for j in idx]
        nd.append(ndcg(rank, qrels[qid]))
    print(f"{name:38s} nDCG@10 = {np.mean(nd):.4f}")
    return np.mean(nd)
for mname, short in [("sentence-transformers/all-MiniLM-L6-v2","minilm"),("intfloat/e5-small-v2","e5small"),("BAAI/bge-small-en-v1.5","bgesmall")]:
    f = cache/f"{short}_scifact.npz"
    if f.exists():
        z=np.load(f); QE, DE = z["QE"], z["DE"]
    else:
        m = SentenceTransformer(mname, cache_folder=r"D:\aris\models")
        t=time.time()
        DE = m.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        QE = m.encode([qtext[q] for q in qids], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        print(short, "encode %.1fs" % (time.time()-t))
        np.savez(f, QE=QE, DE=DE)
    def norm(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
    S0 = QE @ DE.T
    evaluate(S0, qids, qrels, corpus, short+" raw")
    muD = DE.mean(0, keepdims=True)
    muQ = QE.mean(0, keepdims=True)
    evaluate(norm(QE-muD) @ norm(DE).T, qids, qrels, corpus, short+" q-center-by-docmean")
    evaluate(norm(QE) @ norm(DE-muD).T, qids, qrels, corpus, short+" d-center")
    evaluate(norm(QE-muD) @ norm(DE-muD).T, qids, qrels, corpus, short+" both-center")
    evaluate(norm(QE-muQ) @ norm(DE-muQ).T, qids, qrels, corpus, short+" both-center-qmean")
    # score z normalization: per query z-score over doc scores
    S = S0 - S0.mean(1,keepdims=True); S = S / (S.std(1,keepdims=True)+1e-9)
    evaluate(S, qids, qrels, corpus, short+" score-z")
    # asymmetric: subtract alpha * doc mean from query only (alpha grid)
    for a in [0.25,0.5,1.0]:
        evaluate(norm(QE - a*muD) @ DE.T, qids, qrels, corpus, short+f" q-center alpha={a}")
