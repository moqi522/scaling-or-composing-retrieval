import json, time, numpy as np, os
from pathlib import Path
from rank_bm25 import BM25Okapi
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
split = "test" if "test" in qrels.get(queries[0]["_id"], {}) else None
# choose queries with qrels
qids = [q["_id"] for q in queries if q["_id"] in qrels]
print("docs", len(corpus), "queries", len(queries), "with qrels", len(qids))
t=time.time()
toks = [ (d["title"]+" "+d["text"]).lower().split() for d in corpus]
bm25 = BM25Okapi(toks)
qd = {q["_id"]: q for q in queries}
def ndcg(rank, rel, k=10):
    dcg = sum((2**rel.get(d,0)-1)/np.log2(i+2) for i,d in enumerate(rank[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2**r-1)/np.log2(i+2) for i,r in enumerate(ideal))
    return dcg/idcg if idcg>0 else 0
bm_ndcg=[]; bm_rank={}
for qid in qids:
    scores = bm25.get_scores(qd[qid]["text"].lower().split())
    idx = np.argsort(-scores)[:100]
    rank = [corpus[i]["_id"] for i in idx]
    bm_rank[qid]=rank
    bm_ndcg.append(ndcg(rank, qrels[qid]))
print("BM25 nDCG@10 %.4f  (%.1fs)" % (np.mean(bm_ndcg), time.time()-t))
t=time.time()
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", cache_folder=r"D:\aris\models")
docs = [ (d["title"]+" "+d["text"])[:2000] for d in corpus]
DE = model.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
QE = model.encode([qd[q]["text"] for q in qids], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
print("encode %.1fs" % (time.time()-t))
S = QE @ DE.T
d_ndcg=[]; d_rank={}
for i,qid in enumerate(qids):
    idx = np.argsort(-S[i])[:100]
    rank=[corpus[j]["_id"] for j in idx]; d_rank[qid]=rank
    d_ndcg.append(ndcg(rank, qrels[qid]))
print("Dense MiniLM nDCG@10 %.4f" % np.mean(d_ndcg))
# RRF
r_ndcg=[]
for qid in qids:
    sc={}
    for r,d in enumerate(bm_rank[qid]): sc[d]=sc.get(d,0)+1/(60+r+1)
    for r,d in enumerate(d_rank[qid]): sc[d]=sc.get(d,0)+1/(60+r+1)
    rank=[d for d,_ in sorted(sc.items(), key=lambda x:-x[1])[:10]]
    r_ndcg.append(ndcg(rank, qrels[qid]))
print("RRF nDCG@10 %.4f" % np.mean(r_ndcg))
