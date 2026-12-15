import json, time, urllib.request, numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
D = Path(r"D:\aris\data\beir\scifact")
corpus=[json.loads(l) for l in open(D/"corpus.jsonl",encoding="utf-8")]
queries=[json.loads(l) for l in open(D/"queries.jsonl",encoding="utf-8")]
qrels={}
for fn in (D/"qrels").glob("*.tsv"):
    for i,l in enumerate(open(fn,encoding="utf-8")):
        if i==0: continue
        q,d,r=l.strip().split("\t")
        if int(r)>0: qrels.setdefault(q,{})[d]=int(r)
qids=[q["_id"] for q in queries if q["_id"] in qrels]; qt={q["_id"]:q["text"] for q in queries}
z=np.load(r"D:\aris\cache\minilm_scifact.npz"); QE, DE = z["QE"], z["DE"]
def ndcg(rank, rel, k=10):
    dcg=sum((2**rel.get(d,0)-1)/np.log2(i+2) for i,d in enumerate(rank[:k]))
    ideal=sorted(rel.values(),reverse=True)[:k]
    idcg=sum((2**r-1)/np.log2(i+2) for i,r in enumerate(ideal))
    return dcg/idcg if idcg>0 else 0.0
def ev(S, idxs, name):
    nd=[]
    for i in idxs:
        s=S[i]; cand=np.argpartition(-s,10)[:10]; cand=cand[np.argsort(-s[cand])]
        nd.append(ndcg([corpus[j]["_id"] for j in cand], qrels[qids[i]]))
    print(f"{name:30s} {np.mean(nd):.4f}"); return np.mean(nd)
def gen(prompt, max_tokens=100):
    payload={"model":"qwen2.5:3b","prompt":prompt,"stream":False,"options":{"num_predict":max_tokens,"temperature":0.0}}
    req=urllib.request.Request("http://localhost:11434/api/generate", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read()).get("response","").strip()
N=60; idxs=list(range(N))
S0 = QE@DE.T
ev(S0, idxs, "baseline(all cached)")
t=time.time(); exps=[]; hydes=[]
for i in idxs:
    q=qt[qids[i]]
    p1=f"Given a search query, write 3 alternative search queries with the same meaning. Output only the queries, one per line.\nQuery: {q}\n"
    exps.append(gen(p1, 90))
    p2=f"Write a short factual passage (2 sentences) that would answer the following query. Do not repeat the query.\nQuery: {q}\nPassage:"
    hydes.append(gen(p2, 90))
print("gen %.1fs"%(time.time()-t))
json.dump({"idxs":idxs,"exp":exps,"hyde":hydes}, open(r"D:\aris\cache\scifact_gen60.json","w"))
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", cache_folder=r"D:\aris\models")
def enc(texts): return m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
# expansion: average of query + 3 expansions embeddings
E_all=[]; H_all=[]
for i in idxs:
    lines=[l.strip() for l in exps[i].split("\n") if l.strip()][:3]
    E_all.append([qt[qids[i]]]+lines)
    H_all.append(hydes[i])
flat=[x for row in E_all for x in row]
EE=enc(flat); HEE=enc(H_all)
k=0; ExQ=[]; ExOnly=[]
for row in E_all:
    v=EE[k:k+len(row)]; k+=len(row)
    ExQ.append(v.mean(0)); ExOnly.append(v[1:].mean(0))
ExQ=np.array(ExQ); ExOnly=np.array(ExOnly)
ExQ/=np.linalg.norm(ExQ,axis=1,keepdims=True); ExOnly/=np.linalg.norm(ExOnly,axis=1,keepdims=True); HEE/=np.linalg.norm(HEE,axis=1,keepdims=True)
def sub(S): return S[idxs]
ev(sub(ExQ@DE.T), idxs, "query+3 expansions avg")
ev(sub(ExOnly@DE.T), idxs, "3 expansions only")
ev(sub(HEE@DE.T), idxs, "HyDE passage only")
for a in [0.3,0.5,0.7]:
    qe = QE[idxs]*a + HEE*(1-a); qe/=np.linalg.norm(qe,axis=1,keepdims=True)
    ev(qe@DE.T, idxs, f"query*{a} + hyde*{1-a:.1f}")
# rank fusion original + expansion
Sexp = sub(ExOnly@DE.T); Sorig = S0[idxs]
rrf=np.zeros_like(Sorig)
for row_i in range(len(idxs)):
    for S,src in [(Sorig,"o"),(Sexp,"e")]:
        order=np.argsort(-S[row_i])[:100]
        for r,j in enumerate(order): rrf[row_i,j]+=1/(60+r+1)
ev(rrf, idxs, "RRF(original, expansions)")
