import json, time, numpy as np, os, torch, glob
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
D = Path(r"D:\aris\data\beir\scifact")
snap = glob.glob(r"D:\aris\models\models--sentence-transformers--all-MiniLM-L6-v2\snapshots\*")[0]
corpus = [json.loads(l) for l in open(D/"corpus.jsonl", encoding="utf-8")]
queries = [json.loads(l) for l in open(D/"queries.jsonl", encoding="utf-8")]
qrels = {}
for fn in (D/"qrels").glob("*.tsv"):
    for i,l in enumerate(open(fn, encoding="utf-8")):
        if i==0: continue
        q,d,r = l.strip().split("\t")
        if int(r)>0: qrels.setdefault(q,{})[d]=int(r)
qids=[q["_id"] for q in queries if q["_id"] in qrels]
qt={q["_id"]:q["text"] for q in queries}
docs=[(d["title"]+" "+d["text"])[:2000] for d in corpus]
def ndcg(rank, rel, k=10):
    dcg=sum((2**rel.get(d,0)-1)/np.log2(i+2) for i,d in enumerate(rank[:k]))
    ideal=sorted(rel.values(),reverse=True)[:k]
    idcg=sum((2**r-1)/np.log2(i+2) for i,r in enumerate(ideal))
    return dcg/idcg if idcg>0 else 0.0
def ev(S, name):
    nd=[]
    for i,qid in enumerate(qids):
        idx=np.argpartition(-S[i],10)[:10]; idx=idx[np.argsort(-S[i][idx])]
        nd.append(ndcg([corpus[j]["_id"] for j in idx], qrels[qid]))
    print(f"{name:36s} {np.mean(nd):.4f}")
    return np.mean(nd)
tok = AutoTokenizer.from_pretrained(snap)
mdl = AutoModel.from_pretrained(snap); mdl.eval()
@torch.no_grad()
def layer_embs(texts, bs=64, maxlen=256):
    outs=[]
    for i in range(0,len(texts),bs):
        b = tok(texts[i:i+bs], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
        h = mdl(**b, output_hidden_states=True).hidden_states  # tuple of (L+1) [B,T,H]
        mask = b["attention_mask"].unsqueeze(-1).float()
        pooled = [ (x*mask).sum(1)/mask.sum(1) for x in h ]
        outs.append(torch.stack(pooled,1).numpy())
    return np.concatenate(outs,0)  # [N, L+1, H]
t=time.time()
DE = layer_embs(docs); QE = layer_embs([qt[q] for q in qids])
print("shape", QE.shape, "elapsed %.1fs"%(time.time()-t))
np.savez(r"D:\aris\cache\minilm_layers_scifact.npz", QE=QE, DE=DE)
def norm(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
L=QE.shape[1]
scores=[]
for l in range(L):
    s = norm(QE[:,l]) @ norm(DE[:,l]).T
    scores.append(s)
    ev(s, f"layer {l}")
# z-scored score averaging of subsets
def zq(S): return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
Z=[zq(s) for s in scores]
# last + each layer
for l in range(L-1):
    ev((Z[l]+Z[L-1])/2, f"fusion layer {l} + {L-1}")
ev(sum(Z)/L, "all layers z-avg")
print("done")
