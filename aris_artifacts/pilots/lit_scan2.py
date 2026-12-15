import urllib.request, urllib.parse, xml.etree.ElementTree as ET, sys, io, time
NS={"a":"http://www.w3.org/2005/Atom"}
def q(query, n=10):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": query, "start":0, "max_results":n, "sortBy": "relevance", "sortOrder":"descending"})
    for _ in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=40).read(); break
        except Exception as e:
            print("retry", e); time.sleep(3)
    root = ET.fromstring(data); out=[]
    for e in root.findall("a:entry", NS):
        out.append((e.find("a:published", NS).text[:10], e.find("a:id", NS).text.split("/abs/")[-1], " ".join(e.find("a:title", NS).text.split())))
    return out
queries = [
 ('tta', 'abs:"test-time" AND abs:"retrieval" AND (abs:"dense" OR abs:"embedding")'),
 ('whitening', '(abs:"whitening" OR abs:"anisotropy") AND abs:"retrieval" AND abs:"embedding"'),
 ('selective', '(abs:"selective reranking" OR abs:"calibration" OR abs:"confidence") AND abs:"reranker"'),
 ('late', 'abs:"late interaction" AND (abs:"BEIR" OR abs:"zero-shot")'),
 ('hardneg', '(abs:"false negative" OR abs:"hard negative") AND abs:"dense retrieval"'),
 ('contam', '(abs:"contamination" OR abs:"leakage") AND abs:"retrieval" AND abs:"benchmark"'),
 ('rerank', 'abs:"reranking" AND abs:"retrieval" AND abs:"zero-shot"'),
 ('dim', '(abs:"Matryoshka" OR abs:"embedding dimension" OR abs:"quantization") AND abs:"retrieval"'),
]
for name, qq in queries:
    print("="*10, name)
    try:
        for p,i,t in q(qq, 10): print(p, i, t[:160])
    except Exception as e: print("ERR", e)
    time.sleep(3)
