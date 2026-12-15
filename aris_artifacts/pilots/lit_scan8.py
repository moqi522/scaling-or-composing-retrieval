import urllib.request, urllib.parse, xml.etree.ElementTree as ET, time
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
 ('ens-dense', '(abs:"ensemble" AND abs:"dense retriever") OR (abs:"ensemble" AND abs:"bi-encoder")'),
 ('ens-retrieval', 'abs:"ensemble" AND abs:"retrieval" AND abs:"zero-shot"'),
 ('model-fusion', '(abs:"model soup" OR abs:"model merging") AND abs:"retrieval"'),
 ('rrf-dense', 'abs:"reciprocal rank fusion" AND abs:"dense"'),
 ('score-fusion', '(abs:"score fusion" OR abs:"score normalization") AND abs:"retrieval" AND abs:"dense"'),
 ('select-ret', '(abs:"select" OR abs:"selection") AND (abs:"retriever" OR abs:"embedding model") AND abs:"zero-shot"'),
 ('multi-embed', '(abs:"multiple" OR abs:"multiple embedding models") AND abs:"embedding" AND abs:"retrieval" AND abs:"combine"'),
 ('emb-ensemble', 'abs:"heterogeneous" AND abs:"retrieval" AND abs:"ensemble"'),
]
for name, qq in queries:
    print("="*10, name)
    try:
        for p,i,t in q(qq, 10): print(p, i, t[:170])
    except Exception as e: print("ERR", e)
    time.sleep(3)
