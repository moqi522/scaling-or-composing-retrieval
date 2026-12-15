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
 ('conformal-ret', 'abs:"conformal" AND (abs:"retrieval" OR abs:"retriever")'),
 ('conformal-rag', 'abs:"conformal" AND abs:"RAG"'),
 ('adaptive-k', '(abs:"adaptive" OR abs:"dynamic") AND (abs:"top-k" OR abs:"retrieval depth" OR abs:"number of retrieved") AND abs:"retrieval"'),
 ('budget', '(abs:"budget" OR abs:"context size") AND abs:"retrieval-augmented" AND (abs:"adaptive" OR abs:"allocate")'),
 ('recall-guarantee', '(abs:"recall guarantee" OR abs:"distribution-free") AND abs:"retrieval"'),
 ('selective-ret', '(abs:"selective retrieval" OR abs:"when to retrieve" OR abs:"adaptive retrieval")'),
 ('coverage-ret', 'abs:"coverage" AND abs:"top-k" AND abs:"retrieval"'),
 ('qpp-adaptive', 'abs:"query performance prediction" AND abs:"adaptive"'),
]
for name, qq in queries:
    print("="*10, name)
    try:
        for p,i,t in q(qq, 10): print(p, i, t[:170])
    except Exception as e: print("ERR", e)
    time.sleep(3)
