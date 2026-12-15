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
 ('perturb', '(abs:"perturbation" OR abs:"perturbed") AND abs:"retrieval" AND (abs:"dense" OR abs:"neural")'),
 ('typo', '(abs:"typo" OR abs:"misspelling") AND abs:"retrieval"'),
 ('robust-ret', 'abs:"robustness" AND abs:"dense retrieval"'),
 ('query-var', '(abs:"query variation" OR abs:"query paraphrase" OR abs:"query reformulation") AND abs:"robustness"'),
 ('query-robust', 'abs:"robust" AND abs:"query" AND abs:"retriever"'),
 ('rank-stab', '(abs:"rank stability" OR abs:"ranking stability") AND abs:"retrieval"'),
 ('negation', 'abs:"negation" AND abs:"retrieval"'),
]
for name, qq in queries:
    print("="*10, name)
    try:
        for p,i,t in q(qq, 10): print(p, i, t[:170])
    except Exception as e: print("ERR", e)
    time.sleep(3)
