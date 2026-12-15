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
 ('corpus-size', '(abs:"corpus size" OR abs:"index size" OR abs:"collection size" OR abs:"number of documents") AND abs:"retrieval" AND (abs:"dense" OR abs:"neural")'),
 ('scaling-ret', 'abs:"scaling" AND abs:"dense retrieval"'),
 ('curse-dense', '(abs:"hubness" OR abs:"curse of dimensionality") AND abs:"retrieval"'),
 ('size-degrade', '(abs:"distractor" OR abs:"large-scale") AND abs:"dense retrieval" AND abs:"performance"'),
 ('layer', '(abs:"layer-wise" OR abs:"intermediate layers" OR abs:"layerwise") AND (abs:"embedding" OR abs:"retrieval")'),
 ('title', 'abs:"title" AND abs:"dense retrieval" AND (abs:"field" OR abs:"weighting" OR abs:"contribution")'),
 ('ensemble', '(abs:"ensemble" OR abs:"rank fusion") AND abs:"dense retrieval"'),
 ('hard-neg-scale', 'abs:"corpus" AND abs:"scaling" AND abs:"retriever" AND abs:"zero-shot"'),
]
for name, qq in queries:
    print("="*10, name)
    try:
        for p,i,t in q(qq, 10): print(p, i, t[:170])
    except Exception as e: print("ERR", e)
    time.sleep(3)
