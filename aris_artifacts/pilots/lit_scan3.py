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
 ('tta-dense', 'abs:"test-time adaptation" AND abs:"dense retrieval"'),
 ('uda-dense', 'abs:"unsupervised domain adaptation" AND abs:"retrieval"'),
 ('domain-dense', 'abs:"domain shift" AND abs:"dense retrieval" AND (abs:"adaptation" OR abs:"zero-shot")'),
 ('centering', '(abs:"centering" OR abs:"mean subtraction" OR abs:"covariance") AND abs:"embedding" AND abs:"retrieval"'),
 ('transductive', 'abs:"transductive" AND abs:"retrieval" AND (abs:"query" OR abs:"document")'),
 ('length', 'abs:"length bias" AND abs:"dense retrieval"'),
 ('calibration', 'abs:"score calibration" AND abs:"retrieval"'),
 ('test-time', 'abs:"test-time" AND abs:"embedding" AND (abs:"adaptation" OR abs:"calibration") AND abs:"retrieval"'),
]
for name, qq in queries:
    print("="*10, name)
    try:
        for p,i,t in q(qq, 10): print(p, i, t[:170])
    except Exception as e: print("ERR", e)
    time.sleep(3)
