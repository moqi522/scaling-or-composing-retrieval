import urllib.request, urllib.parse, xml.etree.ElementTree as ET, sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
NS={"a":"http://www.w3.org/2005/Atom"}
def q(query, n=12, sort="relevance"):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": query, "start":0, "max_results":n, "sortBy": sort, "sortOrder":"descending"})
    for _ in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=40).read()
            break
        except Exception as e:
            print("retry", e); time.sleep(3)
    root = ET.fromstring(data)
    out=[]
    for e in root.findall("a:entry", NS):
        t = " ".join(e.find("a:title", NS).text.split())
        p = e.find("a:published", NS).text[:10]
        i = e.find("a:id", NS).text.split("/abs/")[-1]
        out.append((p,i,t))
    return out
if __name__ == "__main__":
    queries = [
      ('hybrid fusion', 'abs:"hybrid retrieval" AND (abs:"fusion" OR abs:"score")'),
      ('adaptive fusion', 'abs:"sparse" AND abs:"dense" AND abs:"retrieval" AND (abs:"adaptive" OR abs:"query-adaptive")'),
      ('chunking', 'abs:"chunking" AND abs:"retrieval" AND abs:"dense"'),
      ('qpp routing', 'abs:"query performance prediction" AND (abs:"retrieval" OR abs:"fusion")'),
      ('beir eval', 'abs:"BEIR" AND (abs:"re-evaluation" OR abs:"analysis" OR abs:"benchmark")'),
      ('rrf', 'abs:"reciprocal rank fusion"'),
    ]
    for name, qq in queries:
        print("="*10, name)
        try:
            for p,i,t in q(qq, 10):
                print(p, i, t[:150])
        except Exception as e:
            print("ERR", e)
        time.sleep(3)
