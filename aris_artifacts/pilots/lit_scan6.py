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
 ('beir-llmjudge', 'abs:"BEIR" AND (abs:"LLM" OR abs:"large language model") AND (abs:"relevance" OR abs:"judgment" OR abs:"evaluation")'),
 ('qrel-incomplete', '(abs:"incomplete judgments" OR abs:"unjudged" OR abs:"pooling") AND abs:"retrieval" AND abs:"evaluation"'),
 ('llm-judge-ir', '(abs:"LLM-as-a-judge" OR abs:"LLM judge" OR abs:"LLM-based relevance") AND abs:"retrieval"'),
 ('re-eval', '(abs:"re-evaluation" OR abs:"re-evaluate" OR abs:"reevaluate") AND abs:"retrieval" AND abs:"benchmark"'),
 ('eval-valid', 'abs:"evaluation" AND abs:"validity" AND abs:"retrieval" AND abs:"benchmark"'),
 ('beir-analysis', 'abs:"BEIR" AND (abs:"bias" OR abs:"limitation" OR abs:"problem")'),
 ('cross-encoder-judge', 'abs:"cross-encoder" AND (abs:"relevance judgment" OR abs:"qrels")'),
 ('pool-bias', 'abs:"pool" AND abs:"bias" AND abs:"retrieval"'),
]
for name, qq in queries:
    print("="*10, name)
    try:
        for p,i,t in q(qq, 10): print(p, i, t[:170])
    except Exception as e: print("ERR", e)
    time.sleep(3)
