import urllib.request, urllib.parse, xml.etree.ElementTree as ET, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
NS={"a":"http://www.w3.org/2005/Atom"}
ids = ["2610.30612","2503.23013","2608.00183","2602.16974","2608.16586","2603.06976","2601.17339","2210.11934","2609.27688","2604.22661"]
url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
for e in root.findall("a:entry", NS):
    print("="*100)
    print(e.find("a:id", NS).text.split("/abs/")[-1], "|", " ".join(e.find("a:title", NS).text.split()))
    print("published", e.find("a:published", NS).text[:10])
    print(" ".join(e.find("a:summary", NS).text.split())[:1400])
