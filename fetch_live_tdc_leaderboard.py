import json
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

BASE = "https://tdcommons.ai"
OVERVIEW = "https://tdcommons.ai/benchmark/admet_group/overview/"


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cur_table = []
        self._cur_row = []
        self._cur_cell = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._in_table = True
            self._cur_table = []
        elif tag == "tr" and self._in_table:
            self._in_row = True
            self._cur_row = []
        elif tag in ("td", "th") and self._in_row:
            self._in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._in_cell:
            self._in_cell = False
            text = " ".join("".join(self._cur_cell).split())
            self._cur_row.append(text)
        elif tag == "tr" and self._in_row:
            self._in_row = False
            if self._cur_row:
                self._cur_table.append(self._cur_row)
        elif tag == "table" and self._in_table:
            self._in_table = False
            if self._cur_table:
                self.tables.append(self._cur_table)

    def handle_data(self, data):
        if self._in_cell:
            self._cur_cell.append(data)


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read().decode("utf-8", errors="ignore")


def main():
    html = fetch(OVERVIEW)
    links = sorted(set(re.findall(r'href=["\']([^"\']*admet_group/[^"\']+)["\']', html)))
    print("Found links:", len(links))
    out = {"overview_url": OVERVIEW, "endpoints": {}, "submission_snippet": ""}

    # Extract submission text from overview
    sub_m = re.search(r'(?is)(how to submit|submission|leaderboard).*?</(p|div|section)>', html)
    # Better: strip tags and grab section around submit
    plain = re.sub(r"<[^>]+>", " ", html)
    plain = " ".join(plain.split())
    idx = plain.lower().find("submit")
    if idx != -1:
        out["submission_snippet"] = plain[max(0, idx - 200): idx + 1500]

    for rel in links:
        if "overview" in rel:
            continue
        url = rel if rel.startswith("http") else (BASE + (rel if rel.startswith("/") else "/" + rel))
        try:
            page = fetch(url)
            title_m = re.search(r"<title>(.*?)</title>", page, re.S)
            h1_m = re.search(r"<h1[^>]*>(.*?)</h1>", page, re.S)
            tp = TableParser()
            tp.feed(page)
            # Find leaderboard table (usually has Rank / Model / Score or Contact)
            lb_tables = [t for t in tp.tables if len(t) >= 2]
            top5 = []
            headers = []
            for t in lb_tables:
                hdr = " ".join(t[0]).lower()
                if "rank" in hdr or "model" in hdr or "auroc" in hdr or "mae" in hdr or "spearman" in hdr or "auprc" in hdr or "contact" in hdr:
                    headers = t[0]
                    top5 = t[1:8]
                    break
            slug = rel.strip("/").split("/")[-1]
            out["endpoints"][slug] = {
                "url": url,
                "title": re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else "",
                "h1": re.sub(r"<[^>]+>", "", h1_m.group(1)).strip() if h1_m else "",
                "headers": headers,
                "top_rows": top5,
                "num_tables": len(tp.tables),
            }
            top1 = top5[0] if top5 else []
            print(f"{slug:24s} | {headers} | #1: {top1}")
        except Exception as e:
            print(f"ERR {url}: {e}")

    out_path = Path(__file__).parent / "live_tdc_admet_sota.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved to", out_path)


if __name__ == "__main__":
    main()
