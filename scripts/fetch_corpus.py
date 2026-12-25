"""Download the RBI documents listed in data/sources.json and turn them into plain text.

    python scripts/fetch_corpus.py            # uses cached HTML in data/raw when present
    python scripts/fetch_corpus.py --refresh  # downloads everything again

RBI edits some pages in place, so text can change after the test set was written. The hash check at
the end tells you when that happens; `pytest tests/given` then shows whether any gold quote broke.
"""
import argparse
import hashlib
import html
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, DOCS = ROOT / "data" / "raw", ROOT / "data" / "docs"
HASHES = ROOT / "data" / "hashes.json"


def download(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def strip_tags(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def join_table_row(match: re.Match) -> str:
    """Keep a table row on one line ("UPI | T + 1 day | Rs 100 per day") so cells stay together."""
    cells = [strip_tags(c) for c in re.findall(r"(?is)<t[dh][^>]*>(.*?)</t[dh]>", match.group(0))]
    cells = [c for c in cells if c]
    if len(cells) < 2:
        return match.group(0)
    return "<p>" + html.escape(" | ".join(cells)) + "</p>"


def html_to_text(page: str) -> str:
    start = page.find("tableheader")
    if start == -1:
        raise ValueError("page layout changed: no 'tableheader' marker")
    page = page[page.find(">", start) + 1 :]
    page = re.sub(r"(?is)<(script|style).*?</\1>", "", page)
    page = re.sub(r"(?is)<tr\b(?:(?!<tr\b).)*?</tr>", join_table_row, page)
    page = re.sub(r"(?i)</(p|tr|div|li|h\d)>|<br\s*/?>", "\n", page)
    lines = [strip_tags(line) for line in page.split("\n")]
    text = "\n".join(line for line in lines if line)
    # Everything after the document is the site's year/month archive menu.
    menu = re.search(r"\n20\d\d\nAll Months", text)
    text = text[: menu.start()] if menu else text
    # Everything up to the PDF size, e.g. "( 776 kb )", is page furniture. That includes RBI's red
    # "Withdrawn with effect from ..." banner. It is dropped on purpose: it also appears on circulars
    # that RBI's 2025 authentication directions list as in force. See data/README.md.
    size = re.search(r"\(\s*[\d.]+\s*[km]b\s*\)", text[:1500], re.IGNORECASE)
    return text[size.end() :].strip() if size else text.strip()


def take_excerpt(text: str, source: dict) -> str:
    begin, end, cut = source["excerpt_begin"], source["excerpt_end"], source["excerpt_cut"]
    if begin:
        i = text.rindex(begin)  # last occurrence: the first one is the table of contents
        text = text[i : text.index(end, i)]
    if cut:
        i = text.rindex(cut[0])
        text = text[:i] + text[text.index(cut[1], i) :]
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--update-hashes", action="store_true", help="accept the current text")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    sources = json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))
    known = json.loads(HASHES.read_text(encoding="utf-8")) if HASHES.exists() else {}
    current, fetched = {}, set()
    for source in sources:
        raw = RAW / (re.search(r"Id=(\d+)", source["url"]).group(1) + ".html")
        if not raw.exists() or (args.refresh and raw not in fetched):
            raw.write_text(download(source["url"]), encoding="utf-8")
            time.sleep(1)  # be polite to a public website
        fetched.add(raw)
        text = take_excerpt(html_to_text(raw.read_text(encoding="utf-8")), source)
        (DOCS / f"{source['doc_id']}.txt").write_text(text, encoding="utf-8")
        digest = current[source["doc_id"]] = hashlib.sha256(text.encode()).hexdigest()
        changed = known.get(source["doc_id"]) not in (None, digest)
        flag = "  <-- CHANGED since the test set was written" if changed else ""
        print(f"{source['doc_id']:<20}{len(text.split()):>7} words{flag}")
    if args.update_hashes or not known:
        HASHES.write_text(json.dumps(current, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
