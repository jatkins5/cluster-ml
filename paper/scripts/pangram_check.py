#!/usr/bin/env python
"""Run the paper's prose and figure/table captions through Pangram's AI-text detector.

What gets sent
    Every file \\input in main.tex (in order, skipping commented-out inputs), as plain text:
      * <section>        body prose; floats, display math, \\suggestion/\\todo/\\stale removed
      * <section>:captions   the \\caption{} text of that file's figures and tables
    LaTeX comments are stripped first, so commented-out appendix text is never sent.
    Citations and cross-references are resolved from main.bbl / main.aux (build the paper first).

API key (never pass it on the command line; it would end up in shell history and `ps`)
    1. Environment variable PANGRAM_API_KEY, or
    2. the file ~/.config/pangram/api_key (override with --key-file), which must be
       readable only by you:  chmod 600 ~/.config/pangram/api_key
    The key is sent only in the x-api-key header over HTTPS and is never printed or saved.

Usage (from cluster-ml/, with the venv python)
    venv/bin/python paper/scripts/pangram_check.py --dry-run   # extract text + cost estimate, no API call
    venv/bin/python paper/scripts/pangram_check.py             # asks before spending credits
    venv/bin/python paper/scripts/pangram_check.py --yes       # no prompt

Output goes to paper/pangram_out/ (gitignored): the extracted text, the raw API results,
and report.md with per-section scores and the windows Pangram flagged.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import time
from datetime import datetime
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
API = "https://text.external-api.pangram.com"
USD_PER_100_WORDS = 0.05      # Pangram 4.1 list price; the bulk endpoint is 20% off
BULK_DISCOUNT = 0.20
DEFAULT_KEY_FILE = Path.home() / ".config" / "pangram" / "api_key"

FLOAT_ENVS = ("figure", "figure*", "table", "table*")
DISPLAY_ENVS = ("equation", "equation*", "align", "align*", "eqnarray", "eqnarray*",
                "gather", "gather*", "multline", "multline*", "displaymath")
DROP_MACROS = ("suggestion", "todo", "stale", "label", "includegraphics", "figplaceholder")


# ----------------------------------------------------------------------------- LaTeX -> text

def strip_comments(tex: str) -> str:
    """Remove % comments (unescaped), keeping the newline. A line that was only a
    comment disappears entirely so it doesn't create a spurious paragraph break."""
    out = []
    for line in tex.splitlines():
        m = re.search(r"(?<!\\)%", line)
        if m:
            if not line[: m.start()].strip():
                continue
            line = line[: m.start()]
        out.append(line)
    return "\n".join(out)


def braced(tex: str, i: int) -> int:
    """Given tex[i] == '{', return the index just past the matching '}'."""
    assert tex[i] == "{", tex[i : i + 20]
    depth = 0
    j = i
    while j < len(tex):
        c = tex[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise ValueError("unbalanced braces")


def macro_spans(tex: str, name: str):
    """Yield (start, end, [args]) for every \\name[opt]{arg}{arg}... occurrence."""
    for m in re.finditer(r"\\" + re.escape(name) + r"(?![A-Za-z])\*?", tex):
        j = m.end()
        args = []
        while True:
            k = j
            while k < len(tex) and tex[k] in " \t":
                k += 1
            if k < len(tex) and tex[k] == "[":
                j = tex.index("]", k) + 1
                continue
            if k < len(tex) and tex[k] == "{":
                e = braced(tex, k)
                args.append(tex[k + 1 : e - 1])
                j = e
                continue
            break
        yield m.start(), j, args


def remove_macros(tex: str, name: str) -> str:
    for s, e, _ in reversed(list(macro_spans(tex, name))):
        tex = tex[:s] + tex[e:]
    return tex


def env_spans(tex: str, env: str):
    pat = re.compile(r"\\begin\{" + re.escape(env) + r"\}(.*?)\\end\{" + re.escape(env) + r"\}", re.S)
    return [(m.start(), m.end(), m.group(1)) for m in pat.finditer(tex)]


def load_refs():
    """Label -> number from main.aux; cite key -> 'Author et al. (Year)' parts from main.bbl."""
    labels, cites = {}, {}
    aux = PAPER / "main.aux"
    bbl = PAPER / "main.bbl"
    if aux.exists():
        for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux.read_text()):
            labels[m.group(1)] = m.group(2)
    if bbl.exists():
        for chunk in bbl.read_text().split("\\bibitem")[1:]:
            m = re.match(r"\[\\protect\\citeauthoryear", chunk)
            if not m:
                continue
            j, args = m.end(), []
            for _ in range(3):  # {full authors}{short authors}{year}
                e = braced(chunk, j)
                args.append(chunk[j + 1 : e - 1])
                j = e
            key = re.match(r"\]\{([^}]*)\}", chunk[j:])
            if key:
                author = re.sub(r"[{}]", "", args[1]).replace("~", " ").replace("\\&", "and")
                year = "n.d." if args[2] == "nd" else args[2]
                cites[key.group(1)] = (author.strip(), year)
    return labels, cites


def resolve_citations(tex: str, cites) -> str:
    def fmt(keys, paren):
        parts = []
        for k in (k.strip() for k in keys.split(",")):
            a, y = cites.get(k, (k, "n.d."))
            parts.append(f"{a} {y}" if paren else f"{a} ({y})")
        return "; ".join(parts)

    for name, paren in (("citep", True), ("cite", True), ("citealt", True), ("citet", False)):
        for s, e, args in reversed(list(macro_spans(tex, name))):
            text = fmt(args[-1], paren) if args else ""
            tex = tex[:s] + (f"({text})" if paren and name != "citealt" else text) + tex[e:]
    return tex


def resolve_refs(tex: str, labels) -> str:
    for name in ("eqref", "ref"):
        for s, e, args in reversed(list(macro_spans(tex, name))):
            num = labels.get(args[0], "?") if args else "?"
            tex = tex[:s] + (f"({num})" if name == "eqref" else num) + tex[e:]
    return tex


def to_text(tex: str) -> str:
    from pylatexenc.latex2text import LatexNodes2Text, MacroTextSpec, get_default_latex_context_db

    db = get_default_latex_context_db().filter_context(keep_categories=None)
    db.add_context_category("paper", prepend=True, macros=[
        MacroTextSpec("tsc", simplify_repl="t_sc"),
        MacroTextSpec("rfive", simplify_repl="r_500"),
        MacroTextSpec("mfive", simplify_repl="M_500"),
        MacroTextSpec("median", simplify_repl="median"),
        MacroTextSpec("centering", simplify_repl=""),
        MacroTextSpec("texttt", simplify_repl="%s"),
    ])
    text = LatexNodes2Text(latex_context=db, math_mode="text", strict_latex_spaces=True).latex_to_text(tex)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    # one paragraph per line, as in the PDF (the source has hard line breaks inside paragraphs)
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paras if p)


def extract_file(path: Path, labels, cites):
    tex = strip_comments(path.read_text())
    tex = resolve_citations(tex, cites)
    tex = resolve_refs(tex, labels)

    captions = []  # (position, text), sent in document order
    for env in FLOAT_ENVS:
        for s, e, body in env_spans(tex, env):
            for cs, _, args in macro_spans(body, "caption"):
                if args:
                    captions.append((s + cs, args[-1]))
    captions = [c for _, c in sorted(captions)]
    for env in FLOAT_ENVS + DISPLAY_ENVS:
        for s, e, _ in reversed(env_spans(tex, env)):
            tex = tex[:s] + tex[e:]
    for name in DROP_MACROS:
        tex = remove_macros(tex, name)
    # section headings become their own lines
    for name in ("section", "subsection", "subsubsection", "paragraph"):
        for s, e, args in reversed(list(macro_spans(tex, name))):
            tex = tex[:s] + ("\n\n" + args[-1] + "\n\n" if args else "") + tex[e:]

    prose = to_text(tex)
    caps = "\n\n".join(to_text(remove_macros(c, "label")) for c in captions)
    return prose, caps


def included_files():
    main = strip_comments((PAPER / "main.tex").read_text())
    out = []
    for m in re.finditer(r"\\(?:input|include)\{([^}]*)\}", main):
        p = PAPER / m.group(1)
        if p.suffix != ".tex":
            p = p.with_suffix(".tex")
        out.append(p)
    return out


def build_items():
    labels, cites = load_refs()
    if not labels or not cites:
        print("warning: main.aux / main.bbl missing or empty; refs and citations will be unresolved",
              file=sys.stderr)
    items = []
    for path in included_files():
        prose, caps = extract_file(path, labels, cites)
        if nwords(prose) >= 20:  # skip files that are only a heading
            items.append({"id": path.stem, "text": prose})
        if caps.strip():
            items.append({"id": f"{path.stem}:captions", "text": caps})
    return items


def nwords(s: str) -> int:
    return len(s.split())


# ----------------------------------------------------------------------------- API key

def load_api_key(key_file: Path) -> str:
    key = os.environ.get("PANGRAM_API_KEY", "").strip()
    if key:
        return key
    if not key_file.exists():
        sys.exit(f"No API key: set PANGRAM_API_KEY or create {key_file} (chmod 600).")
    mode = key_file.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        sys.exit(f"Refusing to read {key_file}: it is accessible by other users. "
                 f"Run: chmod 600 {key_file}")
    if key_file.stat().st_uid != os.getuid():
        sys.exit(f"Refusing to read {key_file}: not owned by you.")
    try:
        key_file.resolve().relative_to(PAPER.parent)
        sys.exit(f"Refusing to read {key_file}: keep the key file outside the repository.")
    except ValueError:
        pass
    key = key_file.read_text().strip()
    if not key:
        sys.exit(f"{key_file} is empty.")
    return key


# ----------------------------------------------------------------------------- Pangram API

class Pangram:
    def __init__(self, key: str):
        import requests
        self.s = requests.Session()
        self.s.headers.update({"x-api-key": key, "Content-Type": "application/json"})

    def _req(self, method, path, **kw):
        for attempt in range(6):
            r = self.s.request(method, API + path, timeout=60, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 401:
                sys.exit("Pangram rejected the API key (401).")
            if r.status_code == 402:
                sys.exit("Pangram says the account has insufficient credits (402).")
            if not r.ok:
                # the body is from the server; it never contains our key
                sys.exit(f"Pangram API error {r.status_code} on {method} {path}: {r.text[:500]}")
            return r.json()
        sys.exit(f"Pangram API kept failing on {method} {path} (rate limit / server error).")

    def run_bulk(self, items, poll=3.0, timeout=1800):
        sub = self._req("POST", "/bulk", json={"items": items})
        if sub.get("failed_items"):
            print("items rejected at submission:", json.dumps(sub["failed_items"], indent=1), file=sys.stderr)
        bid = sub["bulk_id"]
        print(f"submitted bulk job {bid} ({sub.get('total_items')} items)")
        t0 = time.time()
        while True:
            st = self._req("GET", f"/bulk/{bid}")
            if st.get("status") in ("succeeded", "failed", "partial"):
                break
            if time.time() - t0 > timeout:
                sys.exit(f"timed out waiting for bulk job {bid}; results stay available for 48 h")
            print(f"  {st.get('status')}: {st.get('succeeded', 0)}/{st.get('total_items')} done", end="\r")
            time.sleep(poll)
        print(f"\nbulk job {st.get('status')}: {st.get('succeeded')} succeeded, {st.get('failed')} failed")
        results, off = [], 0
        while True:
            page = self._req("GET", f"/bulk/{bid}/results", params={"offset": off, "limit": 1000})
            results += page.get("items", [])
            off += 1000
            if off >= page.get("total_items", 0):
                break
        return bid, st, results


# ----------------------------------------------------------------------------- report

def write_report(path: Path, items, results, threshold: float):
    by_id = {it["id"]: it for it in items}
    lines = ["# Pangram results", "", f"Generated {datetime.now():%Y-%m-%d %H:%M}.", "",
             "| Item | Words | Prediction | AI | AI-assisted | Human |",
             "|---|---:|---|---:|---:|---:|"]
    flagged = []
    tot_w = tot_ai = tot_aa = 0.0
    for r in sorted(results, key=lambda r: r.get("index", 0)):
        res = r.get("result") or {}
        iid = r.get("id")
        w = nwords(by_id.get(iid, {}).get("text", ""))
        if not res:
            lines.append(f"| {iid} | {w} | {r.get('stage')} {r.get('error') or ''} | | | |")
            continue
        ai, aa, hu = res.get("fraction_ai", 0), res.get("fraction_ai_assisted", 0), res.get("fraction_human", 0)
        tot_w += w; tot_ai += ai * w; tot_aa += aa * w
        lines.append(f"| {iid} | {w} | {res.get('prediction_short', res.get('headline', ''))} "
                     f"| {ai:.0%} | {aa:.0%} | {hu:.0%} |")
        for win in res.get("windows", []):
            if win.get("ai_assistance_score", 0) >= threshold:
                flagged.append((iid, win))
    if tot_w:
        lines += ["", f"Word-weighted over the paper: {tot_ai / tot_w:.0%} AI, "
                      f"{tot_aa / tot_w:.0%} AI-assisted."]
    lines += ["", f"## Windows with ai_assistance_score >= {threshold}", ""]
    if not flagged:
        lines.append("None.")
    for iid, win in flagged:
        lines += [f"### {iid}: {win.get('label')} (score {win.get('ai_assistance_score', 0):.2f}, "
                  f"{win.get('confidence')} confidence)", "", "> " + win.get("text", "").replace("\n", "\n> "), ""]
    path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="extract text and estimate cost; no API call")
    ap.add_argument("--yes", action="store_true", help="don't ask for confirmation before spending credits")
    ap.add_argument("--only", nargs="+", metavar="ID", help="send only these item ids (e.g. 6_results 6_results:captions)")
    ap.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    ap.add_argument("--threshold", type=float, default=0.5, help="window score to list in the report (default 0.5)")
    ap.add_argument("--out", type=Path, default=PAPER / "pangram_out")
    args = ap.parse_args()

    items = build_items()
    if args.only:
        missing = set(args.only) - {it["id"] for it in items}
        if missing:
            sys.exit(f"unknown item ids: {sorted(missing)}; available: {[it['id'] for it in items]}")
        items = [it for it in items if it["id"] in args.only]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / stamp
    out.mkdir(parents=True, exist_ok=True)
    for it in items:
        (out / f"{it['id'].replace(':', '__')}.txt").write_text(it["text"] + "\n")

    total = sum(nwords(it["text"]) for it in items)
    for it in items:
        print(f"  {it['id']:<28} {nwords(it['text']):>6} words")
    est = total / 100 * USD_PER_100_WORDS
    print(f"  {'total':<28} {total:>6} words  ->  about ${est * (1 - BULK_DISCOUNT):.2f} "
          f"via bulk (${est:.2f} at list price)")
    print(f"extracted text written to {out}")

    if args.dry_run:
        return
    key = load_api_key(args.key_file)
    if not args.yes:
        if input("Send to Pangram and spend credits? [y/N] ").strip().lower() != "y":
            print("aborted")
            return

    bid, status, results = Pangram(key).run_bulk(items)
    (out / "results.json").write_text(json.dumps({"bulk_id": bid, "status": status, "items": results}, indent=1))
    write_report(out / "report.md", items, results, args.threshold)
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
