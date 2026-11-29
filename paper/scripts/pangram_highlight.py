#!/usr/bin/env python
"""Mark the passages Pangram flagged in the LaTeX source.

Reads a run directory written by pangram_check.py and wraps every window with
ai_assistance_score >= --threshold in  \\pangramon{} ... \\pangramoff{}  in the section
files. The macros (defined in main.tex) switch the text colour, so they work across
math, citations and paragraph breaks; set \\showpangramfalse in main.tex to hide them.

The script first removes any existing markers, so re-running it (or running it on a
newer results directory) replaces the old highlighting. --clear only removes them.

Usage (from cluster-ml/):
    venv/bin/python paper/scripts/pangram_highlight.py paper/pangram_out/<stamp>
    venv/bin/python paper/scripts/pangram_highlight.py paper/pangram_out/<stamp> --dry-run
    venv/bin/python paper/scripts/pangram_highlight.py --clear
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pangram_check as pc  # noqa: E402

PAPER = pc.PAPER
ON, OFF = r"\pangramon{}", r"\pangramoff{}"
MARK_RE = re.compile(r"\\pangram(?:on|off)\{\}")
TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")
PROTECTED_ARG_MACROS = ("cite", "citep", "citet", "citealt", "ref", "eqref", "label",
                        "includegraphics", "input", "include", "url", "begin", "end")


# ----------------------------------------------------------------------------- source analysis

def comment_spans(tex):
    for m in re.finditer(r"(?<!\\)%[^\n]*", tex):
        yield m.start(), m.end()


def math_spans(tex):
    pats = [r"(?<!\\)\$\$.*?(?<!\\)\$\$", r"(?<!\\)\$.*?(?<!\\)\$", r"\\\(.*?\\\)", r"\\\[.*?\\\]"]
    for env in pc.DISPLAY_ENVS:
        e = re.escape(env)
        pats.append(r"\\begin\{" + e + r"\}.*?\\end\{" + e + r"\}")
    for p in pats:
        for m in re.finditer(p, tex, re.S):
            yield m.start(), m.end()


def analyse(tex):
    """Return (protected mask, depth array, float spans, caption-arg spans)."""
    n = len(tex)
    prot = bytearray(n)

    def mark(s, e):
        prot[s:e] = b"\x01" * (e - s)

    for s, e in comment_spans(tex):
        mark(s, e)
    for s, e in math_spans(tex):
        mark(s, e)
    for m in re.finditer(r"\\[A-Za-z]+\*?", tex):  # command names
        mark(m.start(), m.end())
    for name in PROTECTED_ARG_MACROS:
        for s, e, _ in pc.macro_spans(tex, name):
            mark(s, e)

    floats, captions = [], []
    for k, env in enumerate(pc.FLOAT_ENVS):
        for s, e, _ in pc.env_spans(tex, env):
            floats.append((s, e))
            for cs, ce, _ in pc.macro_spans(tex[s:e], "caption"):
                captions.append((k, s + cs, s + ce))
    captions.sort(key=lambda c: c[1])  # document order (pangram_check.py since 2026-11-28)
    for name in pc.DROP_MACROS:
        if name in ("label", "includegraphics"):
            continue
        for s, e, _ in pc.macro_spans(tex, name):  # \suggestion etc. are not sent to Pangram
            mark(s, e)

    # grouping depth: braces and \begin/\end, outside comments
    depth = [0] * (n + 1)
    d = 0
    in_comment = False
    i = 0
    events = {}
    for m in re.finditer(r"\\begin\{[^}]*\}", tex):
        events[m.end() - 1] = +1
    for m in re.finditer(r"\\end\{[^}]*\}", tex):
        events[m.start()] = -1
    while i < n:
        depth[i] = d
        c = tex[i]
        if c == "\n":
            in_comment = False
        elif not in_comment:
            if c == "%" and (i == 0 or tex[i - 1] != "\\"):
                in_comment = True
            elif c == "\\" and i + 1 < n and tex[i + 1] in "{}%":
                depth[i + 1] = d
                i += 2
                continue
            elif c == "{":
                d += 1
            elif c == "}":
                d -= 1
            if i in events:
                d += events[i]
        i += 1
    depth[n] = d
    return prot, depth, floats, captions


def inside(spans, i):
    return any(sp[-2] <= i < sp[-1] for sp in spans)


def source_tokens(tex, prot, floats, captions, captions_item, by_env_type=False):
    """Eligible source tokens in the order they were sent to Pangram. Caption items
    from runs before 2026-11-28 grouped captions by float type (by_env_type=True)."""
    toks = []
    for m in TOKEN_RE.finditer(tex):
        s = m.start()
        if prot[s] or captions_item or inside(floats, s):
            continue
        toks.append((m.group().lower(), s, m.end()))
    if captions_item:
        order = sorted(captions, key=lambda c: (c[0], c[1])) if by_env_type else captions
        for _, cs, ce in order:
            toks += [(m.group().lower(), m.start(), m.end()) for m in TOKEN_RE.finditer(tex, cs, ce)
                     if not prot[m.start()]]
    return toks


# ----------------------------------------------------------------------------- spans

def line_bounds(tex, i):
    ls = tex.rfind("\n", 0, i) + 1
    le = tex.find("\n", i)
    le = len(tex) if le < 0 else le
    return ls, le


def balance(tex, depth, s, e, e_min=None):
    """Make s and e sit at the same grouping depth: first try pulling e back (not
    before e_min), otherwise move s back / e forward to enclose whole groups."""
    if e_min is not None and depth[e] != depth[s]:
        for j in range(e, e_min - 1, -1):
            if depth[j] == depth[s] and depth[e_min] == depth[s]:
                e = j
                break
    for _ in range(50):
        if depth[s] == depth[e]:
            return s, e
        if depth[s] > depth[e]:
            # walk back to the opening of s's group, then over a preceding \macro[opt]
            j, target = s, depth[s]
            while j > 0 and depth[j] >= target:
                j -= 1
            m = re.search(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?\s*$", tex[:j])
            s = m.start() if m else j
        else:
            j, target = e, depth[e]
            while j < len(tex) and depth[j] >= target:
                j += 1
            e = j
    return s, e


def window_spans(tex, toks, text, windows, threshold, analysis, quiet=False):
    prot, depth, floats, captions = analysis
    # align the analysed text's tokens to the eligible source tokens
    ttoks = [(m.group().lower(), m.start()) for m in TOKEN_RE.finditer(text)]
    sm = difflib.SequenceMatcher(None, [t for t, _ in ttoks], [t for t, *_ in toks], autojunk=False)
    t2s = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            t2s[a + k] = b + k
    tok_starts = [st for _, st in ttoks]

    def container(pos):
        for ci, (_, cs, ce) in enumerate(captions):
            if cs <= pos < ce:
                return ("cap", ci)
        return ("prose", sum(fe <= pos for _, fe in floats))

    spans, missed = [], 0
    for w in windows:
        if w.get("ai_assistance_score", 0) < threshold:
            continue
        idx = [k for k, st in enumerate(tok_starts) if w["start_index"] <= st < w["end_index"]]
        mapped = sorted(t2s[k] for k in idx if k in t2s)
        if len(mapped) < max(3, 0.3 * len(idx)):
            missed += 1
            if not quiet:
                print(f"  could not locate ({len(idx)} words): {' '.join(w['text'].split())[:100]}", file=sys.stderr)
            continue
        # a window can straddle two captions or a float; handle each container separately
        runs = {}
        for k in mapped:
            runs.setdefault(container(toks[k][1]), []).append(k)
        for cont, run in runs.items():
            lo = hi = None
            if cont[0] == "cap":
                _, cs, ce = captions[cont[1]]
                lo, hi = tex.index("{", cs) + 1, ce - 1
            s, e = toks[run[0]][1], toks[run[-1]][2]
            e_tok = e
            mapped_set = set(run)
            # extend to the start / end of the source line when nothing else on it was sent
            ls, le = line_bounds(tex, s)
            if not any(ls <= toks[k][1] < s for k in range(len(toks)) if k not in mapped_set):
                s_tok = s
                s = ls + (len(tex[ls:s]) - len(tex[ls:s].lstrip()))
                # don't extend out of the group the window starts in (e.g. past "\caption{")
                while s < s_tok and depth[s] != depth[s_tok]:
                    s += 1
            ls, le = line_bounds(tex, e)
            cm = re.search(r"(?<!\\)%", tex[e:le])
            le2 = e + cm.start() if cm else le
            if not any(e <= toks[k][1] < le2 for k in range(len(toks)) if k not in mapped_set):
                e = e + len(tex[e:le2].rstrip())
            if lo is not None:  # stay inside this caption's braces
                s, e = max(s, lo), min(e, hi)
            s, e = balance(tex, depth, s, e, e_min=min(e_tok, e))
            # never wrap a float from outside: split around it
            pieces = [(s, e)]
            for fs, fe in floats:
                new = []
                for ps, pe in pieces:
                    if ps < fs and fe <= pe:
                        new += [(ps, fs), (fe, pe)]
                    else:
                        new.append((ps, pe))
                pieces = new
            for ps, pe in pieces:
                seg = tex[ps:pe]
                if TOKEN_RE.search(seg):
                    ps2 = ps + (len(seg) - len(seg.lstrip()))
                    pe2 = ps + len(seg.rstrip())
                    ps2, pe2 = balance(tex, depth, ps2, pe2)
                    spans.append((ps2, pe2))
    return spans, missed


def merge(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# ----------------------------------------------------------------------------- main

def clear(path: Path):
    tex = path.read_text()
    new = MARK_RE.sub("", tex)
    if new != tex:
        path.write_text(new)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", type=Path)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true", help="print what would be marked; don't write")
    ap.add_argument("--clear", action="store_true", help="only remove existing markers")
    args = ap.parse_args()

    files = pc.included_files()
    if args.clear:
        for f in files:
            clear(f)
        print("markers removed")
        return
    if not args.run_dir:
        ap.error("run_dir is required unless --clear")

    results = json.loads((args.run_dir / "results.json").read_text())["items"]
    by_file = {}
    for it in results:
        if it.get("result"):
            stem, _, kind = it["id"].partition(":")
            by_file.setdefault(stem, []).append((kind == "captions", it["result"]))

    total_spans = total_missed = 0
    for f in files:
        if f.stem not in by_file:
            continue
        tex = MARK_RE.sub("", f.read_text())
        analysis = analyse(tex)
        spans = []
        for captions_item, res in by_file[f.stem]:
            orders = [False, True] if captions_item else [False]
            best = None
            for by_type in orders:
                toks = source_tokens(tex, analysis[0], analysis[2], analysis[3], captions_item, by_type)
                cand = window_spans(tex, toks, res["text"], res.get("windows", []), args.threshold, analysis,
                                    quiet=True)
                if best is None or cand[1] < best[2]:
                    best = (by_type, toks, cand[1])
            sp, missed = window_spans(tex, best[1], res["text"], res.get("windows", []), args.threshold, analysis)
            spans += sp
            total_missed += missed
        spans = merge(spans)
        total_spans += len(spans)
        new = tex
        for s, e in reversed(spans):
            new = new[:s] + ON + new[s:e] + OFF + new[e:]
        if args.dry_run:
            for s, e in spans:
                print(f"--- {f.name}:{tex.count(chr(10), 0, s) + 1}")
                print("    " + " ".join(tex[s:e].split())[:200])
        elif new != f.read_text():
            f.write_text(new)
        if spans:
            print(f"{f.name}: {len(spans)} highlighted passage(s)")
    print(f"total {total_spans} passages; {total_missed} flagged windows could not be located in the source")


if __name__ == "__main__":
    main()
