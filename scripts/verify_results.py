"""Integrity checks for the submitted repository (standard library only, runs in seconds).

    python scripts/verify_results.py

1. Every frozen result and figure still matches its SHA-256 in results/MANIFEST.sha256.
2. The headline numbers quoted in README.md match results/tables/*.csv.
3. Every relative link and image in the Markdown files points to an existing file.
4. Every `python <file>` command written in the Markdown files points to an existing script.
Exit code 0 means all checks passed.
"""
import csv
import glob
import hashlib
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
problems = []


def rel(*p):
    return os.path.join(ROOT, *p)


# 1 --------------------------------------------------------------- frozen outputs
def check_manifest():
    n = 0
    with open(rel("results", "MANIFEST.sha256"), encoding="utf8") as f:
        for line in f:
            digest, path = line.rstrip("\n").split("  ", 1)
            full = rel(path)
            if not os.path.exists(full):
                problems.append(f"missing frozen file: {path}")
                continue
            h = hashlib.sha256(open(full, "rb").read()).hexdigest()
            if h != digest:
                problems.append(f"changed since freezing: {path}")
            n += 1
    print(f"[1] manifest: {n} frozen files checked")


# 2 --------------------------------------------------------------- README numbers
def table(name, key_col=None):
    with open(rel("results", "tables", name), encoding="utf8") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    k = 0 if key_col is None else head.index(key_col)
    return {r[k]: dict(zip(head, r)) for r in body}


def check_readme_numbers():
    readme = open(rel("README.md"), encoding="utf8").read()
    main = table("main_comparison.csv")
    checks = []
    for model in ["BERT-CLS (scores from classifier)", "Aspect pooling, classification only", "Pointwise regression",
                  "RA (final, tuned)", "Pointwise regression, RoBERTa", "RA (final), RoBERTa"]:
        for col in ["rest_macro_f1", "lap_macro_f1", "dimRest_positivity_rank_acc", "dimLap_positivity_rank_acc",
                    "dimRest_opinion_strength_rank_acc", "dimLap_opinion_strength_rank_acc"]:
            checks.append((f"{model} / {col}", main[model][col]))
    pt = {}
    with open(rel("results", "tables", "paired_tests_final_model.csv"), encoding="utf8") as f:
        for r in csv.DictReader(f):
            pt[(r["a"], r["b"], r["test"], r["metric"], r["attribute"])] = r
    for test, attr in [("dim_rest_test", "positivity"), ("dim_lap_test", "positivity"),
                       ("dim_rest_test", "opinion_strength"), ("dim_lap_test", "opinion_strength")]:
        r = pt[("RA [BERT]", "Pointwise [BERT]", test, "rank_acc", attr)]
        checks.append((f"paired RA-pointwise {test} {attr}", f"{float(r['diff']):+.2f}"))
    abl = table("ablations.csv", "model")
    for m in ["labels only (no DimABSA pairs)", "no positivity ranking loss", "no opinion-strength ranking loss",
              "bottleneck (classifier sees only r)"]:
        checks.append((f"ablation {m}", abl[m]["dimRest_positivity_rank_acc"]))
    missing = [(k, v) for k, v in checks if v not in readme]
    for k, v in missing:
        problems.append(f"README does not show the saved value {v!r} ({k})")
    print(f"[2] README numbers: {len(checks) - len(missing)}/{len(checks)} found in README.md")


# 3/4 ------------------------------------------------------------ links and commands
def check_markdown():
    md_files = [p for p in glob.glob(rel("**", "*.md"), recursive=True)
                if "external" not in p and "Claude outputs" not in p]
    n_links = n_cmds = 0
    for md in md_files:
        text = open(md, encoding="utf8").read()
        base = os.path.dirname(md)
        for target in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'<img[^>]+src="([^"]+)"', text):
            if re.match(r"^(https?:|mailto:|#)", target):
                continue
            path = target.split("#")[0]
            n_links += 1
            if not os.path.exists(os.path.normpath(os.path.join(base, path))):
                problems.append(f"{os.path.relpath(md, ROOT)}: broken link {target}")
        for script in re.findall(r"python3? (?:-m pytest )?((?:src|scripts|demo|tests)/[\w/]+\.py)", text):
            n_cmds += 1
            if not os.path.exists(rel(script)):
                problems.append(f"{os.path.relpath(md, ROOT)}: command uses missing file {script}")
    print(f"[3] links: {n_links} relative links/images checked in {len(md_files)} Markdown files")
    print(f"[4] commands: {n_cmds} documented script paths checked")


if __name__ == "__main__":
    check_manifest()
    check_readme_numbers()
    check_markdown()
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nall checks passed")
