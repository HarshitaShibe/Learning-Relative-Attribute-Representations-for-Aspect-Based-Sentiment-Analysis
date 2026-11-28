"""The Colab notebooks 02-04 and the preliminary notebook carry inline copies of the library so
that they run without the repository. This test fails as soon as a copy drifts from src/:
every function and class must be identical (docstrings ignored).

    python -m pytest tests/test_notebook_sync.py -q
"""
import ast
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COLAB = ["02_Main_Experiments_Colab.ipynb", "03_Component_Ablations_Colab.ipynb", "04_Robustness_Colab.ipynb"]
# module -> names to skip: data.py also holds the preliminary model's loader and dataset (load_all,
# ABSADataset, make_collate), which the relative-attribute notebooks replace with the ra_data versions
RA_MODULES = {"ra_data": (), "ra_model": (), "ra_engine": (), "ra_eval": (),
              "data": ("load_all", "ABSADataset", "make_collate")}
PRELIM_MODULES = {"data": (), "engine": (), "model": ()}


def _strip_docstrings(node):
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body \
                and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) \
                and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return ast.unparse(node)


def _defs(tree):
    return {n.name: _strip_docstrings(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def src_defs(module):
    with open(os.path.join(ROOT, "src", module + ".py"), encoding="utf8") as f:
        return _defs(ast.parse(f.read()))


def notebook_defs(path):
    out = {}
    for cell in json.load(open(path, encoding="utf8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "\n".join(l for l in "".join(cell["source"]).splitlines() if not l.lstrip().startswith(("!", "%")))
        try:
            out.update(_defs(ast.parse(code)))
        except SyntaxError:
            continue
    return out


def _check(nb_path, modules):
    nb = notebook_defs(nb_path)
    problems = []
    for mod, skip in modules.items():
        for name, code in src_defs(mod).items():
            if name in skip:
                continue
            if name not in nb:
                problems.append(f"{mod}.{name} missing")
            elif nb[name] != code:
                problems.append(f"{mod}.{name} differs")
    assert not problems, f"{os.path.basename(nb_path)} out of sync with src/: {problems}"


def test_colab_notebooks_match_src():
    for nb in COLAB:
        _check(os.path.join(ROOT, "notebooks", nb), RA_MODULES)


def test_preliminary_notebook_matches_src():
    _check(os.path.join(ROOT, "notebooks", "preliminary", "Label_Ranking_Baseline_Colab.ipynb"), PRELIM_MODULES)


if __name__ == "__main__":
    test_colab_notebooks_match_src()
    test_preliminary_notebook_matches_src()
    print("notebooks are in sync with src/")
