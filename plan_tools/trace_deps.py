"""Static dependency trace: for each entry script, the local modules it imports (recursively) and the results dirs it names."""
import ast, re, sys
from pathlib import Path
ROOTS = [Path("/dais/u/basan/hp_encoding_pipeline/paper_draft/figures"), Path("/dais/u/basan/hp_encoding_pipeline/alk_exact/scripts"),
         Path("/dais/u/basan/hp_encoding_pipeline/moth_encoding_pipeline"), Path("/dais/u/basan/hp_encoding_pipeline/tuckute_encoding_models"),
         Path("/dais/u/basan/hp_encoding_pipeline/LLM_Modularity"), Path("/dais/u/basan/hp_encoding_pipeline")]
def resolve(mod):
    parts = mod.split(".")
    for r in ROOTS:
        for cand in (r.joinpath(*parts).with_suffix(".py"), r.joinpath(*parts, "__init__.py")):
            if cand.exists(): return cand
    return None
def walk(f, seen):
    if f in seen: return
    seen.add(f)
    try: tree = ast.parse(f.read_text())
    except Exception: return
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else ([n.module] if isinstance(n, ast.ImportFrom) and n.module else [])
        for m in mods:
            g = resolve(m) or resolve(m.split(".")[0])
            if g: walk(g, seen)
for entry in sys.argv[1:]:
    seen = set(); walk(Path(entry), seen)
    names = set()
    for f in seen:
        t = f.read_text()
        names |= set(re.findall(r'(?:rdir|RESULTS\s*/)\(?\s*["\']([a-z_]+)["\']', t))
        names |= set(re.findall(r'results/([a-z_]+)', t))
    print(f"## {Path(entry).name}")
    print("  modules:", sorted(str(f).replace("/dais/u/basan/hp_encoding_pipeline/", "") for f in seen if f != Path(entry)))
    print("  results dirs named:", sorted(names))
