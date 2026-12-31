import ast, json, sys
import frv_common as C

LOG = C.ROOT / "logs" / "final_review"
LOG.mkdir(parents=True, exist_ok=True)
lines = []


def w(s=""):
    print(s)
    lines.append(str(s))


def describe(o, depth=0, maxd=4, name="root"):
    pad = "  " * depth
    t = type(o).__name__
    if isinstance(o, dict):
        w(f"{pad}{name}: dict[{len(o)}] keys={list(o.keys())[:15]}")
        if depth < maxd:
            for k in list(o.keys())[:6]:
                describe(o[k], depth + 1, maxd, str(k))
    elif isinstance(o, (list, tuple)):
        w(f"{pad}{name}: {t}[{len(o)}]")
        if o and depth < maxd:
            describe(o[0], depth + 1, maxd, "[0]")
    elif hasattr(o, "shape"):
        w(f"{pad}{name}: {t} shape={tuple(o.shape)}")
    else:
        w(f"{pad}{name}: {t} = {repr(o)[:80]}")


def sigs(path):
    p = C.ROOT / path
    if not p.exists():
        w(f"MISSING {path}")
        return
    tree = ast.parse(p.read_text(encoding="utf-8"))
    w(f"--- {path}")
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            w(f"def {n.name}({ast.unparse(n.args)})")
        elif isinstance(n, ast.ClassDef):
            w(f"class {n.name}")
            for m in n.body:
                if isinstance(m, ast.FunctionDef):
                    w(f"    def {m.name}({ast.unparse(m.args)})")


def main():
    w("== predictions.csv head")
    p = C.ROOT / "outputs/chsims_oof/frozen_vision_test/predictions.csv"
    if p.exists():
        w("".join(open(p).readlines()[:3]))
    else:
        w("MISSING " + str(p))
    for rel in ["outputs/chsims_semantic/qvr/seed_1.pt",
                "outputs/chsims_semantic/relations/seed_1_relations.pt"]:
        w(f"== {rel}")
        f = C.ROOT / rel
        if f.exists():
            try:
                describe(C.load_torch(f))
            except Exception as e:
                w(f"ERROR {e!r}")
        else:
            w("MISSING")
    for rel in ["outputs/chsims_semantic/qvr/qvr_summary.json",
                "outputs/cser_frozen_vision/mosei/five_seed_summary.json",
                "outputs/mosei_crossfit/crossfit_summary.json",
                "outputs/mosei_semantic_explanations/five_seed_semantic_summary.json"]:
        w(f"== {rel}")
        f = C.ROOT / rel
        if f.exists():
            describe(json.load(open(f)), maxd=3)
        else:
            w("MISSING")
    for rel in ["scripts/chsims_semantic_utils_frozen_v3.py",
                "scripts/build_chsims_final_qvr.py",
                "scripts/train_chsims_oof_vision_residual.py",
                "scripts/evaluate_chsims_deletion_faithfulness.py",
                "scripts/evaluate_mosei_semantic_seed.py",
                "data/loaders/mmsa_pickle.py",
                "models/bert_tav_regression.py"]:
        sigs(rel)
    w("== B0 checkpoints")
    for d in sorted((C.ROOT / "outputs/baseline_bert/chsims").glob("seed_*")):
        w(f"{d.name}: {[x.name for x in d.iterdir()][:10]}")
    out = LOG / "schema.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
