import hashlib, time
import frv_common as C

PATTERNS = ["scripts/*.py", "scripts/final_review/*.py", "models/*.py", "data/loaders/*.py",
            "metrics/*.py", "outputs/**/*.json", "outputs/**/predictions.csv",
            "outputs/**/*.pt", "outputs/**/*.pth", "outputs/**/*.ckpt"]
MAX_HASH = 3 * 1024 ** 3


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def main():
    files = set()
    for pat in PATTERNS:
        files.update(p for p in C.ROOT.glob(pat) if p.is_file())
    data = C.ROOT.parent / "CSER_DATA"
    if data.exists():
        files.update(p for p in data.rglob("*.pkl"))
    for pre in ["bert-base-chinese", "bert-base-uncased"]:
        files.update(p for p in C.ROOT.rglob("*") if p.is_file() and pre in str(p)
                     and p.suffix in (".bin", ".safetensors"))
    man = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "root": str(C.ROOT), "files": {}}
    for p in sorted(files):
        sz = p.stat().st_size
        man["files"][str(p)] = {"bytes": sz, "sha256": sha(p) if sz <= MAX_HASH else "skipped_too_large"}
    C.save_json(man, "manifest.json")
    print(len(files), "files hashed")


if __name__ == "__main__":
    main()
