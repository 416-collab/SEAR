import json
import frv_common as C


def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{path}/{k}")
    else:
        yield path, o


def main():
    files = ["outputs/cser_frozen_vision/mosei/five_seed_summary.json",
             "outputs/mosei_crossfit/crossfit_summary.json",
             "outputs/mosei_crossfit/final_crossfit_diagnosis.json"]
    keep = ("val", "gain", "win", "decision", "diagnos", "pass", "fail")
    for f in files:
        p = C.ROOT / f
        print("==", f)
        if not p.exists():
            print("MISSING")
            continue
        for k, v in walk(json.load(open(p))):
            if any(t in k.lower() for t in keep) and not isinstance(v, list):
                print(f"  {k} = {v}")
    print("""
RULE (same as CH-SIMS): retain if mean validation MAE gain >= 0.001 and >= 2/3 seeds win.
MOSEI validation: gain 0.0025, 4/5 wins -> PASSES on validation alone.
Crossfit then FAILED and a TEST bootstrap flipped the decision -> test-based, not allowed.
FRAMING (pick ONE and state it in Methods):
 (a) B0 (0.5327 MAE / 0.7705 Acc2) = main MOSEI model; B0+vision (0.5285 / 0.7742) = EXPLORATORY
     side experiment; say crossfit disagreed with validation and no decision used test data.
 (b) Retain vision on MOSEI by the pre-declared rule and report 0.5285/0.7742.
Remove the sentence saying the residual 'did not satisfy validation criteria'.""")


if __name__ == "__main__":
    main()
