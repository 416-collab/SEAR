import ast
import gc
import hashlib
import json
import math
import pickle
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch as mock_patch

import numpy as np

from statistics_core import (
    analyze,synthetic_checks,ranking
)

assert __debug__

DEST = Path(__file__).resolve().parent
ROOT = Path.cwd()
BASE = ROOT/"outputs/cross_arch_audit"

MODE = sys.argv[1]

assert MODE in ["check","verify","test","stats"]

PROTOCOL = (
    BASE/"protocol_candidate_20261228_100403"
    /"protocol.json"
)

EXPECTED = (
    "f72f77b6b6c0116c594645388ccd167ff"
    "0f9b323ace7f62c5ec709fb39c651aa"
)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for b in iter(
            lambda:f.read(8*1024*1024),b""
        ):
            h.update(b)

    return h.hexdigest()


def save(path,obj):

    path = Path(path)
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(obj,indent=2,allow_nan=False)
    )

    tmp.replace(path)


assert sha(PROTOCOL)==EXPECTED

P = json.loads(PROTOCOL.read_text())

EXEC = {
    name:sha(DEST/name)
    for name in [
        "full_runner.py",
        "statistics_core.py",
        "launch.sh"
    ]
}

MARKER = DEST/"executable_lock.json"

if MODE=="check":

    import torch
    import transformers
    import sklearn
    import scipy
    import easydict
    import einops
    import pynvml

    print("DEPENDENCIES: PASS")
    print("Torch:",torch.__version__)
    print("Transformers:",transformers.__version__)
    print("SciPy:",scipy.__version__)
    print("SQLite:",sqlite3.sqlite_version)

    synthetic_checks()

    print("NO REAL TEST DATA ACCESSED")
    sys.exit(0)

if MODE in ["test","stats"]:

    lock = json.loads(MARKER.read_text())

    assert lock["status"]=="VERIFIED"
    assert lock["protocol_sha256"]==EXPECTED
    assert lock["executables"]==EXEC
    assert lock["validation_records"]==54

if MODE=="test":

    assert sys.argv[2]=="APPROVED_SEAR_FULL_TEST"

if MODE=="verify" and MARKER.exists():

    lock = json.loads(MARKER.read_text())

    assert lock["status"]=="VERIFIED"
    assert lock["executables"]==EXEC
    assert lock["protocol_sha256"]==EXPECTED
    assert lock["validation_records"]==54

    print("EXISTING EXECUTABLE LOCK: PASS")
    sys.exit(0)

if MODE=="stats":

    complete = json.loads(
        (DEST/"inference_complete.json").read_text()
    )

    assert complete["executables"]==EXEC
    assert complete["status"]=="COMPLETE"
    assert complete["jobs"]==27

    db = sqlite3.connect(
        f"file:{DEST/'results.sqlite'}?mode=ro",
        uri=True
    )

    report = analyze(db)

    save(
        DEST/"scientific_summary.json",
        report
    )

    db.close()

    print("SCIENTIFIC STATISTICAL ANALYSIS: COMPLETE")
    sys.exit(0)

# Check all previously locked source files.

for path,digest in (
    P["source_and_record_fingerprints"].items()
):

    assert sha(path)==digest,path

print("PROTOCOL AND SOURCE INTEGRITY: PASS")

SPLIT = "valid" if MODE=="verify" else "test"

SEM = BASE/"semantic_pilot_20261227_233411"
IG = BASE/"ig_av_pilot_20261228_003645"
REF = BASE/"ig_refinement_20261228_005938"

source = (IG/"pilot.py").read_text()

cuts = [
    n.lineno
    for n in ast.parse(source).body
    if isinstance(n,ast.Assign)
    and any(
        isinstance(t,ast.Name)
        and t.id=="results"
        for t in n.targets
    )
]

assert len(cuts)==1

# Isolate reused implementation namespace.

G = {
    "__file__":str(DEST/"full_runner.py"),
    "__name__":"sear_verified_inference"
}

exec(
    compile(
        "\n".join(source.splitlines()[:cuts[0]-1]),
        str(IG/"pilot.py"),
        "exec"
    ),
    G
)

torch = G["torch"]
predict = G["predict"]
evaluate_variants = G["evaluate_variants"]
repeat = G["repeat"]
load_model = G["load_model"]
gamescores = G["gamescores"]

TOL = G["TOL"]

G["OUT"] = DEST
G["ACTIVE_SPLIT"] = SPLIT


def extract(source,name):

    nodes = [
        n for n in ast.parse(source).body
        if isinstance(n,ast.FunctionDef)
        and n.name==name
    ]

    assert len(nodes)==1,name

    return ast.get_source_segment(
        source,nodes[0]
    )


def replace_once(source,before,after):

    assert source.count(before)==1,before

    return source.replace(before,after,1)


# Extend verified semantic functions to
# all eligible rows.

sem_src = (SEM/"pilot.py").read_text()

s = extract(sem_src,"read_cache")

s = replace_once(
    s,
    'c["splits"]["valid"]',
    'c["splits"][ACTIVE_SPLIT]'
)

exec(s,G)

s = extract(sem_src,"build_cohort")

s = replace_once(
    s,
    'f"{ds}_validation_cohort.json"',
    'f"{ds}_{ACTIVE_SPLIT}_cohort.json"'
)

boundary = "    assert len(eligible) >= PILOT_SAMPLES"

assert s.count(boundary)==1

s = s.split(boundary)[0]+"    return accepted\n"

exec(s,G)

s = extract(sem_src,"text_pilot")

s = replace_once(
    s,
    "    coalitions = []",
    '''    if not row["coalition_eligible"]:

        return {
            "id":row["id"],
            "nodes":row["nodes"],
            "prediction":original,
            "operator_effects":e.tolist(),
            "deletion_effect":effects[:,3].tolist(),
            "mu":mu.tolist(),
            "scores":{
                "a":a.tolist(),
                "occlusion":np.abs(e[:,0]).tolist(),
                "r":r
            },
            "coalition_predictions":None
        }

    coalitions = []'''
)

exec(s,G)

# Preserve verified refined IG implementation.

I = P["baselines"]["integrated_gradients"]

G["ORDERS"] = I["orders"]
G["GRAD_BATCH"] = 4

G["RULES"] = {
    k:I[k]
    for k in [
        "completeness_atol",
        "completeness_rtol",
        "node_stability_atol",
        "node_stability_rtol"
    ]
}

G["QUAD"] = {
    n:np.polynomial.legendre.leggauss(n)
    for n in I["orders"]
}

s = extract(
    (REF/"refine.py").read_text(),
    "refined_ig"
)

s = replace_once(
    s,
    '''    assert abs(
        y0[0] - old_diag["baseline_prediction"]
    ) <= TOL''',
    '''    if old_diag["baseline_prediction"] is not None:

        assert abs(
            y0[0] - old_diag["baseline_prediction"]
        ) <= TOL'''
)

s = replace_once(
    s,
    'old_diag["64"]["absolute_residual"]',
    'old_diag.get("64",{}).get("absolute_residual")'
)

exec(s,G)


class SEAREndpointMismatch(RuntimeError):
    pass


def install_endpoint_recovery(src,g):

    observed = {}

    def capture(y0,y1,diag):

        observed.clear()

        observed.update({
            "baseline":float(y0),
            "endpoint":float(y1),
            "expected_baseline":(
                None
                if diag["baseline_prediction"] is None
                else float(diag["baseline_prediction"])
            ),
            "expected_original":
                float(diag["original_prediction"]),
            "tolerance":float(g["TOL"])
        })

    g["_sear_capture_endpoints"] = capture
    g["_SEAREndpointMismatch"] = SEAREndpointMismatch

    def one(s,before,after):
        assert s.count(before)==1,before
        return s.replace(before,after,1)

    src = one(
        src,
        "    y1, _ = gradients([1.0])",
        """    y1, _ = gradients([1.0])

    _sear_capture_endpoints(y0[0],y1[0],old_diag)"""
    )

    src = one(
        src,
        """        assert abs(
            y0[0] - old_diag["baseline_prediction"]
        ) <= TOL""",
        """        if not abs(
            y0[0] - old_diag["baseline_prediction"]
        ) <= TOL:
            raise _SEAREndpointMismatch("baseline")"""
    )

    src = one(
        src,
        """    assert abs(
        y1[0] - old_diag["original_prediction"]
    ) <= TOL""",
        """    if not abs(
        y1[0] - old_diag["original_prediction"]
    ) <= TOL:
        raise _SEAREndpointMismatch("original")"""
    )

    exec(
        compile(src,"<primary_refined_ig>","exec"),
        g
    )

    primary = g["refined_ig"]

    # Construct an identical IG function,
    # changing ONLY the cuDNN backend flag.

    tree = ast.parse(src)

    flags = [
        kw
        for node in ast.walk(tree)
        if isinstance(node,ast.Call)
        and ast.unparse(node.func)
            =="torch.backends.cudnn.flags"
        for kw in node.keywords
        if kw.arg=="enabled"
        and isinstance(kw.value,ast.Constant)
        and kw.value.value is False
    ]

    assert len(flags)==1,(
        "Unexpected cuDNN context structure"
    )

    flags[0].value = ast.Constant(value=True)

    ast.fix_missing_locations(tree)

    exec(
        compile(tree,"<cudnn_recovery_ig>","exec"),
        g
    )

    alternate = g["refined_ig"]

    torch = g["torch"]

    def recovered(*args,**kwargs):

        observed.clear()

        try:
            return primary(*args,**kwargs)

        except SEAREndpointMismatch as exc:

            initial = dict(observed)
            initial["failed_endpoint"] = str(exc)

            model = args[1]
            mod = args[3]

            print(
                "IG ENDPOINT RECOVERY REQUIRED:",
                mod,
                json.dumps(initial),
                flush=True
            )

            assert not any(
                m.training for m in model.modules()
            ), "Model must initially be in eval mode"

            recurrent = [
                m for m in model.modules()
                if isinstance(
                    m,
                    (
                        torch.nn.LSTM,
                        torch.nn.GRU,
                        torch.nn.RNN
                    )
                )
            ]

            for m in recurrent:

                assert (
                    m.num_layers==1
                    or float(m.dropout)==0
                ), "Active recurrent dropout prohibited"

            states = [
                (m,m.training)
                for m in recurrent
            ]

            try:

                # cuDNN RNN backward requires its
                # recurrent training execution path.
                # No optimizer, parameter update,
                # or dropout activation.

                for m,_ in states:
                    m.training = True

                observed.clear()

                result = alternate(*args,**kwargs)

                final = dict(observed)

            except SEAREndpointMismatch as retry_error:

                print(
                    "RECOVERY ENDPOINT FAILED:",
                    json.dumps(observed),
                    flush=True
                )

                raise RuntimeError(
                    "Original endpoint tolerance "
                    "still not satisfied"
                ) from retry_error

            finally:

                for m,state in states:
                    m.training = state

            assert not any(
                m.training for m in model.modules()
            )

            assert abs(
                final["endpoint"]
                -final["expected_original"]
            )<=g["TOL"]

            if final["expected_baseline"] is not None:

                assert abs(
                    final["baseline"]
                    -final["expected_baseline"]
                )<=g["TOL"]

            result["endpoint_recovery"] = {
                "status":"PASS",
                "backend":"cudnn_enabled",
                "original_failure":initial,
                "recovered_endpoints":final,
                "recurrent_modules":len(recurrent),
                "tolerance_unchanged":True
            }

            print(
                "IG ENDPOINT RECOVERY: PASS",
                mod,
                json.dumps(final),
                flush=True
            )

            return result

    g["refined_ig"] = recovered

    print("ENDPOINT RECOVERY IMPLEMENTATION: READY")


install_endpoint_recovery(s,G)


# Extract the original SEAR A/V operators.

av_source = (
    ROOT/"scripts/build_av_evidence_cache.py"
).read_text()

for function in [
    "make_segments",
    "neighbor_replacement",
    "make_perturbations",
    "reliability"
]:

    exec(extract(av_source,function),G)

segments_fn = G["make_segments"]


def compact_delete(x,length,start,end):

    assert 0<=start<end<=length
    assert end-start<length

    remaining = torch.cat([
        x[:start],x[end:length]
    ])

    new_length = len(remaining)

    result = x.clone()

    result[:new_length] = remaining
    result[new_length:length] = 0

    assert torch.equal(
        result[length:],x[length:]
    )

    return result,new_length


# Independent deletion control.

x = torch.tensor([
    [1.],[2.],[3.],[4.],
    [99.],[98.]
])

y,l = compact_delete(x,4,1,3)

assert l==2

assert torch.equal(
    y,torch.tensor([
        [1.],[4.],[0.],[0.],
        [99.],[98.]
    ])
)

print("TAIL PRESERVATION UNIT TEST: PASS")


def subset(ds,mod,ids):

    return sorted(
        ids,
        key=lambda sid:(
            hashlib.sha256(
                f"SEAR-v1|{ds}|{mod}|{sid}".encode()
            ).hexdigest(),
            sid
        )
    )[:I["maximum_utterances_per_dataset_modality"]]


ids = [str(i) for i in range(500)]

assert subset("sims","text",ids)==subset(
    "sims","text",ids[::-1]
)

assert len(
    subset("sims","text",ids)
)==200

print("DETERMINISTIC SELECTION UNIT TEST: PASS")


def load_records(path):

    result = {}

    for line in path.read_text().splitlines():

        if not line.strip():
            continue

        r = json.loads(line)

        k = (r["model"],r["dataset"],r["seed"])

        assert k not in result

        result[k] = r

    assert len(result)==27

    return result


OLD_SEM = load_records(
    SEM/"pilot_results.jsonl"
)

OLD_IG = load_records(
    IG/"ig_av_results.jsonl"
)

OLD_REF = load_records(
    REF/"refinement_results.jsonl"
)

identity = {
    (r["model"],r["dataset"],r["seed"]):r
    for r in P["checkpoints"]
}

assert len(identity)==27

db = sqlite3.connect(
    DEST/"results.sqlite"
)

db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA synchronous=FULL")

db.execute("""
    CREATE TABLE IF NOT EXISTS metadata (
        name TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
""")

db.execute("""
    CREATE TABLE IF NOT EXISTS records (
        split TEXT NOT NULL,
        model TEXT NOT NULL,
        dataset TEXT NOT NULL,
        seed INTEGER NOT NULL,
        utterance_id TEXT NOT NULL,
        payload TEXT NOT NULL,
        base_seconds REAL NOT NULL,
        ig_seconds REAL NOT NULL,
        PRIMARY KEY (
            split,model,dataset,seed,utterance_id
        )
    )
""")

for k,v in [
    ("protocol_sha256",EXPECTED),
    ("executables",json.dumps(EXEC,sort_keys=True))
]:

    old = db.execute(
        "SELECT value FROM metadata WHERE name=?",
        (k,)
    ).fetchone()

    if old is None:

        db.execute(
            "INSERT INTO metadata VALUES (?,?)",
            (k,v)
        )

    else:

        assert old[0]==v

db.commit()


def signature(path):

    s = Path(path).stat()

    return (
        s.st_dev,s.st_ino,s.st_size,
        s.st_mtime_ns,s.st_ctime_ns
    )


def open_dataset(ds):

    info = P["dataset_fingerprints"][ds]
    path = Path(info["path"])

    sig = signature(path)

    assert path.stat().st_size==info["size"]
    assert path.stat().st_mtime_ns==info["mtime_ns"]

    if MODE=="test":

        print("HASHING DATASET:",ds,flush=True)

        assert sha(path)==info["expected_sha256"]

    original_load = pickle.load

    def checked_load(f,*args,**kwargs):

        obj = original_load(f,*args,**kwargs)

        d = obj[SPLIT]

        for mod in ["audio","vision"]:

            raw = d.get(mod+"_lengths")

            if raw is None:
                continue

            lengths = np.asarray(raw).reshape(-1)

            assert len(lengths)==len(d[mod])
            assert np.isfinite(lengths).all()
            assert np.all(lengths==np.floor(lengths))
            assert np.all(lengths>=1)
            assert np.all(lengths<=d[mod].shape[1])

        return obj

    with mock_patch(
        "pickle.load",
        side_effect=checked_load
    ):

        dataset = G["MMSAPickleDataset"](
            path,SPLIT
        )

    assert signature(path)==sig

    assert len(set(dataset.ids))==len(dataset)
    assert np.isfinite(dataset.labels).all()

    for mod in ["audio","vision"]:

        x = getattr(dataset,mod)

        for i in range(0,len(dataset),32):

            assert np.isfinite(
                x[i:i+32]
            ).all()

    assert np.isin(
        dataset.text_bert[:,1,:],[0,1]
    ).all()

    return dataset,path,sig


def control_predictions(name,model,item):

    t = item["text_bert"]
    a = item["audio"]
    v = item["vision"]

    al = int(item["audio_length"].item())
    vl = int(item["vision_length"].item())

    az = a.clone()
    vz = v.clone()
    at = a.clone()
    vt = v.clone()

    az[:al] = 0
    vz[:vl] = 0
    at[al:] = 0
    vt[vl:] = 0

    aa = torch.stack([
        a,az,a,az,torch.zeros_like(a),at,a
    ])

    vv = torch.stack([
        v,v,vz,vz,torch.zeros_like(v),v,vt
    ])

    values = predict(
        name,model,
        repeat(t,7),aa,vv,
        item["audio_length"].repeat(7),
        item["vision_length"].repeat(7)
    )

    keys = [
        "full",
        "audio_zero_prefix",
        "vision_zero_prefix",
        "joint_av_zero_prefix",
        "joint_av_full_tensor_zero",
        "audio_zero_tail",
        "vision_zero_tail"
    ]

    return {
        k:float(v)
        for k,v in zip(keys,values)
    }


def av_evidence(name,model,item,mod,original):

    x = item[mod]

    length = int(
        item[mod+"_length"].item()
    )

    segments = segments_fn(length,4)

    if len(segments)<2:
        return None

    n = len(segments)

    def evaluate(variants,lengths):

        predictions = []

        for i in range(0,len(variants),8):

            y = evaluate_variants(
                name,model,item,mod,
                torch.stack(variants[i:i+8]),
                torch.tensor(
                    lengths[i:i+8],
                    dtype=torch.long
                )
            )

            predictions.extend(y.tolist())

        return np.asarray(
            predictions,dtype=float
        )

    variants,mapping = G["make_perturbations"](
        x,length,segments
    )

    variants = list(variants)

    lengths = [length]*len(variants)

    deleted = []
    deleted_lengths = []

    for _,start,end in segments:

        z,l = compact_delete(
            x,length,start,end
        )

        deleted.append(z)
        deleted_lengths.append(l)

    preds = evaluate(
        [x]+variants+deleted,
        [length]+lengths+deleted_lengths
    )

    assert abs(preds[0]-original)<=TOL

    # Use the unperturbed prediction from the
    # same batched evaluation.

    base = preds[0]

    effects = (
        base-preds[1:1+3*n]
    ).reshape(n,3)

    deletion = base-preds[1+3*n:]

    expected_mapping = [
        (j,operator)
        for j,_,_ in segments
        for operator in ["zero","mean","neighbor"]
    ]

    assert mapping==expected_mapping

    coalition = []

    for mask in range(2**n):

        z = x.clone()

        for j,(_,start,end) in enumerate(segments):

            if not mask&(1<<j):
                z[start:end] = 0

        assert torch.equal(
            z[length:],x[length:]
        )

        coalition.append(z)

    p = evaluate(
        coalition,[length]*len(coalition)
    )

    assert abs(p[-1]-original)<=TOL

    shap,lime = gamescores(p,n)

    scores = {
        "a":np.median(
            np.abs(effects),axis=1
        ).tolist(),
        "r":[
            G["reliability"](e)
            for e in effects
        ],
        "occlusion":[
            abs(original-p[(2**n-1)^(1<<j)])
            for j in range(n)
        ],
        "shapley":np.abs(shap).tolist(),
        "lime":np.abs(lime).tolist()
    }

    return {
        "geometry":[
            [int(start),int(end)]
            for _,start,end in segments
        ],
        "operator_effects":effects.tolist(),
        "deletion_effect":deletion.tolist(),
        "mu":np.median(effects,axis=1).tolist(),
        "scores":scores,
        "coalition_predictions":p.tolist()
    }


def evaluate_one(
    name,ds,model,item,row,tokenizer,chosen
):

    start = time.monotonic()

    c = control_predictions(
        name,model,item
    )

    original = c["full"]

    result = {
        "id":item["id"],
        "label":float(item["label"].item()),
        "prediction":original,
        "controls":c,
        "text":None,
        "audio":None,
        "vision":None
    }

    if row is not None:

        r = G["text_pilot"](
            name,ds,model,item,row,tokenizer
        )

        assert abs(
            r["prediction"]-original
        )<=TOL

        r["geometry"] = r["nodes"]

        result["text"] = r

    for mod in ["audio","vision"]:

        result[mod] = av_evidence(
            name,model,item,mod,original
        )

    base_seconds = time.monotonic()-start
    start = time.monotonic()

    for mod in chosen:

        r = result[mod]

        assert r is not None

        if mod=="text":

            groups = [
                tokens
                for _,_,tokens in r["nodes"]
            ]

            baseline = None

        else:

            groups = [
                list(range(a,b))
                for a,b in r["geometry"]
            ]

            baseline = r["coalition_predictions"][0]

        refined = G["refined_ig"](
            name,model,item,mod,groups,
            {
                "baseline_prediction":baseline,
                "original_prediction":original
            }
        )

        r["ig"] = refined
        r["scores"]["ig"] = refined["scores"]

    return (
        result,
        base_seconds,
        time.monotonic()-start
    )


def close(a,b,label):

    assert np.allclose(
        np.asarray(a,dtype=float),
        np.asarray(b,dtype=float),
        atol=1e-4,
        rtol=1e-3
    ),label


def verify_reference(result,key):

    sid = result["id"]

    sr = next(
        r for r in OLD_SEM[key]["samples"]
        if r["id"]==sid
    )

    ir = next(
        r for r in OLD_IG[key]["samples"]
        if r["id"]==sid
    )

    rr = next(
        r for r in OLD_REF[key]["samples"]
        if r["id"]==sid
    )

    close(
        result["prediction"],
        sr["prediction"],
        "prediction mismatch"
    )

    for mod in ["text","audio","vision"]:

        current = result[mod]
        old = sr if mod=="text" else ir[mod]

        for method in [
            "a","r","occlusion","shapley","lime"
        ]:

            close(
                current["scores"][method],
                old["scores"][method],
                mod+" "+method
            )

        if mod=="text":

            close(
                current["operator_effects"],
                old["operator_effects"],
                "text operators"
            )

            close(
                current["deletion_effect"],
                old["deletion_effect"],
                "text deletion"
            )

            close(
                current["mu"],
                old["mu"],"text signed"
            )

        else:

            close(
                current["deletion_effect"],
                [
                    s["deletion_effect"]
                    for s in old["segments"]
                ],
                mod+" deletion"
            )

            close(
                current["mu"],
                [s["mu"] for s in old["segments"]],
                mod+" signed"
            )

        close(
            current["coalition_predictions"],
            old["coalition_predictions"],
            mod+" coalitions"
        )

        close(
            current["ig"]["scores"],
            rr[mod]["scores"],
            mod+" refined IG"
        )

        assert current["ig"]["status"]==rr[mod]["status"]
        assert current["ig"]["points"]==rr[mod]["points"]


start = time.monotonic()
jobs = 0

for ds in P["datasets"]:

    dataset,path,sig = open_dataset(ds)

    print(
        "\nDATASET:",ds,SPLIT,len(dataset),
        flush=True
    )

    cfg = G["R"]["settings_for"](
        "self_mm",ds
    )

    tokenizer = G["AutoTokenizer"].from_pretrained(
        cfg["pretrained"],
        local_files_only=True
    )

    cohort = G["build_cohort"](
        ds,dataset,tokenizer
    )

    nodes = {
        r["id"]:r for r in cohort
    }

    assert len(nodes)==len(cohort)

    ids = {
        sid:i for i,sid in enumerate(dataset.ids)
    }

    eligible_ids = {
        "text":[
            r["id"] for r in cohort
            if r["coalition_eligible"]
        ]
    }

    for mod in ["audio","vision"]:

        lengths = getattr(
            dataset,mod+"_lengths"
        )

        eligible_ids[mod] = [
            sid for i,sid in enumerate(dataset.ids)
            if len(
                segments_fn(int(lengths[i]),4)
            )>=2
        ]

    subsets = {
        mod:subset(ds,mod,values)
        for mod,values in eligible_ids.items()
    }

    sets = {
        mod:set(values)
        for mod,values in subsets.items()
    }

    if MODE=="test":

        selection = {
            "dataset":ds,
            "total_samples":len(dataset),
            "aligned_text":len(cohort),
            "eligible":{
                k:len(v)
                for k,v in eligible_ids.items()
            },
            "ig_subsets":subsets
        }

        selection_path = (
            DEST/f"{ds}_test_selection.json"
        )

        if selection_path.exists():

            assert json.loads(
                selection_path.read_text()
            )==selection

        else:

            save(selection_path,selection)

        timing = db.execute(
            """SELECT AVG(base_seconds),
                      AVG(ig_seconds)
               FROM records
               WHERE split='valid'
               AND dataset=?""",
            (ds,)
        ).fetchone()

        assert all(
            x is not None for x in timing
        )

        estimate = (
            timing[0]*len(dataset)*9
            +timing[1]/3
            *sum(map(len,subsets.values()))*9
        )

        print(
            "APPROXIMATE DATASET HOURS:",
            round(estimate/3600,2)
        )

    for name in P["models"]:

        for seed in P["seeds"]:

            key = (name,ds,seed)

            assert signature(path)==sig

            checkpoint = Path(
                identity[key]["path"]
            )

            assert checkpoint.stat().st_size==identity[key]["size"]

            if MODE=="verify":

                selected = [
                    r["id"]
                    for r in OLD_SEM[key]["samples"]
                ]

                assert len(selected)==2
                assert len(set(selected))==2

                for sid in selected:

                    assert nodes[sid]["coalition_eligible"]

            else:

                selected = list(dataset.ids)

            done = {
                r[0] for r in db.execute(
                    """SELECT utterance_id FROM records
                       WHERE split=? AND model=?
                       AND dataset=? AND seed=?""",
                    (SPLIT,name,ds,seed)
                )
            }

            assert done.issubset(set(selected))

            pending = [
                sid for sid in selected
                if sid not in done
            ]

            print(
                "\nJOB:",*key,
                "DONE:",len(done),
                "PENDING:",len(pending),
                flush=True
            )

            # Validate actual frozen checkpoint bytes,
            # including when resuming.

            assert sha(checkpoint)==identity[key]["sha256"]

            if not pending:

                jobs += 1
                continue

            free = int(
                subprocess.check_output(
                    [
                        "nvidia-smi","-i","0",
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits"
                    ],
                    text=True
                ).strip()
            )

            print("GPU 0 FREE MEMORY:", free, "MiB", flush=True)

            assert free>=16384, (
                f"Insufficient GPU memory: {free} MiB; "
                "minimum required: 16384 MiB"
            )

            model,ck_hash = load_model(
                name,ds,seed,dataset
            )

            assert ck_hash==identity[key]["sha256"]

            job_start = time.monotonic()

            for j,sid in enumerate(pending,1):

                item = dataset[ids[sid]]

                chosen = (
                    ["text","audio","vision"]
                    if MODE=="verify"
                    else [
                        mod for mod in sets
                        if sid in sets[mod]
                    ]
                )

                row,base_s,ig_s = evaluate_one(
                    name,ds,model,item,
                    nodes.get(sid),tokenizer,
                    chosen
                )

                if MODE=="verify":

                    verify_reference(row,key)

                    print(
                        "REFERENCE PASS:",sid,
                        "BASE SEC:",round(base_s,2),
                        "IG SEC:",round(ig_s,2),
                        flush=True
                    )

                with db:

                    db.execute(
                        """INSERT INTO records
                           VALUES (?,?,?,?,?,?,?,?)""",
                        (
                            SPLIT,name,ds,seed,sid,
                            json.dumps(
                                row,allow_nan=False
                            ),
                            base_s,ig_s
                        )
                    )

                if j%25==0 or j==len(pending):

                    elapsed = time.monotonic()-job_start

                    eta = elapsed/j*(len(pending)-j)

                    print(
                        "PROGRESS:",*key,
                        f"{len(done)+j}/{len(selected)}",
                        "ROUGH REMAINING HOURS:",
                        round(eta/3600,2),
                        flush=True
                    )

            assert signature(path)==sig

            jobs += 1

            print("JOBS COMPLETE:",jobs,"/27")

            del model
            gc.collect()
            torch.cuda.empty_cache()

    del dataset,tokenizer
    gc.collect()

assert jobs==27

if MODE=="verify":

    count = db.execute(
        "SELECT COUNT(*) FROM records "
        "WHERE split='valid'"
    ).fetchone()[0]

    assert count==54

    timings = {}

    for ds in P["datasets"]:

        n,b,i = db.execute(
            """SELECT COUNT(*),
                      AVG(base_seconds),
                      AVG(ig_seconds)
               FROM records
               WHERE split='valid' AND dataset=?""",
            (ds,)
        ).fetchone()

        assert n==18

        timings[ds] = {
            "records":n,
            "mean_base_seconds":b,
            "mean_three_modality_ig_seconds":i
        }

    save(
        MARKER,
        {
            "status":"VERIFIED",
            "protocol_sha256":EXPECTED,
            "executables":EXEC,
            "validation_records":count,
            "verified_checkpoints":27,
            "timings":timings,
            "elapsed_seconds":time.monotonic()-start
        }
    )

    print("VALIDATION TIMINGS:",json.dumps(timings))
    print("FULL RUNNER VERIFICATION: PASS")
    print("EXECUTABLE PROTOCOL: LOCKED")
    print("54/54 VALIDATION RECORDS: PASS")
    print("NO TEST EVALUATION")

else:

    for name,ds,seed in identity:

        selection = json.loads(
            (
                DEST/f"{ds}_test_selection.json"
            ).read_text()
        )

        count = db.execute(
            """SELECT COUNT(*) FROM records
               WHERE split='test' AND model=?
               AND dataset=? AND seed=?""",
            (name,ds,seed)
        ).fetchone()[0]

        assert count==selection["total_samples"]

        # Verify exact IG subset membership.

        actual = {
            mod:set()
            for mod in ["text","audio","vision"]
        }

        for sid,payload in db.execute(
            """SELECT utterance_id,payload
               FROM records WHERE split='test'
               AND model=? AND dataset=? AND seed=?""",
            (name,ds,seed)
        ):

            r = json.loads(payload)

            for mod in actual:

                if (
                    r[mod] is not None
                    and "ig" in r[mod]
                ):

                    actual[mod].add(sid)

        for mod in actual:

            assert actual[mod]==set(
                selection["ig_subsets"][mod]
            )

    save(
        DEST/"inference_complete.json",
        {
            "status":"COMPLETE",
            "jobs":27,
            "protocol_sha256":EXPECTED,
            "executables":EXEC,
            "training":False
        }
    )

    print("ALL 27 TEST JOBS: COMPLETE")

print("NO TRAINING")
print("NO DATASET MODIFICATION")
print("NO CHECKPOINT MODIFICATION")

db.close()
