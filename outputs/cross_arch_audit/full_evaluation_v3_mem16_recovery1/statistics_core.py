import json
import math
import itertools
import sqlite3

import numpy as np
from scipy.stats import rankdata

MODELS = ["b0","self_mm","almt"]
DATASETS = ["sims","mosi","mosei"]
SEEDS = [1,42,2026]
MODS = ["text","audio","vision"]

METHODS = {
    "ranking":["a","occlusion","r"],
    "coalition":["a","occlusion","shapley","lime","r"],
    "ig":["a","occlusion","shapley","lime","ig","r"]
}

METRICS = ["concordance","top1"]


def ranking(score,truth,eps=1e-8):

    s = np.asarray(score,dtype=float)
    d = np.asarray(truth,dtype=float)

    assert s.shape == d.shape
    assert np.isfinite(s).all()
    assert np.isfinite(d).all()

    i,j = np.triu_indices(len(d),1)

    dy = d[i]-d[j]
    dx = s[i]-s[j]

    keep = np.abs(dy)>eps

    if not keep.any():

        return {
            "concordance":None,
            "top1":None
        }

    dy = dy[keep]
    dx = dx[keep]

    credit = np.where(
        np.abs(dx)<=eps,
        .5,
        (dx*dy>0).astype(float)
    )

    top_s = s>=s.max()-eps
    top_d = d>=d.max()-eps

    return {
        "concordance":float(credit.mean()),
        "top1":float(
            (top_s&top_d).sum()/top_s.sum()
        )
    }


def stats(x):

    x = np.asarray(x,dtype=float)

    return {
        "n":len(x),
        "mean":float(x.mean()) if len(x) else None,
        "sd":float(x.std(ddof=1)) if len(x)>1 else None
    }


def bootstrap(diff):

    diff = np.asarray(diff,dtype=float)

    if not len(diff):
        return None

    rng = np.random.default_rng(2026)

    samples = []

    for start in range(0,5000,64):

        n = min(64,5000-start)

        indices = rng.integers(
            0,len(diff),
            size=(n,len(diff))
        )

        samples.extend(
            diff[indices].mean(axis=1)
        )

    return {
        "n":len(diff),
        "mean_difference":float(diff.mean()),
        "ci95":np.quantile(
            samples,[.025,.975]
        ).tolist()
    }


def r_variant(effects,activity,stability):

    x = np.asarray(effects,dtype=float)

    assert x.shape == (3,)
    assert np.isfinite(x).all()

    active = np.abs(x)>=activity

    if not active.any():
        return 0.0

    coverage = float(active.mean())

    agreement = abs(
        float(np.sign(x[active]).mean())
    )

    magnitude = float(
        np.median(np.abs(x))
    )

    dispersion = float(
        np.median(np.abs(x-np.median(x)))
    )

    return float(np.clip(
        coverage*agreement*math.exp(
            -dispersion/(magnitude+stability)
        ),
        0,1
    ))


def reliability(rows,threshold,score):

    scores = []
    hits = []
    total = 0

    for r in rows:

        mu = np.asarray(r["mu"])
        d = np.asarray(r["deletion_effect"])
        s = np.asarray(r["scores"][score])

        total += len(d)

        keep = (
            (np.abs(mu)>=threshold)
            & (np.abs(d)>=threshold)
        )

        scores.extend(s[keep])

        hits.extend(
            (np.sign(mu[keep])==np.sign(d[keep]))
            .astype(float)
        )

    s = np.asarray(scores,dtype=float)
    h = np.asarray(hits,dtype=float)

    curve = []

    for retention in [1,.8,.6,.4,.2]:

        if not len(s):

            curve.append({
                "retention":retention,
                "agreement":None,
                "risk":None
            })

            continue

        target = retention*len(s)

        boundary = np.sort(s)[
            -max(1,math.ceil(target))
        ]

        above = s>boundary
        equal = s==boundary

        fraction = (
            target-above.sum()
        )/equal.sum()

        assert -1e-12<=fraction<=1+1e-12

        agreement = float(
            (
                h[above].sum()
                +fraction*h[equal].sum()
            )/target
        )

        agreement = min(1,max(0,agreement))

        curve.append({
            "retention":retention,
            "agreement":agreement,
            "risk":1-agreement
        })

    return {
        "total_nodes":total,
        "active_nodes":len(s),
        "active_fraction":
            len(s)/total if total else None,
        "curve":curve
    }


def spearman(x,y):

    x = np.asarray(x)
    y = np.asarray(y)

    if (
        len(x)<2
        or np.ptp(x)==0
        or np.ptp(y)==0
    ):
        return None

    return float(np.corrcoef(
        rankdata(x),rankdata(y)
    )[0,1])


def eligible(row,methods):

    return (
        len(row["deletion_effect"])>=2
        and all(
            k in row["scores"]
            for k in methods
        )
    )


def read_model(db,model,ds,seed):

    data = {m:{} for m in MODS}
    controls = {}
    ig = {m:[] for m in MODS}

    n = 0

    for sid,payload in db.execute(
        """SELECT utterance_id,payload
           FROM records
           WHERE split='test'
           AND model=? AND dataset=? AND seed=?""",
        (model,ds,seed)
    ):

        row = json.loads(payload)
        n += 1

        for key,y in row["controls"].items():

            controls.setdefault(key,[]).append([
                abs(y-row["label"]),
                abs(y-row["prediction"])
            ])

        for mod in MODS:

            r = row[mod]

            if r is None:
                continue

            data[mod][sid] = r

            if "ig" in r:

                ig[mod].append({
                    "status":r["ig"]["status"],
                    "residual":r["ig"]["final_residual"],
                    "points":r["ig"]["points"],
                    "endpoint_recovered":
                        "endpoint_recovery" in r["ig"]
                })

    assert n>0

    summary = {}

    for key,values in controls.items():

        x = np.asarray(values)

        summary[key] = {
            "mae":float(x[:,0].mean()),
            "mean_abs_prediction_change":
                float(x[:,1].mean())
        }

    return data,{
        "n":n,
        "controls":summary,
        "ig":{
            m:{
                "total":len(rows),
                "endpoint_recovered":sum(
                    r["endpoint_recovered"]
                    for r in rows
                ),
                "converged":sum(
                    r["status"]=="CONVERGED"
                    for r in rows
                ),
                "budget_limit":sum(
                    r["status"]=="BUDGET_LIMIT"
                    for r in rows
                ),
                "residual":stats([
                    r["residual"] for r in rows
                ])
            }
            for m,rows in ig.items()
        }
    }


def analyze(db):

    report = {
        "per_seed":[],
        "reliability":[],
        "r_parameter_sensitivity":[],
        "ranking_tolerance_sensitivity":[],
        "stability":[],
        "modality_controls":[],
        "aggregate":[]
    }

    for ds in DATASETS:

        print("STATISTICS:",ds,flush=True)

        data = {}

        for model,seed in itertools.product(
            MODELS,SEEDS
        ):

            rows,summary = read_model(
                db,model,ds,seed
            )

            data[(model,seed)] = rows

            report["modality_controls"].append({
                "dataset":ds,
                "model":model,
                "seed":seed,
                **summary
            })

        for mod in MODS:

            for cohort,methods in METHODS.items():

                selected = {
                    key:{
                        sid:r
                        for sid,r in md[mod].items()
                        if eligible(r,methods)
                    }
                    for key,md in data.items()
                }

                for tolerance in [1e-8,1e-6,1e-4]:

                    defined = {}

                    for key,rows in selected.items():

                        defined[key] = {}

                        for sid,r in rows.items():

                            metrics = {
                                m:ranking(
                                    r["scores"][m],
                                    np.abs(
                                        r["deletion_effect"]
                                    ),
                                    tolerance
                                )
                                for m in methods
                            }

                            if all(
                                z["concordance"] is not None
                                for z in metrics.values()
                            ):

                                defined[key][sid] = metrics

                    # Explicit dictionary-to-set conversion.

                    common = sorted(set.intersection(
                        *(set(v) for v in defined.values())
                    ))

                    for (model,seed),rows in defined.items():

                        key = (model,seed)
                        own = sorted(rows)

                        result = {
                            "dataset":ds,
                            "model":model,
                            "seed":seed,
                            "modality":mod,
                            "cohort":cohort,
                            "tolerance":tolerance,
                            "eligible":len(selected[key]),
                            "defined":len(own),
                            "undefined":
                                len(selected[key])-len(own),
                            "common_n":len(common),
                            "metrics":{}
                        }

                        for metric in METRICS:

                            result["metrics"][metric] = {}

                            for method in methods:

                                z = {
                                    "own":stats([
                                        rows[s][method][metric]
                                        for s in own
                                    ]),
                                    "common":stats([
                                        rows[s][method][metric]
                                        for s in common
                                    ])
                                }

                                if (
                                    tolerance==1e-8
                                    and method!="a"
                                ):

                                    z["paired_ci95"] = bootstrap([
                                        rows[s]["a"][metric]
                                        -rows[s][method][metric]
                                        for s in common
                                    ])

                                result["metrics"][metric][method] = z

                        destination = (
                            "per_seed"
                            if tolerance==1e-8
                            else "ranking_tolerance_sensitivity"
                        )

                        report[destination].append(result)

            activity = .01 if mod=="text" else .005
            stability = .05 if mod=="text" else .02

            thresholds = (
                [.01,.05]
                if mod=="text"
                else [.005,.01]
            )

            for (model,seed),md in data.items():

                rows = list(md[mod].values())

                base = {
                    "dataset":ds,
                    "model":model,
                    "seed":seed,
                    "modality":mod
                }

                for threshold,score in itertools.product(
                    thresholds,["r","a"]
                ):

                    report["reliability"].append({
                        **base,
                        "threshold":threshold,
                        "retention_score":score,
                        **reliability(rows,threshold,score)
                    })

                for row in rows:

                    original = [
                        r_variant(e,activity,stability)
                        for e in row["operator_effects"]
                    ]

                    assert np.allclose(
                        original,row["scores"]["r"],
                        atol=1e-8,rtol=1e-8
                    )

                settings = [
                    ("original",1.,activity,stability)
                ]

                for k in [.5,2.]:

                    settings.extend([
                        ("activity",k,activity*k,stability),
                        ("stability",k,activity,stability*k)
                    ])

                for parameter,k,e,c in settings:

                    modified = []

                    for row in rows:

                        modified.append({
                            **row,
                            "scores":{
                                **row["scores"],
                                "r":[
                                    r_variant(z,e,c)
                                    for z in row["operator_effects"]
                                ]
                            }
                        })

                    for threshold in thresholds:

                        report["r_parameter_sensitivity"].append({
                            **base,
                            "parameter":parameter,
                            "multiplier":k,
                            "activity":e,
                            "stability":c,
                            "threshold":threshold,
                            **reliability(
                                modified,threshold,"r"
                            )
                        })

            for model in MODELS:

                for s1,s2 in itertools.combinations(
                    SEEDS,2
                ):

                    left = data[(model,s1)][mod]
                    right = data[(model,s2)][mod]

                    common = sorted(
                        set(left)&set(right)
                    )

                    for field in ["a","r","mu"]:

                        x = []
                        y = []

                        for sid in common:

                            l = left[sid]
                            r = right[sid]

                            assert l["geometry"]==r["geometry"]

                            a = (
                                l["mu"]
                                if field=="mu"
                                else l["scores"][field]
                            )

                            b = (
                                r["mu"]
                                if field=="mu"
                                else r["scores"][field]
                            )

                            assert len(a)==len(b)

                            x.extend(a)
                            y.extend(b)

                        report["stability"].append({
                            "dataset":ds,
                            "model":model,
                            "modality":mod,
                            "seed_pair":[s1,s2],
                            "score":field,
                            "common_nodes":len(x),
                            "spearman":spearman(x,y)
                        })

        del data

    for ds,model,mod,cohort in itertools.product(
        DATASETS,MODELS,MODS,METHODS
    ):

        rows = [
            r for r in report["per_seed"]
            if (
                r["dataset"]==ds
                and r["model"]==model
                and r["modality"]==mod
                and r["cohort"]==cohort
            )
        ]

        assert len(rows)==3

        for metric,method in itertools.product(
            METRICS,METHODS[cohort]
        ):

            values = [
                r["metrics"][metric][method]
                ["common"]["mean"]
                for r in rows
            ]

            report["aggregate"].append({
                "dataset":ds,
                "model":model,
                "modality":mod,
                "cohort":cohort,
                "metric":metric,
                "method":method,
                "seed_values":values,
                "summary":stats([
                    x for x in values
                    if x is not None
                ])
            })

    return report


def synthetic_checks():

    assert ranking(
        [2,1],[2,1]
    )["concordance"]==1

    assert ranking(
        [1,2],[2,1]
    )["concordance"]==0

    assert ranking(
        [1,1],[2,1]
    )["top1"]==.5

    assert ranking(
        [1,1],[2,1]
    )["concordance"]==.5

    assert ranking(
        [2,1],[1,1]
    )["top1"] is None

    assert bootstrap(
        [.5,.5,.5]
    )["ci95"]==[.5,.5]

    assert bootstrap([]) is None

    row = {
        "scores":{"r":[.9,.5,.5,.5]},
        "mu":[1,1,-1,1],
        "deletion_effect":[1,1,1,1]
    }

    curve = reliability([row],.01,"r")["curve"]

    assert abs(
        curve[0]["agreement"]-.75
    )<1e-12

    assert abs(
        curve[3]["agreement"]-.875
    )<1e-12

    assert reliability(
        [],.01,"r"
    )["curve"][0]["risk"] is None

    assert r_variant([.1]*3,.01,.05)==1
    assert r_variant([0]*3,.01,.05)==0
    assert r_variant([.1,-.1,0],.01,.05)==0

    db = sqlite3.connect(":memory:")

    db.execute("""
        CREATE TABLE records (
            split TEXT,model TEXT,dataset TEXT,
            seed INTEGER,utterance_id TEXT,
            payload TEXT
        )
    """)

    for model,ds,seed in itertools.product(
        MODELS,DATASETS,SEEDS
    ):

        for i in range(4):

            r = {
                "id":str(i),
                "label":.2,
                "prediction":.3,
                "controls":{
                    "full":.3,
                    "audio_zero_prefix":.25
                },
                "text":None,
                "audio":None,
                "vision":None
            }

            for mod in MODS:

                if i==3:
                    continue

                if i==2 and mod!="text":
                    continue

                scores = {
                    "a":[.2,.1],
                    "r":[1.,1.],
                    "occlusion":[.15,.15]
                }

                if i<2:

                    scores.update({
                        "shapley":[.2,.1],
                        "lime":[.2,.1],
                        "ig":[.2,.1]
                    })

                r[mod] = {
                    "geometry":[[0,1],[1,2]],
                    "scores":scores,
                    "mu":[.2,.1],
                    "operator_effects":[
                        [.2]*3,[.1]*3
                    ],
                    "deletion_effect":
                        [.3,.3] if i==1 else [.3,.1]
                }

                if i<2:

                    r[mod]["ig"] = {
                        "status":"BUDGET_LIMIT",
                        "final_residual":.002,
                        "points":512
                    }

            db.execute(
                "INSERT INTO records VALUES (?,?,?,?,?,?)",
                (
                    "test",model,ds,seed,
                    str(i),json.dumps(r)
                )
            )

    report = analyze(db)

    assert len(report["per_seed"])==243
    assert len(report["modality_controls"])==27

    x = next(
        r for r in report["per_seed"]
        if r["cohort"]=="ig"
    )

    assert x["eligible"]==2
    assert x["defined"]==1
    assert x["undefined"]==1
    assert x["common_n"]==1

    assert x["metrics"]["concordance"]["a"][
        "common"
    ]["mean"]==1

    assert x["metrics"]["concordance"]["occlusion"][
        "paired_ci95"
    ]["ci95"]==[.5,.5]

    json.dumps(report,allow_nan=False)

    db.close()

    print("COMPLETE SYNTHETIC STATISTICS: PASS")

