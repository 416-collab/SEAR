import os
import sys
import gc
import json
import types
import random
import hashlib
import inspect
import difflib
import argparse
import logging
import importlib
import subprocess

from pathlib import Path
from importlib.machinery import ModuleSpec

import torch
import numpy as np

from easydict import EasyDict
from torch.utils.data import Dataset, DataLoader
from data.loaders.mmsa_pickle import MMSAPickleDataset

HOME = Path.home()
ROOT = HOME / "CSER-Net"
DATA = HOME / "CSER_DATA"
REPO = DATA / "authoritative/MMSA"
PKG = REPO / "src/MMSA"

COMMIT = "a94e65d07fa1ae0d44e552390074b29b0898edfd"

SEEDS = [1, 42, 2026]

DATASETS = {
    "sims": (
        "CHSIMS/unaligned_39.pkl",
        "bert-base-chinese"
    ),
    "mosei": (
        "MOSEI/unaligned_50.pkl",
        "bert-base-uncased"
    ),
    "mosi": (
        "MOSI/unaligned_50.pkl",
        "bert-base-uncased"
    )
}

MODELS = {
    "self_mm": ("multiTask", "SELF_MM"),
    "almt": ("singleTask", "ALMT")
}

CFG_PATH = PKG / "config/config_regression.json"
CFG = json.loads(CFG_PATH.read_text())


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def verify_repo():

    def git(*args):

        return subprocess.check_output(
            ["git", "-C", str(REPO), *args]
        )

    commit = git(
        "rev-parse", "HEAD"
    ).decode().strip()

    assert commit == COMMIT, "Commit mismatch"

    files = git(
        "ls-tree", "-r", "--name-only", "-z",
        COMMIT, "--", "src/MMSA"
    ).decode().split("\0")

    files = [p for p in files if p]

    assert files, "No tracked source files found"

    exact = 0
    normalized = 0

    for name in files:

        path = REPO / name

        assert path.is_file(), name
        assert not path.is_symlink(), name

        original = git(
            "show", COMMIT + ":" + name
        )

        current = path.read_bytes()

        if original == current:

            exact += 1

        elif (
            original.replace(b"\r\n", b"\n")
            == current.replace(b"\r\n", b"\n")
        ):

            normalized += 1

        else:

            raise RuntimeError(
                "Actual source change: " + name
            )

    untracked = git(
        "ls-files", "--others",
        "--exclude-standard", "-z",
        "--", "src/MMSA"
    )

    assert not untracked, (
        "Unexpected untracked source files"
    )

    staged = git(
        "diff", "--cached", "--name-only",
        COMMIT, "--", "src/MMSA"
    )

    assert not staged, (
        "Unexpected staged changes"
    )

    print("PINNED COMMIT: PASS")
    print("EXACT FILES:", exact)
    print("LINE ENDINGS ONLY:", normalized)
    print("TOTAL VERIFIED:", len(files))
    print("ACTUAL CONTENT CHANGES: 0")
    print("PINNED REPOSITORY: PASS")


def namespace(name, path):

    m = types.ModuleType(name)
    m.__package__ = name
    m.__path__ = [str(path)]

    m.__spec__ = ModuleSpec(
        name, loader=None, is_package=True
    )

    m.__spec__.submodule_search_locations = [
        str(path)
    ]

    sys.modules[name] = m


def setup_imports():

    for name, path in [
        ("MMSA", PKG),
        ("MMSA.models", PKG / "models"),
        ("MMSA.trains", PKG / "trains")
    ]:
        namespace(name, path)

    for group in ["multiTask", "singleTask"]:

        namespace(
            "MMSA.models." + group,
            PKG / "models" / group
        )

        namespace(
            "MMSA.trains." + group,
            PKG / "trains" / group
        )


def replace_once(source, old, new):

    if source.count(old) != 1:
        raise RuntimeError(
            "Unexpected source pattern: " + repr(old)
        )

    return source.replace(old, new, 1)


def load_classes(name):

    group, cls = MODELS[name]

    module = importlib.import_module(
        f"MMSA.models.{group}.{cls}"
    )

    model_cls = getattr(module, cls)

    path = PKG / "trains" / group / (cls + ".py")

    original = path.read_text()
    source = original

    # Correction 1: MAE must be minimized.
    source = replace_once(
        source,
        "self.args.KeyEval in ['Loss']",
        "self.args.KeyEval in ['Loss', 'MAE']"
    )

    # Explicit maximum epoch limit.
    source = replace_once(
        source,
        "        while True:",
        "        while epochs < self.args.max_epochs:"
    )

    # Stop immediately on nonfinite training loss.
    source = replace_once(
        source,
        "\n                    loss.backward()",
        "\n                    if not torch.isfinite(loss).item():"
        "\n                        raise FloatingPointError('Nonfinite loss')"
        "\n                    loss.backward()"
    )

    # Correction 2: flush remaining Self-MM gradients.
    if name == "self_mm":

        source = replace_once(
            source,
            "\n                if not left_epochs:"
            "\n                    # update"
            "\n                    optimizer.step()",

            "\n                if left_epochs != self.args.update_epochs:"
            "\n                    # flush incomplete group"
            "\n                    optimizer.step()"
        )

    print("".join(difflib.unified_diff(
        original.splitlines(True),
        source.splitlines(True),
        fromfile=str(path),
        tofile="controlled_trainer"
    )))

    module_name = (
        f"MMSA.trains.{group}.{cls}_controlled"
    )

    trainer_module = types.ModuleType(module_name)

    trainer_module.__package__ = (
        f"MMSA.trains.{group}"
    )

    trainer_module.__file__ = str(path)
    sys.modules[module_name] = trainer_module

    exec(
        compile(source, str(path), "exec"),
        trainer_module.__dict__
    )

    trainer_cls = getattr(trainer_module, cls)

    return model_cls, trainer_cls, source


def settings_for(name, ds):

    settings = dict(
        CFG["datasetCommonParams"][ds]["unaligned"]
    )

    settings.update(
        CFG[name]["commonParams"]
    )

    settings.update(
        CFG[name]["datasetParams"][ds]
    )

    settings.setdefault("max_epochs", 200)

    settings.update({
        "model_name": name,
        "dataset_name": ds,
        "train_mode": "regression",
        "KeyEval": "MAE",
        "save_labels": False,
        "transformers": "bert",
        "pretrained": str(
            DATA / "pretrained" / DATASETS[ds][1]
        )
    })

    return settings


# Correction 3: original trainer data contract.
class Adapter(Dataset):

    def __init__(self, ds, split):

        assert split in ["train", "valid"]

        self.base = MMSAPickleDataset(
            DATA / "processed" / DATASETS[ds][0],
            split
        )

        assert np.isfinite(self.base.labels).all()
        assert len(set(self.base.ids)) == len(self.base)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):

        x = self.base[i]

        return {
            "text": x["text_bert"].float(),
            "audio": x["audio"],
            "vision": x["vision"],
            "audio_lengths": x["audio_length"],
            "vision_lengths": x["vision_length"],
            "labels": {"M": x["label"]},
            "index": i,
            "id": x["id"]
        }


# Correction 4: original Self-MM model wrapper.
class Wrapped(torch.nn.Module):

    def __init__(self, cls, args):

        super().__init__()
        self.Model = cls(args)

    def forward(self, *inputs):
        return self.Model(*inputs)


def review():

    for name in MODELS:

        model_cls, trainer_cls, _ = load_classes(name)

        print("MODEL IMPORT PASS:", model_cls.__name__)
        print("TRAINER IMPORT PASS:", trainer_cls.__name__)

        print(
            "TRAINER SIGNATURE:",
            inspect.signature(trainer_cls.do_train)
        )

        for ds in DATASETS:

            settings = settings_for(name, ds)

            print(json.dumps({
                "model": name,
                "dataset": ds,
                "selection": settings["KeyEval"],
                "batch_size": settings["batch_size"],
                "early_stop": settings["early_stop"],
                "max_epochs": settings["max_epochs"],
                "seeds": SEEDS
            }))

    data = Adapter("sims", "train")

    batch = next(iter(DataLoader(
        data,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )))

    required = {
        "text", "audio", "vision",
        "audio_lengths", "vision_lengths",
        "labels", "index", "id"
    }

    assert set(batch) == required
    assert batch["text"].shape == (2, 3, 39)
    assert batch["labels"]["M"].numel() == 2
    assert batch["index"].tolist() == [0, 1]

    print("DATA ADAPTER: PASS")
    print("TRAIN SAMPLES:", len(data))
    print("MAE MINIMIZATION PATCH: PASS")
    print("SELF-MM WRAPPER DEFINED: PASS")
    print("SELF-MM ACCUMULATION PATCH: PASS")

    del batch, data
    gc.collect()

    print("\n===== REVIEW COMPLETE =====")
    print("NO TRAINING")
    print("NO TEST EVALUATION")
    print("NO CHECKPOINT MODIFICATION")


def train(name, ds, seed):

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"

    device = torch.device("cuda:0")

    free, total = torch.cuda.mem_get_info()

    print("FREE GPU GiB:", free / 2**30)

    out = (
        ROOT / "outputs/cross_arch_v2" /
        name / ds / f"seed_{seed}"
    )

    if out.exists():
        raise FileExistsError(
            "Existing run: inspect and reuse first."
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model_cls, trainer_cls, source = load_classes(name)

    settings = settings_for(name, ds)

    tr = Adapter(ds, "train")
    va = Adapter(ds, "valid")

    assert not set(tr.base.ids).intersection(va.base.ids)

    if name == "self_mm":
        assert np.any(tr.base.labels > 0)
        assert np.any(tr.base.labels < 0)

    for data in [tr, va]:

        assert list(settings["feature_dims"]) == [
            768,
            data.base.audio.shape[-1],
            data.base.vision.shape[-1]
        ]

        if name == "almt":

            assert list(settings["feature_length"]) == [
                data.base.text_bert.shape[-1],
                data.base.audio.shape[1],
                data.base.vision.shape[1]
            ]

    loaders = {
        "train": DataLoader(
            tr,
            batch_size=settings["batch_size"],
            shuffle=True,
            num_workers=0,
            drop_last=False,
            generator=torch.Generator().manual_seed(seed)
        ),

        "valid": DataLoader(
            va,
            batch_size=settings["batch_size"],
            shuffle=False,
            num_workers=0,
            drop_last=False
        )
    }

    out.mkdir(parents=True, exist_ok=False)

    checkpoint = out / "best_checkpoint.pt"

    settings.update({
        "device": device,
        "train_samples": len(tr),
        "model_save_path": str(checkpoint),
        "res_save_dir": str(out)
    })

    args = EasyDict(settings)

    (out / "effective_trainer.py").write_text(source)

    meta = {
        "status": "STARTED",
        "model": name,
        "dataset": ds,
        "seed": seed,
        "repository_commit": COMMIT,
        "runner_sha256": sha256(__file__),
        "config_sha256": sha256(CFG_PATH),
        "dataset_sha256": sha256(
            DATA / "processed" / DATASETS[ds][0]
        ),
        "effective_trainer_sha256": sha256(
            out / "effective_trainer.py"
        ),
        "train_samples": len(tr),
        "valid_samples": len(va),
        "config": settings,
        "test_evaluated": False
    }

    def save_meta():

        tmp = out / "manifest.tmp"

        tmp.write_text(json.dumps(
            meta, indent=2,
            default=str,
            allow_nan=False
        ))

        tmp.replace(out / "manifest.json")

    save_meta()

    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out / "training.log")
        ]
    )

    history = []

    def validation_mae(model, loader):

        model.eval()

        total_error = 0.0
        count = 0

        with torch.inference_mode():

            for b in loader:

                t = b["text"].to(device)
                a = b["audio"].to(device)
                v = b["vision"].to(device)

                if name == "self_mm":

                    y = model(
                        t,
                        (a, b["audio_lengths"]),
                        (v, b["vision_lengths"])
                    )["M"]

                else:

                    y = model(t, a, v)

                y = y.reshape(-1)

                target = (
                    b["labels"]["M"]
                    .to(device).reshape(-1)
                )

                assert y.shape == target.shape
                assert torch.isfinite(y).all()

                total_error += (
                    y.double() - target.double()
                ).abs().sum().item()

                count += target.numel()

        assert count == len(va)

        return total_error / count

    class ControlledTrainer(trainer_cls):

        def do_test(
            self, model, dataloader,
            mode="VAL", **kwargs
        ):

            assert mode == "VAL"
            assert dataloader is loaders["valid"]

            if name == "self_mm":

                for mapping in [
                    self.label_map,
                    self.center_map
                ]:

                    for value in mapping.values():

                        tensors = (
                            value.values()
                            if isinstance(value, dict)
                            else [value]
                        )

                        for tensor in tensors:
                            assert torch.isfinite(tensor).all()

            mae = validation_mae(model, dataloader)

            history.append(mae)

            with (
                out / "validation.jsonl"
            ).open("a") as f:

                f.write(json.dumps({
                    "epoch": len(history),
                    "MAE": mae
                }) + "\n")

            print(
                f"VALIDATION epoch={len(history)} "
                f"MAE={mae:.9f}",
                flush=True
            )

            return {"MAE": mae}

    try:

        model = Wrapped(model_cls, args).to(device)

        trainer = ControlledTrainer(args)

        trainer.do_train(
            model,
            loaders,
            return_epoch_results=False
        )

        assert checkpoint.is_file()
        assert history

        best = 1e8
        best_epoch = 0

        for epoch, value in enumerate(history, 1):

            if value <= best - 1e-6:
                best = value
                best_epoch = epoch

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state, strict=True)
        model.requires_grad_(False)

        reproduced = validation_mae(
            model,
            loaders["valid"]
        )

        assert abs(reproduced - best) <= 1e-5

        meta.update({
            "status": "COMPLETE",
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "best_validation_mae": best,
            "reproduced_validation_mae": reproduced,
            "checkpoint_sha256": sha256(checkpoint)
        })

        save_meta()

    except BaseException as e:

        meta.update({
            "status": "FAILED",
            "error": repr(e)
        })

        save_meta()
        raise

    print("TRAINING COMPLETE: VALIDATION ONLY")


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--train", action="store_true")
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--approval", default="")

    a = p.parse_args()

    verify_repo()
    setup_imports()

    if a.train:

        if (
            a.approval != "APPROVED_CROSS_ARCH_V2"
            or not a.model
            or not a.dataset
            or a.seed is None
        ):
            p.error("Explicit training approval required")

        train(a.model, a.dataset, a.seed)

    else:

        review()

