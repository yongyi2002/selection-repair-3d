"""C-owned, bounded execution of provisional E6 development trainings.

This is NOT the final E6 selection or a test run. No model code is modified.
The two short text benchmarks are discarded as training initializations; every
long run starts a fresh B process with its own random initialization and output.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from srepair.model.configuration import ExperimentConfig


REPO = Path(__file__).resolve().parents[3]
EXPECTED_PARAMETERS = {"small": 11937, "pointnet2": 172545}
DINO_PARAMETERS = {"small": 15009, "pointnet2": 178689}
PROTOCOLS = ("text", "click")
BACKBONES = ("small", "pointnet2")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_plan(objects, manifest, output, *, device="cuda", steps=None,
                 seed=0, benchmark_steps=100, max_seconds=7200,
                 b_handoff=None, pca=None, protocols=None, seeds=None,
                 backbones=None, benchmark_only=False, arms=None,
                 text_v2_confirmation=None):
    if b_handoff is not None:
        if steps not in (None, 4000):
            raise ValueError("B main E6 must keep its 4000-step budget; step reduction is forbidden")
        return prepare_main_plan(objects, manifest, output, b_handoff=b_handoff,
            pca=pca, device=device, benchmark_steps=benchmark_steps,
            max_seconds=max_seconds, protocols=protocols, seeds=seeds,
            backbones=backbones, benchmark_only=benchmark_only, arms=arms,
            text_v2_confirmation=text_v2_confirmation)
    if any(x is not None for x in (pca, protocols, seeds, backbones, arms, text_v2_confirmation)) or benchmark_only:
        raise ValueError("Main-configuration options require --b-handoff")
    steps = 1500 if steps is None else steps
    if (type(steps) is not int or steps < 1 or type(benchmark_steps) is not int
            or benchmark_steps < 1 or not math.isfinite(max_seconds) or max_seconds <= 120):
        raise ValueError("Positive steps/benchmark steps and max_seconds > 120 are required")
    root, objects, manifest = Path(output).resolve(), Path(objects).resolve(), Path(manifest).resolve()
    if root.exists():
        raise FileExistsError(root)
    rows = load_json(manifest)["objects"]
    train_ids = sorted(r["object_id"] for r in rows if r["split"] == "train" and r["seen"])
    val_ids = sorted(r["object_id"] for r in rows if r["split"] == "val" and r["seen"])
    if not train_ids or not val_ids or set(train_ids) & set(val_ids):
        raise ValueError("Nonempty disjoint seen train and val sets are required")
    if len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids):
        raise ValueError("Duplicate train/val object IDs")
    val_targets = dict.fromkeys(PROTOCOLS, 0)
    for oid in val_ids:
        meta = load_json(objects / oid / "meta.json")
        if meta["object_id"] != oid or meta["split"] != "val" or meta["seen"] is not True:
            raise ValueError("Validation manifest/metadata mismatch")
        val_targets["text"] += len(meta["set_targets"])
        val_targets["click"] += len(meta["instance_targets"])
    if min(val_targets.values()) < 1:
        raise ValueError("Both protocols require validation targets")
    base_path = REPO / "src/srepair/model/example_config.json"
    base = load_json(base_path)
    expected_base = {"source": "real", "representation": "raw", "dino": "none",
                     "head": "direct", "batch_size": 4, "lr": .001,
                     "optimizer": "adam", "bce_weight": 1., "dice_weight": 1.,
                     "points": 2048, "train_ids": None, "transforms": ["identity"]}
    if any(base.get(k) != v for k, v in expected_base.items()):
        raise ValueError("B example changed; review the declared development protocol first")
    configs = []
    for stage, protocols, n_steps in (("benchmark", ("text",), benchmark_steps),
                                    ("development", PROTOCOLS, steps)):
        for protocol in protocols:
            for backbone in BACKBONES:
                name = f"{protocol}__{backbone}"
                cfg = dict(base, manifest=str(manifest), objects=str(objects), device=device,
                           steps=n_steps, seed=seed, protocol=protocol, backbone=backbone,
                           output=str(root / stage / name))
                if stage == "benchmark":
                    cfg["log_every"] = min(25, n_steps)
                cfg = ExperimentConfig(**cfg).resolved().to_dict()
                configs.append({"stage": stage, "name": name, "config": cfg,
                                "config_file": str(root / "configs" / f"{stage}__{name}.json")})
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir()
    (root / "logs").mkdir()
    for item in configs:
        write_json(item["config_file"], item["config"])
        item["config_sha256"] = sha256(item["config_file"])
    plan = {"created_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "E6 development validation only; NOT final selected E6",
            "test_evaluated": False, "pretrained_weights": False,
            "fresh_initialization_per_process": True, "resume_benchmarks": False,
            "output": str(root), "device": device, "max_seconds": float(max_seconds),
            "timing_safety_factor": 1.5, "reserved_seconds": 120,
            "manifest_sha256": sha256(manifest), "example_config_sha256": sha256(base_path),
            "train_ids": train_ids, "val_ids": val_ids, "val_targets": val_targets,
            "expected_parameters": EXPECTED_PARAMETERS, "runs": configs,
            "threshold_note": "B selects thresholds on identity seen-val; also report common 0.5 separately",
            "timing_note": "text benchmarks estimate both protocols; click validation overhead scales by target count"}
    write_json(root / "plan.json", plan)
    write_json(root / "status.json", {"status": "planned", "completed": [], "test_evaluated": False})
    return plan


ARMS = ("b_dino", "a_no_dino", "sim")
ARM_SETTINGS = {"b_dino": ("E2", "real", "pca64"),
                "a_no_dino": ("E2", "real", "none"), "sim": ("E3", "sim", "none")}


def read_b_main(handoff):
    """Read all 18 B references; preserve each arm's actual configuration."""
    root = Path(handoff).resolve()
    refs = {}
    for protocol in PROTOCOLS:
        for seed in (0, 1, 2):
            for arm in ARMS:
                experiment, source, dino = ARM_SETTINGS[arm]
                relative = f"{experiment}/{protocol}/{arm}/seed{seed}"
                matches = list(root.glob(f"**/{relative}/config.json"))
                if len(matches) != 1:
                    raise ValueError(f"Require one B reference: {relative}")
                folder = matches[0].parent
                cfg, result = load_json(folder / "config.json"), load_json(folder / "results.json")
                required = dict(source=source, representation="raw", dino=dino, head="direct",
                    backbone="small", protocol=protocol, seed=seed, steps=4000, threads=4,
                    train_ids=None, parameter_matched=False, transforms=["identity"])
                if any(cfg.get(k) != v for k, v in required.items()) or result.get("status") != "complete":
                    raise ValueError("B reference differs from the approved 4000-step protocol")
                pa = load_json(folder / "pca.json") if dino != "none" else None
                if pa and (pa.get("feature_scale_method") != "std of PC1 over visible train points"
                        or pa.get("feature_scale_ddof") != 0 or pa.get("centered") is not True
                        or pa.get("whiten") is not False or not math.isfinite(pa.get("feature_scale", float("nan")))
                        or pa["feature_scale"] <= 0):
                    raise ValueError("B PCA/global feature scaling provenance is missing or unexpected")
                names = ("config.json", "results.json", "pca.json", "audit.json")
                refs[f"{protocol}__{arm}__seed{seed}"] = {
                    "folder": str(folder), "relative_folder": relative, "config": cfg,
                    "files_sha256": {name: sha256(folder / name) for name in names if (folder / name).is_file()},
                    "pca_sha256": pa.get("pca_sha256") if pa else None,
                    "feature_scale": pa["feature_scale"] if pa else None,
                    "audit_present": (folder / "audit.json").is_file()}
    ignored = {"protocol", "seed", "source", "dino", "manifest", "objects", "output", "device", "pca"}
    shared = [{k: v for k, v in r["config"].items() if k not in ignored} for r in refs.values()]
    if any(c != shared[0] for c in shared[1:]):
        raise ValueError("B's references differ beyond the declared source/DINO arms")
    return refs


def prepare_main_plan(objects, manifest, output, *, b_handoff, pca,
                      device="cuda", benchmark_steps=100, max_seconds=7200,
                      protocols=None, seeds=None, backbones=None, benchmark_only=False,
                      arms=None, text_v2_confirmation=None):
    """Freeze click nine-run study; text nine-run extension requires confirmation."""
    if benchmark_steps != 100 or not math.isfinite(max_seconds) or max_seconds <= 120:
        raise ValueError("Main E6 requires a 100-step benchmark and max_seconds > 120")
    protocols = list(("click",) if protocols is None else protocols)
    seeds = list((0, 1, 2) if seeds is None else seeds)
    backbones = list(("pointnet2",) if backbones is None else backbones)
    arms = list(ARMS if arms is None else arms)
    for values, allowed in ((protocols, PROTOCOLS), (seeds, (0, 1, 2)),
                            (backbones, ("pointnet2",)), (arms, ARMS)):
        if not values or len(values) != len(set(values)) or any(v not in allowed for v in values):
            raise ValueError("Invalid or duplicate fixed-study job selection")
    protocols = [p for p in PROTOCOLS if p in protocols]
    seeds = sorted(seeds)
    arms = [a for a in ARMS if a in arms]
    if "text" in protocols and (not isinstance(text_v2_confirmation, str) or not text_v2_confirmation.strip()):
        raise ValueError("Text runs are gated: record explicit confirmation that Xinyi has no V3 text update")
    root, objects, manifest = Path(output).resolve(), Path(objects).resolve(), Path(manifest).resolve()
    if root.exists():
        raise FileExistsError(root)
    if pca is None:
        raise ValueError("Main E6 requires an audited full-train PCA artifact via --pca")
    pca = Path(pca).resolve()
    refs = read_b_main(b_handoff)
    if {r["pca_sha256"] for r in refs.values() if r["pca_sha256"]} != {sha256(pca)}:
        raise ValueError("Full-train PCA bytes differ from B's delivered PCA; obtain the original B artifact before launch")
    rows = load_json(manifest)["objects"]
    train_ids = sorted(r["object_id"] for r in rows if r["split"] == "train" and r["seen"])
    val_ids = sorted(r["object_id"] for r in rows if r["split"] == "val" and r["seen"])
    if (not train_ids or not val_ids or set(train_ids) & set(val_ids)
            or len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids)):
        raise ValueError("Require nonempty disjoint unique train/val IDs")
    from srepair.preprocess.e7_subsets import train_ids_sha256
    pa = load_json(pca.with_suffix(".json"))
    if (pa.get("pca_sha256") != sha256(pca) or pa.get("manifest_sha256") != sha256(manifest)
            or pa.get("train_ids_sha256") != train_ids_sha256(train_ids)
            or pa.get("centered") is not True or pa.get("whiten") is not False):
        raise ValueError("PCA must match this manifest and all seen training IDs")
    val_targets = dict.fromkeys(PROTOCOLS, 0)
    for oid in val_ids:
        meta = load_json(objects / oid / "meta.json")
        if meta["object_id"] != oid or meta["split"] != "val" or meta["seen"] is not True:
            raise ValueError("Validation manifest/metadata mismatch")
        val_targets["text"] += len(meta["set_targets"])
        val_targets["click"] += len(meta["instance_targets"])
    if min(val_targets.values()) < 1:
        raise ValueError("Both protocols require validation targets")
    configs = []
    benchmark_protocol = protocols[0]
    schedule = [("benchmark", benchmark_protocol, seeds[0], arms[0], 100)]
    if not benchmark_only:
        schedule += [("development", p, s, a, 4000) for s in seeds for p in protocols for a in arms]
    for stage, protocol, seed, arm, steps in schedule:
        reference = refs[f"{protocol}__{arm}__seed{seed}"]
        name = f"{protocol}__{arm}__pointnet2__seed{seed}"
        cfg = dict(reference["config"], manifest=str(manifest), objects=str(objects),
                   output=str(root / stage / name), device=device, backbone="pointnet2",
                   pca=str(pca) if reference["config"]["dino"] != "none" else None, steps=steps)
        if stage == "benchmark":
            cfg["log_every"] = 25
        cfg = ExperimentConfig(**cfg).resolved().to_dict()
        configs.append({"stage": stage, "name": name, "config": cfg,
                        "arm": arm, "b_reference_key": f"{protocol}__{arm}__seed{seed}",
                        "config_file": str(root / "configs" / f"{stage}__{name}.json")})
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir(); (root / "logs").mkdir()
    for item in configs:
        write_json(item["config_file"], item["config"])
        item["config_sha256"] = sha256(item["config_file"])
    plan = {"created_utc": datetime.now(timezone.utc).isoformat(), "mode": "b_main_pca64",
            "purpose": "Provisional E6: click nine runs, gated text nine; final freeze remains November 28",
            "test_evaluated": False, "pretrained_weights": False,
            "fresh_initialization_per_process": True, "resume_benchmarks": False,
            "output": str(root), "device": device, "max_seconds": float(max_seconds),
            "timing_safety_factor": 1.5, "reserved_seconds": 120,
            "budget_gate_scope": "one complete run; never reduce 4000 steps",
            "manifest_sha256": sha256(manifest), "train_ids": train_ids, "val_ids": val_ids,
            "val_targets": val_targets, "expected_parameters": DINO_PARAMETERS,
            "parameters_by_dino": {"none": EXPECTED_PARAMETERS, "pca64": DINO_PARAMETERS},
            "benchmark_protocol": benchmark_protocol, "benchmark_only": benchmark_only,
            "pca_sha256": sha256(pca), "pca_audit_sha256": sha256(pca.with_suffix(".json")),
            "b_references": refs, "baseline_reuse_status": "provisional; full matched-training claim requires audit comparison",
            "full_study": [f"click__{a}__pointnet2__seed{s}" for s in (0, 1, 2) for a in ARMS],
            "gated_text_study": [f"text__{a}__pointnet2__seed{s}" for s in (0, 1, 2) for a in ARMS],
            "text_v2_confirmation": text_v2_confirmation,
            "job_selection": {"protocols": protocols, "seeds": seeds, "backbones": backbones, "arms": arms},
            "runs": configs,
            "threshold_note": "Inherit B's exact seen-val candidate grid; common 0.5 remains a separate report",
            "timing_note": "One fresh 100-step benchmark per backbone; validation overhead scales by protocol target count"}
    write_json(root / "plan.json", plan)
    write_json(root / "status.json", {"status": "planned", "completed": [], "test_evaluated": False})
    return plan


def check_device(device):
    import torch
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; CPU fallback is forbidden")
        selected = torch.device(device)
        torch.empty(1, device=selected)
        return {"device": device, "gpu": torch.cuda.get_device_name(selected),
                "torch": torch.__version__, "cuda": torch.version.cuda}
    if device != "cpu":
        raise ValueError("This runner supports explicit cpu or cuda devices only")
    return {"device": device, "torch": torch.__version__, "cuda": torch.version.cuda}


def run_process(item, log_path, timeout_seconds):
    """Preserve full stdout/stderr, stop the entire child process group on timeout."""
    command = [sys.executable, "-u", "-m", "srepair.model.train", "--config", item["config_file"]]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    started = time.monotonic()
    with Path(log_path).open("xb") as stream:
        child = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise TimeoutError("Training subprocess reached the global time budget")
    if code != 0:
        raise RuntimeError(f"B training exited {code}; see {log_path}")
    return {"wall_seconds": time.monotonic() - started, "returncode": code, "command": command}


def validate_product(item, plan):
    cfg = item["config"]
    out = Path(cfg["output"])
    result, audit = load_json(out / "results.json"), load_json(out / "audit.json")
    if load_json(out / "config.json") != cfg:
        raise ValueError("Saved training configuration differs from planned configuration")
    if result.get("status") != "complete" or audit.get("updates") != cfg["steps"]:
        raise ValueError("Incomplete training or unexpected update count")
    count = (plan["parameters_by_dino"][cfg["dino"]] if "parameters_by_dino" in plan
             else plan["expected_parameters"])[cfg["backbone"]]
    if result.get("parameters") != count or audit.get("parameters") != count:
        raise ValueError("Unexpected parameter count")
    if audit.get("test_arrays_read") is not False:
        raise ValueError("Training audit does not exclude test access")
    if (audit.get("manifest_sha256") != plan["manifest_sha256"]
            or audit.get("train_ids") != plan["train_ids"] or audit.get("val_ids") != plan["val_ids"]):
        raise ValueError("Training data/split provenance differs from plan")
    expected_sources = {"real": 0, "sim": 0, "legacy": 0}
    expected_sources[cfg["source"]] = cfg["steps"] * cfg["batch_size"]
    if audit.get("source_counts") != expected_sources:
        raise ValueError("Unexpected source sample budget")
    if not audit.get("sample_schedule_sha256"):
        raise ValueError("Missing sample schedule hash")
    if not (out / "checkpoint.pt").is_file() or not (out / "checkpoint.pt").stat().st_size:
        raise ValueError("Missing checkpoint")
    trace = result.get("trace", [])
    if not trace or trace[-1].get("step") != cfg["steps"]:
        raise ValueError("Missing final-step trace")
    if not all(math.isfinite(row["loss"]) and math.isfinite(row["elapsed_seconds"])
               and row["elapsed_seconds"] >= 0 for row in trace):
        raise ValueError("Invalid training trace")
    if plan.get("mode") == "b_main_pca64" and cfg["dino"] != "none":
        pca_audit = load_json(out / "pca.json")
        reference = plan["b_references"][item["b_reference_key"]]
        if (pca_audit.get("pca_sha256") != plan["pca_sha256"]
                or sha256(out / "pca.npz") != plan["pca_sha256"]
                or pca_audit.get("feature_scale_method") != "std of PC1 over visible train points"
                or not math.isclose(pca_audit.get("feature_scale", float("nan")),
                                    reference["feature_scale"], rel_tol=1e-6, abs_tol=1e-8)):
            raise ValueError("PCA bytes/global feature scaling differ from B main configuration")
    return {"result": result, "audit": audit, "checkpoint_sha256": sha256(out / "checkpoint.pt")}


def estimate_one(item, benchmarks, plan):
    sample = benchmarks[item["config"]["backbone"]]
    trace = sample["result"]["trace"]
    last = trace[-1]
    rate = last["elapsed_seconds"] / last["step"]
    earlier = [r for r in trace if r["step"] <= last["step"] / 2]
    if earlier:
        previous = earlier[-1]
        rate = max(rate, (last["elapsed_seconds"] - previous["elapsed_seconds"]) /
                   (last["step"] - previous["step"]))
    overhead = max(0., sample["runtime"]["wall_seconds"] - last["elapsed_seconds"])
    protocol = item["config"]["protocol"]
    factor = max(1., plan["val_targets"][protocol] /
                 plan["val_targets"][plan.get("benchmark_protocol", "text")])
    return item["config"]["steps"] * rate + overhead * factor


def validate_pair(first, second):
    a, b = first["audit"], second["audit"]
    for key in ("sample_schedule_sha256", "manifest_sha256", "train_ids_sha256",
                "train_ids", "val_ids", "source_counts", "updates", "train_files_sha256", "val_files_sha256"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Backbone comparison is not matched: {key}")


def compare_b_reference(item, product, plan):
    """Record evidence, without promoting reused validation predictions to new training."""
    reference = plan["b_references"][item["b_reference_key"]]
    folder = Path(reference["folder"])
    for name, expected in reference["files_sha256"].items():
        if sha256(folder / name) != expected:
            raise ValueError("B reference changed after planning")
    if not reference["audit_present"]:
        return {"reference": item["b_reference_key"], "status": "audit_missing", "fully_matched": False}
    a, b = load_json(folder / "audit.json"), product["audit"]
    fields = ("sample_schedule_sha256", "manifest_sha256", "train_ids_sha256", "train_ids",
              "val_ids", "source_counts", "updates", "train_files_sha256", "val_files_sha256")
    mismatches = [k for k in fields if a.get(k) is None or a.get(k) != b.get(k)]
    return {"reference": item["b_reference_key"],
            "status": "audit_fields_match" if not mismatches else "audit_mismatch",
            "checked_fields": list(fields), "mismatches": mismatches,
            "fully_matched": False,
            "note": "Provisional comparison; training-code provenance, precision/device differences and final freeze need review"}


def execute_plan(plan):
    root = Path(plan["output"])
    if load_json(root / "status.json").get("status") != "planned":
        raise FileExistsError("Plan has already been executed; create a new output")
    status = {"status": "running", "completed": [], "test_evaluated": False,
              "purpose": plan["purpose"], "time_budget_seconds": plan["max_seconds"]}
    started = time.monotonic()
    deadline = started + plan["max_seconds"]
    benchmarks, products = {}, {}
    write_json(root / "status.json", status)
    try:
        write_json(root / "runtime_environment.json", check_device(plan["device"]))
        for item in plan["runs"]:
            if sha256(item["config_file"]) != item["config_sha256"]:
                raise ValueError("Plan configuration changed before execution")
        for index, item in enumerate(plan["runs"]):
            remaining = deadline - time.monotonic()
            if item["stage"] == "development":
                estimate = estimate_one(item, benchmarks, plan)
                required = plan["timing_safety_factor"] * estimate + plan["reserved_seconds"]
                gate = {"before": item["name"], "remaining_seconds": remaining,
                        "estimated_seconds": estimate, "required_with_margin_seconds": required,
                        "allowed": remaining >= required, "scope": "one complete run"}
                status.setdefault("budget_gates", []).append(gate)
                if not gate["allowed"]:
                    status.update(status="budget_blocked", reason="Insufficient measured runtime budget; no step reduction")
                    break
            if remaining <= plan["reserved_seconds"]:
                status.update(status="budget_blocked", reason="Global runtime reserve reached")
                break
            label = f"{item['stage']}__{item['name']}"
            status["current"] = label
            write_json(root / "status.json", status)
            print(json.dumps({"starting": label, "steps": item["config"]["steps"]}), flush=True)
            runtime = run_process(item, root / "logs" / f"{label}.log", remaining - plan["reserved_seconds"])
            product = validate_product(item, plan)
            product["runtime"] = runtime
            write_json(root / "logs" / f"{label}.runtime.json", runtime)
            products[label] = product
            if item["stage"] == "benchmark":
                benchmarks[item["config"]["backbone"]] = product
            elif plan.get("mode") == "b_main_pca64":
                status.setdefault("b_reference_comparisons", {})[label] = compare_b_reference(item, product, plan)
            elif item["config"]["backbone"] == "pointnet2":
                validate_pair(products[f"development__{item['config']['protocol']}__small"], product)
            status["completed"].append(label)
            write_json(root / "status.json", status)
        else:
            status.update(status="complete")
            if plan.get("mode") == "b_main_pca64":
                status.update(provisional=True, benchmark_only=plan["benchmark_only"],
                              full_study=plan["full_study"], job_selection=plan["job_selection"],
                              fully_matched=False)
            else:
                status["matched_protocols"] = list(PROTOCOLS)
    except TimeoutError as exc:
        status.update(status="budget_blocked", reason=str(exc))
    except Exception as exc:
        status.update(status="failed", error_type=type(exc).__name__, reason=str(exc))
        raise
    finally:
        status["elapsed_seconds"] = time.monotonic() - started
        status["unfinished_runs"] = [r["name"] for r in plan["runs"] if r["stage"] == "development"
            and f"development__{r['name']}" not in status["completed"]]
        write_json(root / "status.json", status)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("objects", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--benchmark-steps", type=int, default=100)
    parser.add_argument("--max-seconds", type=float, default=7200)
    parser.add_argument("--b-handoff", type=Path)
    parser.add_argument("--pca", type=Path)
    parser.add_argument("--protocols", choices=PROTOCOLS, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--backbones", choices=BACKBONES, nargs="+")
    parser.add_argument("--arms", choices=ARMS, nargs="+")
    parser.add_argument("--text-v2-confirmation", help="Recorded explicit no-V3 confirmation; required for text extension")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    values = vars(args).copy()
    run_now = values.pop("run")
    plan = prepare_plan(**values)
    if run_now:
        status = execute_plan(plan)
        if status["status"] != "complete":
            raise SystemExit(3)
    else:
        print(Path(plan["output"]) / "plan.json")


if __name__ == "__main__":
    main()
