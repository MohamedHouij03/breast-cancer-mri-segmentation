"""MAMA-MIA validation checks for the validated ACR5 export path.

The separate --provisional option in annotate_acr5.py records a failed gate and
writes exploratory results to a different folder. It does not authorize a validated export.

The order is enforced in code:
1. `configs/pipeline.json` is frozen. It must hold the chosen setting (`validation.frozen_key`), the
   setting it must beat (`validation.previous_key`), the decision rule and the hash of the pipeline
   code. This is all registered before any held-out set is scored.
2. `scripts/mamamia_volume_eval.py` scores a held-out role (`test`, `test_untouched`) on whole volumes,
   only with a frozen config and the frozen code, and only once (`require_frozen`).
3. The standard annotation and dataset build commands require `check` to pass. That means:
   - the config's parameters are exactly the validated setting;
   - the code is unchanged;
   - both held-out roles were scored completely, after the freeze;
   - the harness reproduces the earlier v1 test scores case by case;
   - every criterion of the registered decision rule is met
     (`validation.decision_rule.criteria`: role, metric, statistic, comparison, value).

The masks are scored against the MAMA-MIA expert masks. The expert masks are never an input of the
pipeline.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_MODULES = ("candidates.py", "consensus.py", "tracking.py", "medsam.py")
CHAIN_DEFAULTS = {"link": 0.3, "max_gap": 1}          # tracking.best_chains defaults, used by the evaluation
ROLES = ("test", "test_untouched")
PREFIX = "volume"                       # results/audit/volume_<role>_cases.csv, written by mamamia_volume_eval.py
REPORT_METRICS = ("vol_dice", "vol_iou", "vol_precision", "vol_recall", "vol_lesion_detect_rate", "vol_lesion_slice_sens",
                  "vol_lesion_slice_wrong", "vol_lesion_slice_missed", "vol_fp_slice_rate", "vol_missed_lesion_rate",
                  "vol_main_correct", "vol_discontinuities", "dice")
TIME = "%Y-%m-%d %H:%M:%S"


def code_sha256(root: Path) -> str:
    h = hashlib.sha256()
    for name in PIPELINE_MODULES:
        h.update(name.encode())
        h.update((root / "medsam_annotation" / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def parse_rule(v: str) -> dict:
    """Rule part of an evaluation key, e.g. "first|k5|chain-score_enh|o0.4|s0.5" or "last|baseline"."""
    f = v.split("|")
    if f[1] == "baseline":
        return {"mode": f[0], "k": 3, "rule": "baseline"}
    spec = {"mode": f[0], "k": int(f[1][1:]), "rule": f[2].split("-")[0], "node": (f[2].split("-") + ["score"])[1]}
    if spec["rule"] == "chain":
        spec.update(offset=float(f[3][1:]), secondary=float(f[4][1:]))
    return spec


def key_settings(key: str) -> dict:
    """Full evaluation key "<rule>|<output>|t<filter>" as the config fields it stands for."""
    rule, output, filt = key.rsplit("|", 2)
    s = parse_rule(rule)
    ref, _, frac = s["mode"].partition("-f")
    out = {"reference": ref, "persistence": float(frac) if frac else 0.75, "top_k": s["k"],
           "output": output, "min_agreement": float(filt[1:])}
    if s["rule"] == "baseline":
        out.update(rule="baseline")
    elif s["rule"] in ("score", "score_enh"):
        out.update(rule="score", node=s["rule"])
    else:
        out.update(rule="chain", node=s["node"], offset=s["offset"], secondary=s["secondary"], **CHAIN_DEFAULTS)
    return out


def config_settings(cfg: dict) -> dict:
    tr, v = cfg["tracking"], cfg["variant"]
    out = {"reference": tr["reference"], "persistence": float(tr.get("persistence", 0.75)), "top_k": tr["top_k"],
           "output": v["output"], "min_agreement": float(v["min_agreement"]), "rule": tr["rule"]}
    if tr["rule"] == "score":
        out["node"] = tr.get("node", "score")
    elif tr["rule"] == "chain":
        out.update(node=tr.get("node", "score"), offset=float(tr["offset"]), secondary=float(tr.get("secondary", 0.0)),
                   link=float(tr.get("link", 0.3)), max_gap=int(tr.get("max_gap", 1)))
    return out


def settings_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(config_settings(cfg), sort_keys=True).encode()).hexdigest()


def paired(a: pd.Series, b: pd.Series, resamples: int, seed: int, level: float) -> dict:
    ok = a.notna() & b.notna()                     # e.g. no expert lesion of >= 20 voxels: not defined
    a, b = a[ok], b[ok]
    d = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (resamples, len(d)))].mean(1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return {"cases": int(len(d)), "mean_frozen": float(a.mean()), "mean_previous": float(b.mean()),
            "mean_difference": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "equal": int((d == 0).sum())}


def _role_cases(root: Path, role: str) -> set:
    return set(json.loads((root / "configs" / "mamamia_cases.json").read_text())[role])


def require_frozen(cfg: dict, root: Path, role: str, variants, out: Path) -> dict:
    """Called by the evaluation before scoring a held-out role. Returns the run record to write."""
    val = cfg.get("validation") or {}
    problems = []
    for k in ("frozen_key", "previous_key", "decision_rule", "code_sha256", "registered_at"):
        if k not in val:
            problems.append(f"configs/pipeline.json has no validation.{k}: freeze the config first")
    if not problems:
        if code_sha256(root) != val["code_sha256"]:
            problems.append("pipeline code changed since the freeze")
        if key_settings(val["frozen_key"]) != config_settings(cfg):
            problems.append("validation.frozen_key does not match the config's tracking/variant parameters")
        for k in ("frozen_key", "previous_key"):
            if val[k] not in {f"{v}|{o}|t{t}" for v in variants for o in ("cv", "medsam_consensus", "hybrid", "medsam_phase")
                              for t in (0.0, 0.5, 0.7)}:
                problems.append(f"validation.{k} {val[k]!r} is not among the variants to score")
        rec = out / f"{PREFIX}_{role}_run.json"
        if rec.exists() and json.loads(rec.read_text()).get("completed"):
            problems.append(f"{role} was already scored ({rec.name}); a held-out role is scored once")
    if problems:
        raise SystemExit("Refusing to score held-out role " + role + ":\n- " + "\n- ".join(problems))
    return {"role": role, "variants": list(variants), "code_sha256": val["code_sha256"],
            "frozen_key": val["frozen_key"], "previous_key": val["previous_key"],
            "started_at": datetime.now().strftime(TIME), "completed": False}


def check(cfg: dict, root: Path) -> dict:
    """The gate before ACR5 annotation. Returns a report; report["passed"] says whether to go on."""
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        return ok

    val = cfg.get("validation") or {}
    need = ("frozen_key", "previous_key", "decision_rule", "code_sha256", "registered_at")
    if not add("config frozen with a registered decision rule", all(k in val for k in need) and "frozen_at" in cfg,
               f"missing: {[k for k in need if k not in val]}"):
        return {"passed": False, "checks": checks}
    rule = val["decision_rule"]
    add("config parameters are the validated setting", key_settings(val["frozen_key"]) == config_settings(cfg),
        f"{val['frozen_key']} vs {config_settings(cfg)}")
    add("pipeline code unchanged since the freeze", code_sha256(root) == val["code_sha256"])
    registered = datetime.strptime(val["registered_at"], TIME)
    out = root / "results" / "audit"
    frames, report = {}, {}
    for role in ROLES:
        rec_f, cases_f = out / f"{PREFIX}_{role}_run.json", out / f"{PREFIX}_{role}_cases.csv"
        if not add(f"{role}: scored", rec_f.exists() and cases_f.exists(), f"{rec_f.name}, {cases_f.name}"):
            continue
        rec = json.loads(rec_f.read_text())
        add(f"{role}: run completed", rec.get("completed"))
        add(f"{role}: scored after the decision rule was registered",
            datetime.strptime(rec["started_at"], TIME) >= registered, f"{rec['started_at']} vs {val['registered_at']}")
        add(f"{role}: scored with the frozen code and keys",
            rec["code_sha256"] == val["code_sha256"] and rec["frozen_key"] == val["frozen_key"]
            and rec["previous_key"] == val["previous_key"])
        df = pd.read_csv(cases_f)
        want = _role_cases(root, role)
        per = {}
        for k in ("frozen_key", "previous_key"):
            sub = df[df.variant == val[k]].set_index("case")
            add(f"{role}: all {len(want)} cases scored for {k}", set(sub.index) == want and sub.index.is_unique,
                f"{len(set(sub.index) & want)} of {len(want)}")
            per[k] = sub
        frames[role] = per
        if all(set(p.index) == want for p in per.values()):
            bs = rule["bootstrap"]
            report[role] = {m: paired(per["frozen_key"][m], per["previous_key"][m].reindex(per["frozen_key"].index),
                                      bs["resamples"], bs["seed"], bs["level"])
                            for m in REPORT_METRICS if m in per["frozen_key"]}
    ref = root / rule["reproduction"]["file"]
    if "test" in frames and ref.exists():
        old = pd.read_csv(ref)
        old = old[old.variant == rule["reproduction"]["variant"]].set_index("case").dice
        new = frames["test"]["previous_key"].dice
        common = old.index.intersection(new.index)
        diff = float((new[common] - old[common]).abs().max()) if len(common) else float("nan")
        add("harness reproduces the v1 test scores case by case", len(common) == len(old) and diff <= 1e-9,
            f"{len(common)} cases, max |difference| {diff:.2e}")
    else:
        add("harness reproduces the v1 test scores case by case", False, f"{ref} or test results missing")
    ops = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}
    for c in rule["criteria"]:
        r = report.get(c["role"], {}).get(c["metric"])
        v = None if r is None else r[c["statistic"]]
        add(f"{c['role']}: {c['metric']} {c['statistic']} {c['op']} {c['value']}",
            v is not None and np.isfinite(v) and ops[c["op"]](v, c["value"]), "not scored" if v is None else f"{v:+.4f}")
    return {"passed": all(c["ok"] for c in checks), "checked_at": datetime.now().strftime(TIME),
            "frozen_key": val["frozen_key"], "previous_key": val["previous_key"], "code_sha256": val["code_sha256"],
            "settings_sha256": settings_sha256(cfg), "results": report, "checks": checks}


def enforce(cfg: dict, root: Path) -> dict:
    rep = check(cfg, root)
    if not rep["passed"]:
        lines = [f"- {c['check']}: {'ok' if c['ok'] else 'FAILED'} {c['detail']}" for c in rep["checks"]]
        raise SystemExit("MAMA-MIA validation gate not passed; no ACR5 annotation is generated.\n" + "\n".join(lines))
    return rep
