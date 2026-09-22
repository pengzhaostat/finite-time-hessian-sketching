"""Independent numerical/provenance audit of a completed many-worker campaign."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits


def digest(path):
    path = Path(str(path).replace("\\", "/"))
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def matrix(path):
    path = Path(str(path).replace("\\", "/"))
    with np.load(path, allow_pickle=False) as a:
        X = (sparse.csr_matrix((a["data"], a["indices"], a["indptr"]), shape=tuple(a["shape"]))
             if str(a["format"]) == "csr" else a["X"].copy())
        return X, a["y"].copy()


def direct(kind, reg, classes, x, X=None, y=None, h=None, b=None):
    if kind == "quadratic":
        Ax = (h+reg)*x
        return float(.5*x@Ax-b@x), Ax-b
    if kind == "ridge":
        residual = X@x-y
        loss, grad = .5*np.mean(residual**2), X.T@residual/len(y)
    elif kind == "logistic":
        z = X@x
        residual = np.exp(-np.logaddexp(0., -z))-y
        loss, grad = np.mean(np.logaddexp(0., z)-y*z), X.T@residual/len(y)
    else:
        z = np.column_stack([X@x.reshape(X.shape[1], classes-1), np.zeros(len(y))])
        maximum = z.max(axis=1)
        exponential = np.exp(z-maximum[:, None])
        loss = np.mean(maximum+np.log(exponential.sum(axis=1))-z[np.arange(len(y)), y.astype(int)])
        residual = exponential/exponential.sum(axis=1, keepdims=True)
        residual[np.arange(len(y)), y.astype(int)] -= 1
        grad = (X.T@residual[:, :classes-1]).ravel()/len(y)
    return float(loss+.5*reg*(x@x)), np.asarray(grad).ravel()+reg*x


def require(value, message):
    if not bool(value):
        raise AssertionError(message)


def audit(output):
    manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    require(manifest["complete"], "Campaign incomplete")
    hashes = json.loads((output/"artifact_hashes.json").read_text())
    for filename, expected in hashes.items():
        require(digest(output/filename) == expected, f"Hash mismatch: {filename}")
    for filename, expected in manifest["source_snapshots"].items():
        require(digest(output/filename) == expected, f"Source snapshot mismatch: {filename}")
    require(not manifest["historical_results_used"], "Unexpected archived-result input")
    receipt = {"passed": True, "suite": manifest["suite"], "campaign": str(output),
               "hashed_files": len(hashes), "verified_source_snapshots": len(manifest["source_snapshots"])}
    if manifest["suite"] == "mechanism":
        frame = pd.read_csv(output/"mechanism.csv")
        arrays = np.load(output/"mechanism_vectors.npz", allow_pickle=False)
        for row in frame.itertuples():
            prefix = f"rep{row.rep}_{row.band}"
            g, h, d = arrays[prefix+"__gradient"], arrays[prefix+"__diagonal"], arrays[row.label]
            A = h+row.regularization
            require(np.isclose(np.sum(g*g/A), 1.), row.label+" normalization")
            numerator, denominator = g@d, np.sum(A*d*d)
            loss = np.sum(A*(g/A-d)**2)
            ray_loss = 1 - numerator**2/denominator
            require(np.isclose(loss, row.contraction, atol=1e-10), row.label+" contraction")
            require(np.isclose(ray_loss, row.ray_loss, atol=1e-10), row.label+" ray")
            require(np.isclose(np.sum((h/(h+row.fold))**2), row.m), row.label+" fold")
            require(np.isclose(row.qm_over_d, row.q*row.m/row.dimension), row.label+" rank ratio")
            if row.band == "head":
                require(np.all(g[h <= row.fold] == 0), row.label+" head support")
            if row.band == "below":
                require(np.all(g[h > row.fold] == 0), row.label+" below support")
        require(len(frame) == manifest["reps"]*3*len(manifest["worker_counts"])*5, "Missing mechanism cells")
        receipt["checked_directions"] = len(frame)
        return receipt
    trajectory = pd.read_csv(output/"trajectory.csv", low_memory=False)
    counts = pd.read_csv(output/"hitting_times.csv")
    problems = {}
    for key, info in manifest["problems"].items():
        directory = output/info["input_directory"].replace("\\", "/")
        for name, value in info["input_hashes"].items():
            require(digest(directory/name) == value, key+" input hash")
        if info["kind"] == "quadratic":
            with np.load(directory/"quadratic.npz") as a:
                kwargs = {"h": a["diagonal"].copy(), "b": a["linear"].copy()}
        else:
            X, y = matrix(directory/"training.npz")
            kwargs = {"X": X, "y": y}
        reg, classes, kind = info["regularization"], info["classes"], info["kind"]
        f0, g0 = direct(kind, reg, classes, np.zeros(info["dimension"]), **kwargs)
        xr = np.load(directory/"reference.npz")["x"]
        fr, gr = direct(kind, reg, classes, xr, **kwargs)
        ref = info["reference"]
        require(np.isclose(fr, ref["value"], atol=1e-11), key+" reference objective")
        require(gr@gr/(2*reg) <= ref["objective_gap_upper_bound"]+1e-15, key+" reference certificate")
        require(ref["objective_gap_upper_bound"]/(f0-fr) < manifest["run_config"]["tolerance"]/10, key+" reference adequacy")
        if "data" in info:
            ids = np.load(directory/"split_indices.npz")
            require(not np.intersect1d(ids["train"], ids["validation"]).size, key+" train/validation overlap")
            if not info["data"]["official_test_split"]:
                require(not np.intersect1d(np.r_[ids["train"], ids["validation"]], ids["test"]).size, key+" held-out overlap")
            selection = pd.read_csv(directory/"lambda_selection.csv").sort_values(["validation_loss", "regularization"], ascending=[True, False])
            require(np.isclose(selection.iloc[0].regularization, reg), key+" lambda selection")
        problems[key] = (info, kwargs, f0, g0, fr)
    checked = []
    for record in manifest["runs"]:
        label = record["label"]
        info, kwargs, f0, g0, fr = problems[record["problem_key"]]
        raw = pd.read_csv(output/"runs"/(label+".csv"))
        x = np.load(output/"runs"/(label+".npz"))["x"]
        subset = trajectory[(trajectory.problem == info["name"]) & (trajectory.rep == info["rep"])
                            & (trajectory.method == record["method"]) & (trajectory.workers == record["q"])].reset_index(drop=True)
        require(len(raw) == len(subset), label+" combined row count")
        pd.testing.assert_frame_equal(raw, subset[raw.columns], check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)
        require(np.array_equal(raw.iteration, np.arange(len(raw))), label+" iteration sequence")
        require(np.all(np.diff(raw.objective) <= 1e-10*max(1., abs(f0))), label+" objective monotonicity")
        require(np.isclose(raw.iloc[0].objective, f0), label+" common start")
        require(np.isclose(raw.iloc[0].gradient_norm, np.linalg.norm(g0)), label+" common gradient")
        require(raw.seed.eq(info["seed"]).all(), label+" seed")
        value, gradient = direct(info["kind"], info["regularization"], info["classes"], x, **kwargs)
        require(np.isclose(value, raw.iloc[-1].objective, atol=1e-10), label+" final objective")
        require(np.isclose(np.linalg.norm(gradient), raw.iloc[-1].gradient_norm, atol=1e-9), label+" final gradient")
        gaps = np.maximum(0., (raw.objective.to_numpy()-fr+info["reference"]["objective_gap_upper_bound"])/(f0-fr))
        require(np.allclose(gaps, raw.relative_gap_upper, atol=1e-10, rtol=1e-8), label+" gap trace")
        for tolerance in manifest["run_config"]["count_tolerances"]:
            row = counts[(counts.problem == info["name"]) & (counts.rep == info["rep"])
                         & (counts.method == record["method"]) & (counts.workers == record["q"])
                         & np.isclose(counts.tolerance, tolerance, rtol=0, atol=1e-12)].iloc[0]
            hit = np.flatnonzero(gaps <= tolerance)
            require(bool(row.hit) == bool(len(hit)), label+" hit flag")
            at = int(hit[0]) if len(hit) else len(raw)-1
            require(row.restricted_iterations == (at if len(hit) else manifest["run_config"]["max_iterations"]), label+" restricted count")
            for field in ("hvp_equivalents", "objective_calls", "gradient_calls", "solver_seconds", "candidate_count"):
                require(np.isclose(row[field], raw.iloc[at][field]), label+" hitting cost: "+field)
        active = raw[raw.iteration > 0]
        if record["method"] == "lbfgs_native":
            require(raw.hvp_equivalents.eq(0).all() and raw.curvature_builds.eq(0).all(), label+" native HVP")
        else:
            require(np.allclose(active.effective_scalar, active.scalar*active.step), label+" effective scalar")
            if record["method"] != "ft_calibrated_reuse":
                require(active.scalar.eq(1).all(), label+" unrequested scalar")
        require(np.allclose(raw.modeled_data_collectives, raw.objective_calls+raw.hessian_block_calls), label+" collective model")
        require(np.allclose(raw.qm_over_dimension, record["q"]*record["m"]/info["dimension"]), label+" nominal rank ratio")
        if "data" in info:
            X, y = matrix(output/info["input_directory"]/"test.npz")
            test_loss, _ = direct(info["kind"], 0., info["classes"], x, X=X, y=y)
            require(np.isclose(test_loss, record["test_metrics_at_final"]["test_loss"], atol=1e-10), label+" final test loss")
        require(record["passed"], label+" driver check")
        checked.append({"label": label, "passed": True})
    expected = len(problems)*(1+len(manifest["worker_counts"])*len(manifest["arms"]))
    require(len(checked) == expected, "Missing solver cells")
    require(len(counts) == expected*len(manifest["run_config"]["count_tolerances"]), "Missing hit records")
    receipt.update(checked_solver_runs=len(checked), checked_hit_records=len(counts), checked_problems=len(problems), runs=checked)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    campaign, receipt_path = args.campaign.resolve(), args.output.resolve()
    if receipt_path.exists() or receipt_path.is_relative_to(campaign):
        raise ValueError("Use a new receipt path outside the immutable campaign")
    with threadpool_limits(limits=4):
        receipt = audit(campaign)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
