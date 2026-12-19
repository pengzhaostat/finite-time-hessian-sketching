"""Isolated ablations using the unchanged solver kernels of the paper."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "runtime_deps"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from hessian_ft_debiasing.benchmark_v2 import methods as M, runner as R
from hessian_ft_debiasing.benchmark_v2.problems import Problem

CASES = ("two_head_n512", "spread_head_noise_n128", "corn_protein")
CONTROLS = ("ft_full", "endpoint130")
ABLATIONS = ("ft_nonnegative125", "ft_zero25", "ft_signed130", "ft_coarse81",
             "endpoint300", "ft_nonnegative300", "ft_zero300")
ALL = CONTROLS + ABLATIONS
SUBSET = np.sort(np.random.default_rng(20261106).choice(300, 130, replace=False))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def load_case(case, rep, historical_arm="ft_retune"):
    if case == "corn_protein":
        base = ROOT / "student_runs/corn_comparison_20260920/main"
        path = base / "prepared.npz"
        z = np.load(path, allow_pickle=False)
        p = Problem("ridge", 1e-8, z["X"], z["Y"][:, 2], name=case)
        old = base / f"runs/response03_q256_rep{rep}_{historical_arm}"
        refx = np.load(old / "states.npz", allow_pickle=False)["reference_x"]
        val, grad = p.value_grad(refx)
        reference = dict(x=refx, value=val, objective_gap_upper_bound=float(grad@grad/(2*p.regularization)))
    else:
        base = ROOT / f"results/sampled_covariance_rework_20260920_rep{rep}"
        path = base / f"inputs/rep{rep}_{case}.npz"
        z = np.load(path, allow_pickle=False)
        p = Problem("ridge", float(z["regularization"]), z["X"], z["y"],
                    name=f"sampled_{case}_d128")
        old = base / f"runs/rep{rep}_{case}_q1024_{historical_arm}"
        refx = z["reference_x"]
        val, grad = p.value_grad(refx)
        reference = dict(x=refx, value=val, objective_gap_upper_bound=float(grad@grad/(2*p.regularization)))
    meta = json.loads((old / "metadata.json").read_text())
    mc = M.MethodConfig(**meta["method_config"])
    rc = R.RunConfig(**meta["run_config"])
    return p, reference, mc, rc, int(meta["seed"]), old, path


def grid(arm, min_b, ref, reg):
    if arm.startswith("endpoint"):
        n = 65 if arm == "endpoint130" else 150
        margin = max(1e-10*ref, np.finfo(float).eps)
        a = np.geomspace(max(reg*1e-4, margin), max(10*ref, reg), n)
        if min_b > 2*margin:
            a = np.unique(np.r_[-min_b+np.geomspace(margin, min_b, n), a])
        return a, None
    nt = {"ft_zero300": 300, "ft_nonnegative300": 60, "ft_coarse81": 9}.get(arm, 25)
    times = np.geomspace(.03, 128., nt)/ref
    positive = np.unique([0., reg, .1*ref, ref, 10*ref])
    if arm.startswith("ft_zero"):
        return np.zeros(nt), times
    a, t = np.repeat(positive, nt), np.tile(times, len(positive))
    if arm.startswith("ft_nonnegative"):
        return a, t
    exposures = [0., 4., 8., 12.] if arm == "ft_coarse81" else [0., 1.5, 3., 4.5, 6., 9., 12.]
    tn = np.tile(times, len(exposures))
    a = np.r_[a, -min_b-np.repeat(exposures, nt)/tn]
    t = np.r_[t, tn]
    if arm == "ft_signed130":
        assert len(a) == 300
        a, t = a[SUBSET], t[SUBSET]
    return a, t


def candidates(workspaces, g, arm, reg, batch):
    low = min(float(ws.eigenvalues.min()) for ws in workspaces)
    ref = max(float(np.median(np.concatenate([ws.eigenvalues for ws in workspaces]))), reg, 1e-12)
    a, t = grid(arm, low, ref, reg)
    d, hd = M._filtered(workspaces, g, a, t, batch_size=batch)
    score, scale, valid = M.scalar_scores(d, hd, g, reg, True, None)
    exposure = np.zeros(len(a)) if t is None else np.maximum(0., -(low+a)*t)
    valid &= exposure <= 12.+1e-10
    score[~valid] = np.inf
    if not np.any(valid):
        raise ValueError("No valid candidate")
    ix = int(np.argmin(score))
    return dict(a=a, t=t, d=d, hd=hd, score=score, scale=scale,
                exposure=exposure, valid=valid, ix=ix)


def direction(p, x, g, arm, config, seed, iteration, cache=None):
    ws, build = M._workspaces(p, p.curvature(x), config, seed, iteration, {})
    start = perf_counter()
    z = candidates(ws, g, arm, p.regularization, config.filter_worker_batch_size)
    i, c = z["ix"], len(z["a"])
    p.counters.candidate_count += c
    p.counters.communication_bytes_model += 8*config.workers*p.dimension*(2*c+1)
    s = z["scale"][i]
    return M.DirectionResult(direction=s*z["d"][:,i], hessian_direction=s*z["hd"][:,i],
        model_score=float(z["score"][i]), alpha=float(z["a"][i]),
        time=np.nan if z["t"] is None else float(z["t"][i]), scalar=float(s), raw_scalar=float(s),
        exposure=float(z["exposure"][i]), selected_family=arm, selected_m=config.m,
        candidate_count=c, build_seconds=build, select_seconds=perf_counter()-start,
        retuned=True, retune_reason="retune", selected_total_m=config.m*config.workers,
        worker_workspace_bytes_sum=sum(w.nbytes for w in ws),
        worker_workspace_bytes_max=max(w.nbytes for w in ws))


def run_job(job):
    case, rep, arm = job
    folder = HERE / "runs" / f"{case}_rep{rep}_{arm}"
    if (folder / "done.json").exists():
        return json.loads((folder / "done.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        p, ref, mc, rc, seed, old, path = load_case(case, rep)
        rows, states = [], []
        last_print = perf_counter()
        def monitor(row, x):
            nonlocal last_print
            states.append(x)
            rows.append(row)
            if perf_counter()-last_print > 30:
                print(f"PROGRESS {case} rep{rep} {arm} k={row['iteration']} gap={row['relative_gap_upper']:.3g}", flush=True)
                last_print=perf_counter()
            if int(row["iteration"]) % 10 == 0:
                pd.DataFrame(rows).to_csv(folder / "progress.csv", index=False)
        R.make_direction = direction
        print(f"START {case} rep{rep} {arm}", flush=True)
        frame, x, meta = R.run_solver(p, arm, mc, rc, ref, seed=seed, rep=rep, progress_callback=monitor)
        frame.to_csv(folder / "trajectory.csv", index=False)
        np.savez_compressed(folder / "states.npz", x=np.asarray(states), iterations=frame.iteration.to_numpy())
        reproduction = None
        if arm in CONTROLS:
            old_arm = "ft_retune" if arm == "ft_full" else "endpoint_retune"
            _, _, _, _, _, old, _ = load_case(case, rep, old_arm)
            orig = pd.read_csv(old / "trajectory.csv")
            origx = np.load(old / "states.npz")["x"]
            assert len(orig) == len(frame), (case, rep, arm, len(orig), len(frame))
            np.testing.assert_allclose(frame.relative_gap_upper, orig.relative_gap_upper, rtol=3e-6, atol=2e-10)
            np.testing.assert_allclose(states, origx, rtol=3e-6, atol=2e-7)
            for key in ("hvp_equivalents", "candidate_count", "communication_bytes_model"):
                np.testing.assert_array_equal(frame[key], orig[key])
            reproduction = dict(status="PASS", old_trajectory_sha256=sha(old / "trajectory.csv"),
                max_gap_abs_diff=float(np.max(np.abs(frame.relative_gap_upper-orig.relative_gap_upper))),
                max_state_abs_diff=float(np.max(np.abs(np.asarray(states)-origx))))
        meta.update(case=case, arm=arm, input_sha256=sha(path), reproduction=reproduction)
        dump(folder / "metadata.json", meta)
        last = frame.iloc[-1]
        result = dict(case=case, rep=rep, arm=arm, seed=seed, q=mc.workers,
            hit=bool(last.relative_gap_upper<=1e-4), iterations=int(last.iteration),
            final_gap=float(last.relative_gap_upper), status=meta["status"],
            hvps=int(last.hvp_equivalents), candidates=int(last.candidate_count),
            bytes=int(last.communication_bytes_model), seconds=float(meta["solver_seconds"]),
            trajectory_sha256=sha(folder / "trajectory.csv"), reproduction=reproduction)
        dump(folder / "done.json", result)
        print(f"END {case} rep{rep} {arm}: k={result['iterations']} gap={result['final_gap']:.3g}", flush=True)
        return result


def replay_job(job):
    case, rep = job
    folder = HERE / "one_step" / f"{case}_rep{rep}"
    if (folder / "done.json").exists():
        return json.loads((folder / "done.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with threadpool_limits(1):
        p, ref, mc, rc, seed, old, path = load_case(case, rep)
        states = np.load(old / "states.npz")["x"]
        original = pd.read_csv(old / "trajectory.csv")
        for k in [0,1,2,5,10]:
            if k >= len(states)-1:
                continue
            x=states[k]
            _,g=p.value_grad(x)
            # Diagnostic reference enters only the ray-loss denominator.
            error=x-ref["x"]
            energy=float(error@(p.X.T@(p.X@error)/p.n+p.regularization*error))
            ws,_=M._workspaces(p,p.curvature(x),mc,seed,k,{})
            payload={}
            for arm in ALL:
                z=candidates(ws,g,arm,p.regularization,mc.filter_worker_batch_size)
                i=z["ix"]
                for key in ("a","t","score","scale","exposure","valid"):
                    if z[key] is not None: payload[f"{arm}_{key}"]=z[key]
                loss=1+2*float(z["score"][i])/energy
                if arm == "ft_full":
                    np.testing.assert_allclose(z["score"][i],original.iloc[k+1].model_score,rtol=3e-6,atol=1e-12)
                rows.append(dict(case=case,rep=rep,iteration=k,arm=arm,ray_loss=loss,
                    model_score=float(z["score"][i]),alpha=float(z["a"][i]),
                    time=None if z["t"] is None else float(z["t"][i]),
                    exposure=float(z["exposure"][i]),candidates=len(z["a"])))
            np.savez_compressed(folder/f"scores_k{k}.npz",**payload)
    pd.DataFrame(rows).to_csv(folder/"scores.csv",index=False)
    result=dict(case=case,rep=rep,rows=len(rows),status="PASS",input_sha256=sha(path),
                old_states_sha256=sha(old/"states.npz"),score_sha256=sha(folder/"scores.csv"))
    dump(folder/"done.json",result)
    print(f"REPLAY {case} rep{rep}: {len(rows)} family/state records",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["controls","ablations","replay"])
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    source_files=[HERE/"PROTOCOL.md",Path(__file__),*sorted((ROOT/"src/hessian_ft_debiasing").rglob("*.py")),
                  ROOT/"scripts/run_corn_comparison.py"]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in source_files}
    manifest=HERE/"FROZEN_MANIFEST.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())["source_sha256"]==hashes,"Frozen source changed"
    else:
        dump(manifest,dict(created=datetime.now(timezone.utc).isoformat(),source_sha256=hashes,
             cases=CASES,reps=[0,1,2],arms=ALL,subset_indices=SUBSET.tolist(),numpy=np.__version__,python=sys.version))
    if args.mode=="ablations":
        for case in CASES:
            for rep in range(3):
                for arm in CONTROLS:
                    gate=HERE/"runs"/f"{case}_rep{rep}_{arm}"/"done.json"
                    assert gate.exists() and json.loads(gate.read_text())["reproduction"]["status"]=="PASS"
    jobs=([(case,rep) for case in CASES for rep in range(3)] if args.mode=="replay" else
          [(case,rep,arm) for case in CASES for rep in range(3)
           for arm in (CONTROLS if args.mode=="controls" else ABLATIONS)])
    worker=replay_job if args.mode=="replay" else run_job
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker,job) for job in jobs]):
            results.append(future.result())
            dump(HERE/f"{args.mode}_progress.json",results)
    dump(HERE/f"{args.mode}_complete.json",results)
    print(f"COMPLETE {args.mode}: {len(results)} jobs",flush=True)


if __name__=="__main__":
    main()
