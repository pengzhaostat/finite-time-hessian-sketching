"""Fresh frozen-filter moments and quality-aware FT reuse; see the contract."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student_t
from threadpoolctl import threadpool_info, threadpool_limits

from hessian_ft_debiasing.benchmark_v2.ensemble import (
    SOURCE_NAMES, FAMILY_NAMES, ActionMoments, FrozenFilter, WorkerPolicy,
    source_vectors, candidate_grid, all_candidate_actions, selected_actions,
    select_from_pilot, ray_losses,
)
from hessian_ft_debiasing.benchmark_v2.methods import (
    MethodConfig, build_workspace, draw_sketch,
)
from hessian_ft_debiasing.benchmark_v2.problems import quadratic_problem
from hessian_ft_debiasing.benchmark_v2.runner import (
    RunConfig, reference_solution, run_solver, hitting_times,
)
from hessian_ft_debiasing.benchmark_v2.calibration import run_scipy_lbfgs
from run_many_worker_study import sha, dump, save_matrix, problem_from_case, pair_summary


QUALITY_ARMS = {
    "ft_plain_retune": ("ft_signed", False, "retune"),
    "ft_plain_reuse": ("ft_signed", False, "once"),
    "ft_plain_quality": ("ft_signed", False, "quality"),
    "ft_calibrated_retune": ("ft_signed", True, "retune"),
    "ft_calibrated_reuse": ("ft_signed", True, "once"),
    "ft_calibrated_quality": ("ft_signed", True, "quality"),
    "endpoint_admissible_calibrated": ("endpoint_admissible", True, "retune"),
    "iclr_fixed_original": ("iclr_fixed", False, "retune"),
}
QUALITY_CASES = ["quad:polynomial:500:1000:broad", "quad:multibulk:500:1000:gradient",
                 "logistic:correlated:1500:150", "softmax:factor:1000:60"]


def source_snapshot(output):
    paths = list((ROOT / "src" / "hessian_ft_debiasing").rglob("*.py"))
    paths += list((ROOT / "tests").glob("test_ensemble*.py"))
    paths += [Path(__file__), ROOT/"scripts"/"run_many_worker_study.py",
              ROOT/"scripts"/"audit_ensemble_nsgd.py",
              ROOT / "protocols" / "ENSEMBLE_NSGD_CONTRACT_20260913.md"]
    receipts = {}
    for source in paths:
        if source.is_file():
            relative = source.relative_to(ROOT)
            target = output / "sources" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            receipts[str(target.relative_to(output))] = sha(target)
    return receipts


def summarize(frame, group, metrics):
    rows = []
    for key, part in frame.groupby(group, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group, key))
        row["replications"] = len(part)
        for metric in metrics:
            values = part[metric].to_numpy(float)
            values = values[np.isfinite(values)]
            mean = float(values.mean()) if len(values) else np.nan
            width = (float(student_t.ppf(.975, len(values)-1) * values.std(ddof=1)/np.sqrt(len(values)))
                     if len(values) > 1 else np.nan)
            row.update({metric+"_mean": mean, metric+"_ci95_low": mean-width,
                        metric+"_ci95_high": mean+width})
        rows.append(row)
    return pd.DataFrame(rows)


def worker(curvature, d, m, seed, phase, pool, index):
    rng = np.random.default_rng(np.random.SeedSequence([seed, phase, pool, index]))
    return build_workspace(curvature, draw_sketch("gaussian", m, d, rng))


def moments_suite(args, output, manifest):
    d, m = (80, 8) if args.smoke else (500, 16)
    repetitions = args.reps or (1 if args.smoke else 5)
    pilot_n, moment_n = (16, 64) if args.smoke else (256, 4096)
    pools = 2 if args.smoke else 4
    qs = [1, 4, 16, 64] if args.smoke else [1, 4, 16, 64, 256, 1024]
    target_q = 1024
    manifest.update(d=d, m=m, repetitions=repetitions, pilot_workers=pilot_n,
                    moment_workers=moment_n, assessment_pools=pools, q_values=qs,
                    selection_target_q=target_q, seed_base=2026091801,
                    source_names=SOURCE_NAMES, families=FAMILY_NAMES,
                    rng_namespaces={"source":11, "pilot":101, "moments":201, "rays":301},
                    pilot_passes=2, selection="bias-corrected pilot mean moments; target q=1024",
                    safety="fixed worker-local positive-endpoint fallback; not original ICLR",
                    uncertainty_unit="independent replication; pool averages within replication",
                    moment_bounds="plug-in diagnostics, not statistical confidence certificates")
    selections, moment_rows, ray_rows, resources, crossovers = [], [], [], [], []
    for rep in range(repetitions):
        seed = manifest["seed_base"] + 1009*rep
        problem = quadratic_problem(d, "polynomial", 1000., seed)
        gradients, fold = source_vectors(problem.diagonal, problem.regularization, m, seed)
        h, reg = problem.diagonal, problem.regularization
        a = h+reg
        curvature = problem.curvature(np.zeros(d))
        rep_dir = output / f"rep_{rep}"
        rep_dir.mkdir()
        np.savez_compressed(rep_dir/"inputs.npz", h=h, regularization=reg,
                            gradients=gradients, fold=fold, seed=seed)
        print(f"REP {rep} pilot d={d} m={m} workers={pilot_n}", flush=True)
        start = perf_counter()
        spectra = np.array([worker(curvature,d,m,seed,101,0,j).eigenvalues for j in range(pilot_n)])
        reference = max(float(np.median(spectra)), reg, 1e-12)
        candidates, policy = candidate_grid(reference, float(spectra.min()), reg,
                                            time_points=3 if args.smoke else 9,
                                            endpoint_points=9 if args.smoke else 65)
        # The second deterministic pass avoids keeping q worker workspaces.
        # Both passes are charged, while the unique pilot sample size is pilot_n.
        pilot = ActionMoments(np.tile(gradients.T, (len(candidates),1)))
        pilot_fallback = np.zeros(len(candidates), dtype=int)
        max_candidate_bytes = 0
        for j in range(pilot_n):
            ws = worker(curvature,d,m,seed,101,0,j)
            ds, hds, fallback, _ = all_candidate_actions(ws, gradients, candidates, policy)
            pilot.update(ds.reshape(-1,d), (hds+reg*ds).reshape(-1,d))
            pilot_fallback += fallback
            max_candidate_bytes = max(max_candidate_bytes, ds.nbytes+hds.nbytes)
        chosen, scores = select_from_pilot(candidates, pilot, len(SOURCE_NAMES), target_q)
        pilot_stats = pilot.statistics()
        candidate_rows = []
        for ci, c in enumerate(candidates):
            for si, source in enumerate(SOURCE_NAMES):
                index = ci*len(SOURCE_NAMES)+si
                candidate_rows.append({"candidate_index":ci, "source":source, **c.record(),
                    "score":float(scores[ci,si]), "fallback_fraction":pilot_fallback[ci]/pilot_n,
                    **{k:float(v[index]) for k,v in pilot_stats.items()}})
        pd.DataFrame(candidate_rows).to_csv(rep_dir/"pilot_candidates.csv", index=False)
        np.savez_compressed(rep_dir/"pilot_moments.npz", mean=pilot.mean, mean_ad=pilot.mean_ad,
                            mean_alignment=pilot.mean_alignment, centered_a=pilot.centered_a,
                            centered_alignment=pilot.centered_alignment, count=pilot.count)
        selected = tuple(candidates[row["candidate_index"]] for row in chosen)
        selected_g = np.column_stack([gradients[:,row["source_index"]] for row in chosen])
        for row in chosen:
            row.update(rep=rep, seed=seed, reference=reference, pilot_minimum=float(spectra.min()),
                       endpoint_margin=policy.endpoint_margin, exposure_cap=policy.exposure_cap)
        selections.extend(chosen)
        dump(rep_dir/"selected.json", {"selected":chosen, "policy":asdict(policy),
                                      "candidates":[c.record() for c in candidates]})
        resources.append({"rep":rep, "phase":"pilot", "seconds":perf_counter()-start,
            "unique_workers":pilot_n, "workspace_builds":2*pilot_n,
            "hvp_equivalents":2*pilot_n*m, "eigendecompositions":2*pilot_n,
            "filter_rhs_evaluations":pilot_n*len(candidates)*len(SOURCE_NAMES),
            "worker_workspace_bytes":ws.nbytes, "candidate_output_bytes_proxy":max_candidate_bytes,
            "coordinator_mean_arrays_bytes":pilot.mean.nbytes+pilot.mean_ad.nbytes,
            "stored_small_spectra_bytes":spectra.nbytes})
        del pilot
        stats = ActionMoments(selected_g.T)
        mean_diagonal = np.zeros((len(chosen),d))
        fallback_counts = np.zeros(len(chosen),dtype=int)
        maximum_exposure = np.zeros(len(chosen))
        start = perf_counter()
        for j in range(moment_n):
            ws = worker(curvature,d,m,seed,201,0,j)
            ds, hds, diag, fallback, exposure = selected_actions(
                ws, selected_g, selected, policy, diagonal_mean=True)
            stats.update(ds, hds+reg*ds)
            mean_diagonal += (diag-mean_diagonal)/(j+1)
            fallback_counts += fallback
            maximum_exposure = np.maximum(maximum_exposure, exposure)
            if (j+1) % 1024 == 0:
                print(f"REP {rep} moments {j+1}/{moment_n}", flush=True)
        resources.append({"rep":rep, "phase":"moments", "seconds":perf_counter()-start,
            "unique_workers":moment_n, "workspace_builds":moment_n,
            "hvp_equivalents":moment_n*m, "eigendecompositions":moment_n,
            "filter_rhs_evaluations":moment_n*len(chosen), "worker_workspace_bytes":ws.nbytes,
            "candidate_output_bytes_proxy":ds.nbytes+hds.nbytes+diag.nbytes,
            "coordinator_mean_arrays_bytes":stats.mean.nbytes+stats.mean_ad.nbytes+mean_diagonal.nbytes,
            "stored_small_spectra_bytes":0})
        raw = stats.statistics()
        diagonal_action = mean_diagonal*selected_g.T
        mean_norm_rb = np.sum(diagonal_action**2*a,axis=1)
        variance_rb_raw = raw["second_moment"]-mean_norm_rb
        omega = np.maximum(variance_rb_raw,0.) / np.maximum(mean_norm_rb,np.finfo(float).tiny)
        rinf = ray_losses(selected_g.T,diagonal_action,a)
        rinf_full = ray_losses(selected_g.T,stats.mean,a)
        for k, row in enumerate(chosen):
            moment_rows.append({**row,"workers":moment_n,
                "rinf_diagonal":float(rinf[k]),"rinf_full_mean":float(rinf_full[k]),
                "mean_norm2_diagonal":float(mean_norm_rb[k]),
                "variance_diagonal_raw":float(variance_rb_raw[k]),
                "variance_full":float(raw["variance"][k]), "omega":float(omega[k]),
                "fallback_fraction":fallback_counts[k]/moment_n,
                "maximum_proposed_exposure":float(maximum_exposure[k]),
                "head_newton_energy":float(np.sum(selected_g[h>fold,k]**2/a[h>fold])),
                "d1":float(np.sum(h/a)), "d2":float(np.sum((h/a)**2)), "fold":fold})
        np.savez_compressed(rep_dir/"moments.npz", mean=stats.mean, mean_ad=stats.mean_ad,
                            mean_diagonal=mean_diagonal, centered_a=stats.centered_a,
                            mean_alignment=stats.mean_alignment, count=stats.count,
                            selected_gradients=selected_g, **raw)
        for si, source in enumerate(SOURCE_NAMES):
            ft = si*len(FAMILY_NAMES)
            for offset, family in enumerate(FAMILY_NAMES[1:],1):
                ep = ft+offset
                gap = rinf[ep]-rinf[ft]
                threshold = (omega[ft]+6*omega[ep])/gap if gap>0 else np.nan
                crossovers.append({"rep":rep,"seed":seed,"source":source,"baseline":family,
                                   "mean_ray_gap":float(gap),"q_sufficient_plugin":float(threshold),
                                   "omega_ft":float(omega[ft]),"omega_endpoint":float(omega[ep])})
        start = perf_counter()
        saved_directions, saved_pool, saved_q = [], [], []
        for pool in range(pools):
            cumulative = np.zeros_like(stats.mean)
            guard = np.zeros(len(chosen),dtype=int)
            for j in range(max(qs)):
                ws = worker(curvature,d,m,seed,301,pool,j)
                ds,hds,_,fallback,_ = selected_actions(ws, selected_g, selected, policy)
                cumulative += ds
                guard += fallback
                q=j+1
                if q not in qs:
                    continue
                directions=cumulative/q
                loss=ray_losses(selected_g.T,directions,a)
                saved_directions.append(directions.copy())
                saved_pool.append(pool)
                saved_q.append(q)
                for k,row in enumerate(chosen):
                    ray_rows.append({**row,"pool":pool,"q":q,"ray_loss":float(loss[k]),
                        "fallback_fraction":guard[k]/q,
                        "bound_upper_plugin":float((rinf[k]+omega[k]/q)/(1+omega[k]/q)),
                        "bound_lower_plugin":float(max(0.,rinf[k]-6*omega[k]/q))})
            print(f"REP {rep} assessment pool {pool+1}/{pools}",flush=True)
        resources.append({"rep":rep,"phase":"rays","seconds":perf_counter()-start,
            "unique_workers":pools*max(qs),"workspace_builds":pools*max(qs),
            "hvp_equivalents":pools*max(qs)*m,"eigendecompositions":pools*max(qs),
            "filter_rhs_evaluations":pools*max(qs)*len(chosen),"worker_workspace_bytes":ws.nbytes,
            "candidate_output_bytes_proxy":ds.nbytes+hds.nbytes,
            "coordinator_mean_arrays_bytes":cumulative.nbytes,
            "stored_small_spectra_bytes":0})
        np.savez_compressed(rep_dir/"ray_directions.npz",directions=np.array(saved_directions),
                            pool=np.array(saved_pool),q=np.array(saved_q))
        pd.DataFrame(selections).to_csv(output/"selected_filters.csv",index=False)
        pd.DataFrame(moment_rows).to_csv(output/"moments.csv",index=False)
        pd.DataFrame(ray_rows).to_csv(output/"rays.csv",index=False)
        pd.DataFrame(resources).to_csv(output/"resources.csv",index=False)
        pd.DataFrame(crossovers).to_csv(output/"crossovers.csv",index=False)
        manifest["completed_replications"]=rep+1
        dump(output/"manifest.json",manifest)
    rays=pd.DataFrame(ray_rows)
    rep_rays=rays.groupby(["rep","seed","source","family","q"],as_index=False)[
        ["ray_loss","fallback_fraction"]].mean()
    rep_rays.to_csv(output/"ray_replication_means.csv",index=False)
    summarize(rep_rays,["source","family","q"],["ray_loss","fallback_fraction"]).to_csv(
        output/"ray_summary.csv",index=False)
    pair_summary(rep_rays,["rep","seed","source","q"],"ray_loss","ft","endpoint_guarded",
                 label="family").to_csv(output/"paired_ray.csv",index=False)
    summarize(pd.DataFrame(moment_rows),["source","family"],
              ["rinf_diagonal","rinf_full_mean","omega","fallback_fraction"]).to_csv(
                  output/"moment_summary.csv",index=False)
    pair_summary(pd.DataFrame(moment_rows),["rep","seed","source"],"rinf_diagonal",
                 "ft","endpoint_guarded",label="family").to_csv(output/"paired_mean_ray.csv",index=False)


def quality_suite(args,output,manifest):
    cases=args.cases or (["quad:polynomial:40:1000:broad","logistic:correlated:100:15"]
                        if args.smoke else QUALITY_CASES)
    reps=args.reps or (1 if args.smoke else 3)
    m,q=(4,4) if args.smoke else (16,64)
    rc=RunConfig(max_iterations=12 if args.smoke else 120, tolerance=1e-4,
                 count_tolerances=(1e-2,1e-4),compute_initial_diagnostics=False,
                 max_solver_seconds=10. if args.smoke else 90.,track_quadratic_sources=True)
    manifest.update(cases=cases,repetitions=reps,m=m,q=q,run_config=asdict(rc),
                    seed_base=2026091901,arms=QUALITY_ARMS,problems={},runs=[])
    frames,records=[],[]
    for ci,case in enumerate(cases):
        for rep in range(reps):
            seed=manifest["seed_base"]+ci*100003+rep*1009
            problem=problem_from_case(case,seed)
            key=problem.name+f"__rep{rep}"
            inputs=output/"inputs"/key
            inputs.mkdir(parents=True)
            if problem.kind=="quadratic":
                np.savez_compressed(inputs/"quadratic.npz",diagonal=problem.diagonal,linear=problem.linear)
            else:
                save_matrix(inputs/"training.npz",problem.X,problem.y)
            reference=reference_solution(problem,max_iterations=4000)
            np.savez_compressed(inputs/"reference.npz",x=reference["x"])
            manifest["problems"][key]={"case":case,"seed":seed,"rep":rep,"kind":problem.kind,
                "regularization":problem.regularization,"classes":problem.classes,
                "name":problem.name,"dimension":problem.dimension,"n":problem.n,
                "input_directory":str(inputs.relative_to(output)),
                "reference":{k:v for k,v in reference.items() if k!="x"}}
            jobs=["lbfgs_native",*QUALITY_ARMS]
            order=np.random.default_rng(np.random.SeedSequence([seed,1917])).permutation(len(jobs))
            for index in order:
                arm=jobs[index]
                label=key+"__"+arm
                print("RUN "+label,flush=True)
                method,scalar,policy=QUALITY_ARMS.get(arm,("lbfgs_scipy",False,"retune"))
                mc=MethodConfig(m=m,workers=q,scalar_rescale=scalar,tuning_policy=policy,
                                endpoint_points=65,quality_tolerance=.10)
                if arm=="lbfgs_native":
                    frame,x,meta=run_scipy_lbfgs(problem,mc,rc,reference,seed=seed,rep=rep)
                else:
                    frame,x,meta=run_solver(problem,method,mc,rc,reference,seed=seed,rep=rep)
                frame["method"],frame["solver_method"],frame["workers"]=arm,method,0 if arm=="lbfgs_native" else q
                frame["qm_over_dimension"]=frame.workers*m/problem.dimension
                frame["modeled_data_collectives"]=frame.objective_calls+frame.hessian_block_calls
                final_value,final_gradient=problem.value_grad(x)
                active=frame[frame.iteration>0]
                checks={"finite":bool(np.isfinite(frame.objective).all() and np.isfinite(x).all()),
                    "monotone":bool(np.all(np.diff(frame.objective)<=1e-10*max(1.,abs(frame.iloc[0].objective)))),
                    "final_objective":bool(np.isclose(final_value,frame.iloc[-1].objective,rtol=1e-10,atol=1e-11)),
                    "final_gradient":bool(np.isclose(np.linalg.norm(final_gradient),frame.iloc[-1].gradient_norm,rtol=1e-9,atol=1e-10)),
                    "reference":bool(meta["reference_adequate_for_tolerance"]),
                    "zero_hvp_native":arm!="lbfgs_native" or bool(frame.hvp_equivalents.eq(0).all()),
                    "plain_scalar":scalar or arm=="lbfgs_native" or bool(active.scalar.eq(1).all())}
                record={**meta,"label":label,"problem_key":key,"method":arm,"checks":checks,
                        "passed":all(checks.values()),"iterations":int(frame.iloc[-1].iteration),
                        "final_gap":float(frame.iloc[-1].relative_gap_upper)}
                records.append(record)
                frames.append(frame)
                frame.to_csv(output/"runs"/(label+".csv"),index=False)
                np.savez_compressed(output/"runs"/(label+".npz"),x=x)
                dump(output/"runs"/(label+".json"),record)
                print(f"  {meta['status']} rounds={record['iterations']} gap={record['final_gap']:.3g} "
                      f"candidates={int(frame.iloc[-1].candidate_count)} seconds={meta['solver_seconds']:.2f}",flush=True)
                if not record["passed"]:
                    raise AssertionError(record)
                manifest["runs"]=records
                dump(output/"manifest.json",manifest)
            all_frames=pd.concat(frames,ignore_index=True)
            all_frames.to_csv(output/"trajectory.csv",index=False)
            counts=hitting_times(all_frames,rc.count_tolerances,rc.max_iterations)
            counts.to_csv(output/"hitting_times.csv",index=False)
    manifest["completed_solver_runs"]=len(records)
    counts["case"]=counts.problem.map({info["name"]:info["case"] for info in manifest["problems"].values()})
    summarize(counts,["case","method","tolerance"],
              ["restricted_iterations","solver_seconds","hvp_equivalents","candidate_count",
               "terminal_relative_gap"]).to_csv(output/"summary.csv",index=False)
    for scalar in ("plain","calibrated"):
        pair_summary(counts,["problem","rep","seed","tolerance"],"restricted_iterations",
                     "ft_"+scalar+"_quality","ft_"+scalar+"_retune").to_csv(
                         output/f"paired_{scalar}_quality_vs_retune.csv",index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=["moments","quality"],required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--reps",type=int)
    parser.add_argument("--cases",nargs="+")
    parser.add_argument("--blas-threads",type=int,default=4)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.reps is not None and args.reps<1:
        raise ValueError("Replications must be positive")
    output=args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing campaign: {output}")
    output.mkdir(parents=True)
    (output/"runs").mkdir()
    manifest={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"suite":args.suite,
              "arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              "historical_results_used":False,"source_snapshots":source_snapshot(output),
              "environment":{"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,
                             "platform":platform.platform()}}
    with threadpool_limits(limits=args.blas_threads):
        manifest["environment"]["threadpools"]=threadpool_info()
        dump(output/"manifest.json",manifest)
        (moments_suite if args.suite=="moments" else quality_suite)(args,output,manifest)
    manifest["complete"]=True
    dump(output/"manifest.json",manifest)
    dump(output/"artifact_hashes.json",{str(p.relative_to(output)):sha(p)
         for p in sorted(output.rglob("*")) if p.is_file()})
    print(f"COMPLETE {args.suite} {output}",flush=True)


if __name__=="__main__":
    main()
