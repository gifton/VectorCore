#!/usr/bin/env python3
"""Bounded real CLI selection/gating matrix. Each child retains command/status/files."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("v02_capture", ROOT / "Scripts/ci/check_benchmark_build_modes.py")
helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();binary=args.binary.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[]
    def run(name,arguments,expected_ids=None,exit_code=0,strict=False,scopes=("reused-input",),unavailable=(),repeats=1):
        folder=out/name;folder.mkdir();report=folder/"report.json"
        command=[binary,*arguments,"--min-time","0","--repeats",str(repeats),"--samples","2","--format","json","--out",report]
        if strict:command.append("--strict-correctness")
        helper.run(command,folder,"run",expected=exit_code)
        status=json.loads((folder/"run.json").read_text())["exit"]
        row={"name":name,"exit":status,"executableSHA256":helper.sha(binary)}
        if expected_ids is not None:
            value = json.loads(report.read_text())
            cases, metadata = value["results"], value["metadata"]
            actual = [case["name"] for case in cases]
            require(sorted(actual) == sorted(expected_ids), (name, actual, expected_ids))
            require(sorted(metadata["selectedCaseIDs"]) == sorted(expected_ids), (name, "selected case IDs"))
            require(all(case["iterations"] == 2 * repeats and case["samples"] == 2 for case in cases),
                    (name, "sample or iteration count"))
            require(metadata["schemaVersion"] == 3 and metadata["measurementBoundaryVersion"] == "V04-boundaries-1",
                    (name, "report schema or measurement boundary"))
            require(metadata["statisticUnit"] == "per-sample-average-ns-per-operation" and
                    metadata["invocationStatisticUnit"] == "per-sample-average-ns-per-invocation" and
                    sorted(metadata["unavailableCaseIDs"]) == sorted(unavailable), (name, "statistic units or unavailable cases"))
            for case in cases:
                boundary = case["boundary"]
                label = (name, case["name"])
                require(boundary["version"] == "V04-boundary-1" and boundary["timingScope"] in scopes, label)
                require(boundary["unitsPerInvocation"] == case["unitCount"], label)
                require(boundary["consumer"] and boundary["route"] and boundary["fixture"]["version"] == "V02-inputs-1",
                        label)
                require(len(case["sampleNsPerOperation"]) == 2 and case["medianNsPerOperation"] > 0 and
                        case["stddevNsPerOperation"] >= 0, label)
                invocation = case["sampleNsPerInvocation"][0]
                scaled = case["sampleNsPerOperation"][0] * boundary["unitsPerInvocation"]
                require(abs(scaled - invocation) <= 1e-6 * invocation, label)
                require(case["sampleIterations"] == [repeats, repeats] and len(case["sampleNsPerInvocation"]) == 2 and
                        case["warmupIterations"] >= 1, label)
            if strict:
                require(status == int(bool(value["failures"])), (name, status, value["failures"]))
            row.update(actualCases=len(actual), failures=value["failures"], metadata=metadata)
            rows.append(row)
            return value
        require(not report.exists(), (name, "invalid configuration produced a run"))
        rows.append(row)
        return None
    for d in [512,768,1536]:
        run(f"dot-optimized-{d}",["--suites","dot","--dims",str(d),"--filter","*.optimized"],[f"dot.{d}.optimized"])
        run(f"dot-exclude-{d}",["--suites","dot","--dims",str(d),"--exclude","*.generic"],[f"dot.{d}.optimized"])
        run(f"distance-mixed-{d}",["--suites","distance","--dims",str(d),"--filter","dist.euclidean.*,dist.cosine.*","--exclude","*.generic"],[f"dist.euclidean.{d}.optimized",f"dist.cosine.{d}.optimized"])
        run(f"normalize-exact-{d}",["--suites","normalize","--dims",str(d),"--filter",f"normalize.success.{d}.optimized"],[f"normalize.success.{d}.optimized"])
        family=[f"batch.cosine.{d}.N2.optimized-{strategy}.{provider}" for provider in ["sequential","parallel","automatic"] for strategy in ["fused","preNorm"]]
        value=run(f"cosine-pairs-{d}",["--suites","batch","--dims",str(d),"--batch-ns","2","--filter","batch.cosine.*"],family)
        require(len(value["abComparisons"]) == 3, 'expected three cosine comparisons')
        value=run(f"no-ab-cosines-{d}",["--suites","batch","--dims",str(d),"--batch-ns","2","--filter","batch.cosine.*","--no-ab"],family)
        require(not value.get("abComparisons"), 'unexpected cosine comparison')
        pair=[f"batch.{metric}.{d}.N2.generic.sequential" for metric in ["euclidean2","euclidean"]]
        value=run(f"ab-only-complete-{d}",["--suites","batch","--dims",str(d),"--batch-ns","2","--ab-only","--filter",f"batch.euclidean*.{d}.N2.generic.sequential"],pair)
        require(len(value["abComparisons"]) == 1, 'expected one comparison')
        run(f"ab-only-incomplete-{d}",["--suites","batch","--dims",str(d),"--batch-ns","2","--ab-only","--filter",pair[0]],exit_code=1)
        for strict in [False,True]:
            # Exercise the explicit relative limit independently of the matrix route's default absolute bound.
            relative_limit = 1e-6
            absolute_limit = 1.0
            value = run(f"matrix-{d}-strict-{int(strict)}",
                        ["--suites", "matrix", "--dims", str(d), "--batch-ns", "3",
                         "--max-rel-error", str(relative_limit), "--max-abs-error", str(absolute_limit)],
                        [f"matrix.euclidean2.{d}.N3.optimized"], exit_code=(0, 1) if strict else 0, strict=strict)
            correctness = value["results"][0]["correctness"]
            require(correctness["status"] == "valid" and correctness["samples"] == 9, 'correctness status or sample count')
            exceeds_limit = correctness["maxRelError"] > relative_limit or correctness["maxAbsError"] > absolute_limit
            require(bool(value["failures"]) == exceeds_limit, 'strict correctness exit threshold')
        run(f"soa-{d}",["--suites","batch","--dims",str(d),"--batch-ns","100","--prefer-soa","--filter","*.optimized-soa"],[f"batch.euclidean2.{d}.N100.optimized-soa"])
        count=(12*1024*1024)//(d*4)+1
        for metric in ["euclidean2","cosine"]:
            run(f"fp16-{d}-{metric}",["--suites","batch","--dims",str(d),"--batch-ns",str(count),"--use-mixed-precision","--filter",f"batch.{metric}.*.optimized-fp16"],[f"batch.{metric}.{d}.N{count}.optimized-fp16"])
        run(f"fp16-ineligible-{d}",["--suites","batch","--dims",str(d),"--batch-ns","2","--use-mixed-precision","--filter","*.optimized-fp16"],exit_code=1)
    # Pair counts under --ab-only, one child per (width, provider). The per-case cost is dominated by the harness's fixed 200 ms
    # warmup, not by N, so the work is divided across children (6 pairs and 12 cases each) instead of shrinking N. Pairs are
    # provider-local, so each child is complete. Across the nine children the declared families keep their V02 counts under
    # boundary-declared pairing: 36 euclidean2-vs-euclidean and 18 cosine-prenorm-vs-fused.
    family_counts={"euclidean2_vs_euclidean":0,"cosine_prenorm_vs_fused":0}
    for d in [512,768,1536]:
        for provider in ["sequential","parallel","automatic"]:
            ids=[f"batch.{metric}.{d}.N{n}.{variant}.{provider}" for n in [2,3] for metric in ["euclidean2","euclidean"] for variant in ["generic","optimized"]]
            ids+=[f"batch.cosine.{d}.N{n}.optimized-{strategy}.{provider}" for n in [2,3] for strategy in ["fused","preNorm"]]
            value=run(f"ab-only-{d}-{provider}",["--suites","batch","--dims",str(d),"--batch-ns","2,3","--ab-only","--filter","*."+provider],ids)
            require(not value["abMissingSides"], 'missing comparison side')
            for comparison in value["abComparisons"]:
                family_counts[comparison["family"]]+=1
                require(comparison["leftBoundary"]["timingScope"] == comparison["rightBoundary"]["timingScope"] == "reused-input", 'comparison timing scopes differ')
                require(comparison["purpose"] and comparison["allowedDifferences"], 'comparison purpose or allowed differences missing')
    require(family_counts == {"euclidean2_vs_euclidean":36,"cosine_prenorm_vs_fused":18}, family_counts)
    # Opt-in boundary suite: exact IDs per width, unavailable SoA-FP16 entries with their reason, no A/B rows, correctness on
    # every executable companion, FP16 error statistics, and a selection of only unavailable entries exits 1.
    for d in [512,768,1536]:
        executable=[f"batch.euclidean2.{d}.N{n}.{v}" for n in [2,3] for v in ["aos-fp32-reused","aos-fp32-setup","soa-fp32-reused","soa-fp32-setup","aos-fp16-reused","aos-fp16-setup","consumer-only"]]
        executable+=[f"matrix.euclidean2.{d}.N{n}.consumer-only" for n in [2,3]]
        missing=[f"batch.euclidean2.{d}.N{n}.soa-fp16-{v}" for n in [2,3] for v in ["reused","setup"]]
        value=run(f"boundary-{d}",["--suites","boundary","--dims",str(d),"--batch-ns","2,3"],executable,
                  scopes=("reused-input","setup-inclusive","consumer-only"),unavailable=missing,repeats=256)
        require(not value.get("abComparisons") and not value["abMissingSides"], 'unexpected boundary comparisons')
        require(sorted(entry["name"] for entry in value["unavailable"]) == sorted(missing), 'unavailable boundary names')
        require(all("sqrt" in entry["reason"] and entry["boundary"]["route"].startswith("unavailable: ")
                    for entry in value["unavailable"]), "unavailable boundary reasons")
        # Nothing is constructed or prepared for an entry that is never invoked (checked on the real CLI output).
        for entry in value["unavailable"]:
            boundary = entry["boundary"]
            require(boundary["inclusions"]["inputConstruction"] == "notApplicable" and
                    boundary["inclusions"]["inputPreparation"] == "notApplicable" and
                    any("unavailable; never invoked" in note for note in boundary["notes"]), entry["name"])
        require(value["metadata"]["harnessCalibration"].startswith("not used (fixed --repeats 256"), 'fixed-repeat calibration')
        for case in value["results"]:
            require(case["correctness"]["status"] == "valid" and case["correctness"]["samples"] > 0, case["name"])
            require(case["boundary"]["consumer"] == "u64-bitfold-sink-v1" and case["boundary"].get("comparison") is None, case["name"])
            if "fp16" in case["name"]:
                require(case["correctness"]["maxAbsError"] > 0, case["name"])
    # Auto-scaling (no --repeats) copes with sub-tick consumer-only bodies: the run that failed nondeterministically before the
    # geometric calibration. Run three times; each must succeed and record the calibration rule. --min-time 0.005 keeps each child inside the 15 s bound
    # (12 cases x 9 samples at the default 0.2 s would not); the unmodified-default run is recorded separately in the report evidence.
    for attempt in range(3):
        folder=out/f"boundary-consumer-auto-{attempt}";folder.mkdir();report=folder/"report.json"
        helper.run([binary,"--suites","boundary","--dims","512,768,1536","--batch-ns","3,17","--filter","*consumer-only","--samples","9","--min-time","0.005","--format","json","--out",report],folder,"run",expected=0)
        auto=json.loads(report.read_text())
        require(len(auto["results"]) == 12, len(auto["results"]))
        calibration = auto["metadata"]["harnessCalibration"]
        require(calibration.startswith("V04-calibration-2") and "clock tick" in calibration, "clock calibration rule")
        require(all(len(c["sampleNsPerInvocation"]) == 9 and min(c["sampleIterations"]) > 1 for c in auto["results"]), 'clock calibration iterations')
        require(not any("Unusable benchmark clock interval" in f["reason"] for f in auto["failures"]), 'unusable benchmark clock')
        rows.append({"name":f"boundary-consumer-auto-{attempt}","exit":0,"executableSHA256":helper.sha(binary)})
    run("boundary-only-unavailable",["--suites","boundary","--dims","512","--batch-ns","2","--filter","*soa-fp16*"],exit_code=1)
    run("boundary-excluded-never-run",["--suites","boundary","--dims","512","--batch-ns","2","--filter","*.aos-fp32-reused"],["batch.euclidean2.512.N2.aos-fp32-reused"],repeats=256)
    run("memory-copy-only",["--suites","memory","--dims","1","--filter","mem.copy.1"],["mem.copy.1"])
    run("memory-exclude",["--suites","memory","--dims","1","--exclude","mem.copy.*,mem.fill.*"],["mem.alloc.aligned.1","mem.pool.acquire.1"])
    run("noop-regex",["--suites","noop","--dims",str(sys.maxsize),"--filter-mode","regex","--filter","scalar"],["noop.scalar-add"])
    run("empty",["--suites","noop","--filter","no-match"],exit_code=1)
    run("bad-regex",["--suites","noop","--filter-mode","regex","--filter","["],exit_code=1)
    for option in ["--use-underscored","--no-use-underscored","--release-size","--no-release-size"]:
        run("unsupported-"+option[2:],["--suites","noop",option],exit_code=1)
    helper.write_json(out/"result.json",{"marker":"V02_SELECTION_COMPLETE","cases":rows})
    print("V02_SELECTION_COMPLETE",len(rows))


if __name__=="__main__":main()
