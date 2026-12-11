#!/usr/bin/env python3
"""Descriptive placement observations; not a performance gate or a fit rebaseline.

Builds an ordinary-import Swift Release consumer. Quality mode requires numpy,
scipy and numba plus the caller's pinned upstream umap_.py source. Its three
functions (including their JIT decorators) are executed from that source's AST.
No upstream code or Python dependency is added to the Swift package.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import zipfile

UPSTREAM_SHA256 = "1441f803cf35a3412172c9d598f3ed6309e21dcfc4e416e4e677163faf05af88"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def command(args):
    return subprocess.check_output(args, stdin=subprocess.DEVNULL, text=True, stderr=subprocess.STDOUT, timeout=120).strip()


def build(root, output):
    revision = command(["git", "-C", str(root), "rev-parse", "HEAD"])
    snapshot = output / "VectorCore"
    archive = output / "source.zip"
    subprocess.run(["git", "archive", "--format=zip", "--output", str(archive), revision],
                   cwd=root, check=True, timeout=120)
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(snapshot)
    archive.unlink()
    package = output / "consumer"
    source = package / "Sources" / "Probe"
    source.mkdir(parents=True, exist_ok=True)
    # JSON string literals also quote paths accepted by Swift here (ordinary paths).
    manifest = ('// swift-tools-version: 6.0\nimport PackageDescription\n'
                'let package = Package(name: "PlacementObservation", platforms: [.macOS(.v15)], '
                'dependencies: [.package(name: "VectorCore", path: ' + json.dumps(str(snapshot)) + ')], '
                'targets: [.executableTarget(name: "Probe", dependencies: '
                '[.product(name: "VectorCore", package: "VectorCore")])])\n')
    (package / "Package.swift").write_text(manifest)
    (source / "main.swift").write_text((snapshot / "Scripts/validation/UMAPPlacementProbe.swift").read_text())
    (source / "BuildRevision.swift").write_text(f'let placementBuildRevision = "{revision}"\n')
    args = ["swift", "build", "--package-path", str(package), "-c", "release", "--product", "Probe"]
    with (output / "build.log").open("w") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
    return Path(command(args + ["--show-bin-path"])) / "Probe"


def run_probe(binary, payload, output, name):
    source, target, timing = (output / (name + suffix) for suffix in (".input.json", ".output.json", ".time.txt"))
    save(source, payload)
    with source.open("rb") as stdin, target.open("wb") as stdout, timing.open("wb") as stderr:
        subprocess.run(["/usr/bin/time", "-l", str(binary)], stdin=stdin, stdout=stdout, stderr=stderr,
                       check=True, timeout=600)
    result = json.loads(target.read_text())
    match = re.search(r"(\d+)\s+maximum resident set size", timing.read_text())
    result["processPeakRSSBytes"] = int(match.group(1)) if match else None
    result["inputSHA256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    return result


def fixtures():
    # Frozen analytic maps: reference coordinates and held-out targets come from
    # the same known parameterization, not from a new UMAP fit or a tuned optimizer.
    grid = [(x / 4, y / 4) for y in range(-8, 9) for x in range(-8, 9)]
    held = [(x / 4 + 0.09, y / 4 + 0.13) for y in range(-7, 8, 2) for x in range(-7, 8, 2)]
    lift = lambda p: [p[0], p[1], 0.4 * p[0] * p[1], 0.3 * (p[0] ** 2 - p[1] ** 2)]
    yield "warped-grid", [lift(p) for p in grid], [lift(p) for p in held], grid, held, "euclidean"
    angles = [(-2.8 + i * 5.6 / 160) for i in range(161)]
    held_angles = [-2.75 + i * 5.5 / 63 for i in range(64)]
    helix = lambda t: [math.cos(t), math.sin(t), 0.12 * t, 0.15 * math.cos(2 * t)]
    mapped = lambda t: [t, 0.25 * math.sin(2 * t)]
    yield "helix", [helix(t) for t in angles], [helix(t) for t in held_angles], \
        [mapped(t) for t in angles], [mapped(t) for t in held_angles], "euclidean"
    # Angular ties/scalar multiples, duplicate original vectors with conflicting
    # map coordinates, and exact matches are deliberately retained.
    refs = [[1, 0], [2, 0], [1, 0], [0, 1], [0, 2], [-1, 0], [0, -1], [1, 1]]
    coords = [[-0.0, 0], [4, 0], [8, 0], [0, 4], [0, 8], [-4, 0], [0, -4], [2, 2]]
    queries = [[1, 0], [3, 0], [0, 3], [0.75, 0.25], [-0.75, 0.25], [0.25, -0.75], [2, 2], [0, 1]]
    targets = [[0, 0], [4, 0], [0, 6], [2, 1], [-3, 1], [1, -3], [2, 2], [0, 4]]
    yield "ties-and-duplicates", refs, queries, coords, targets, "cosine"


def upstream_functions(source):
    import numpy as np
    import scipy
    import scipy.sparse
    import numba
    text = source.read_text()
    if hashlib.sha256(source.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("upstream source differs from the reviewed initializer")
    names = {"smooth_knn_dist", "compute_membership_strengths", "init_graph_transform"}
    selected = [node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in selected} != names:
        raise ValueError("upstream function set is incomplete")
    namespace = {"np": np, "scipy": scipy, "numba": numba, "SMOOTH_K_TOLERANCE": 1e-5,
                 "MIN_K_DIST_SCALE": 1e-3, "NPY_FLOATMAX": np.finfo(np.float32).max,
                 "FASTMATH_FLAGS": {"nsz", "arcp", "contract", "afn", "reassoc"}}
    # Preserve AST bodies and decorators; the attached transform uses these
    # constants and local_connectivity=max(0, 1-1), i.e. zero.
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def quality(binary, source, output):
    import numpy as np
    import scipy
    import scipy.sparse
    import numba
    upstream = upstream_functions(source)
    reports = []
    for name, refs, queries, coords, targets, metric in fixtures():
        payload = dict(references=refs, queries=queries, coordinates=[x for row in coords for x in row],
                       dimensions=2, neighbors=min(8, len(refs)), metric=metric)
        result = run_probe(binary, payload, output, name)
        rows, degree = len(queries), payload["neighbors"]
        distances = np.array(result["distances"], dtype=np.float64).reshape(rows, degree)
        indices = np.array(result["indices"], dtype=np.int32).reshape(rows, degree)
        coordinates = np.array(coords, dtype=np.float32)
        # The consumer baseline uses all these neighbors, 1/(distance + 0.001).
        weights = 1 / (distances + 0.001)
        inverse = (np.sum(weights[:, :, None] * coordinates[indices], axis=1) / weights.sum(axis=1)[:, None]).astype(np.float32)
        d32 = np.ascontiguousarray(distances, dtype=np.float32)
        sigmas, rhos = upstream["smooth_knn_dist"](d32, float(degree), local_connectivity=0.0)
        rr, cc, vv, _ = upstream["compute_membership_strengths"](indices, d32, sigmas, rhos, bipartite=True)
        graph = scipy.sparse.coo_matrix((vv, (rr, cc)), shape=(rows, len(refs))).tocsr()
        graph.eliminate_zeros()
        original = upstream["init_graph_transform"](graph, coordinates)
        actual = np.array(result["coordinates"], dtype=np.float32).reshape(rows, 2)
        targets = np.array(targets, dtype=np.float32)
        # Quadrant labels are geometric, fixed independently of any method.
        label = lambda xy: (xy[:, 0] >= 0).astype(int) + 2 * (xy[:, 1] >= 0).astype(int)
        reference_labels, target_labels = label(coordinates), label(targets)
        methods = {}
        for method, points in (("rowLocalMembershipV1", actual), ("inverse-distance", inverse), ("upstream-initializer", original)):
            errors = np.linalg.norm(points.astype(np.float64) - targets, axis=1)
            nearest = np.argsort(np.sum((points[:, None, :] - coordinates[None, :, :]) ** 2, axis=2), axis=1, kind="stable")[:, :5]
            methods[method] = {"medianError": float(np.median(errors)), "p95Error": float(np.percentile(errors, 95)),
                               "fiveNeighborLabelAgreement": float(np.mean(reference_labels[nearest] == target_labels[:, None]))}
        save(output / (name + ".comparison.json"), {"methods": methods, "targets": targets.tolist(),
             "placement": actual.tolist(), "inverse": inverse.tolist(), "upstream": original.tolist(),
             "upstreamSigmas": sigmas.tolist(), "upstreamRhos": rhos.tolist()})
        reports.append({"fixture": name, "references": len(refs), "queries": rows, "metric": metric,
                        "inputSHA256": result["inputSHA256"], "methods": methods})
    return {"sourceSHA256": UPSTREAM_SHA256, "numpy": np.__version__, "scipy": scipy.__version__,
            "numba": numba.__version__, "python": sys.version, "fixtures": reports}


def generated(rows, dimensions, seed):
    state = seed
    result = []
    for _ in range(rows):
        row = []
        for _ in range(dimensions):
            state = (state * 1664525 + 1013904223) & 0xffffffff
            row.append(((state >> 8) % 2001 - 1000) / 1024)
        result.append(row)
    return result


def performance(binary, output):
    reports = []
    shapes = [(q, r, d) for q in (1, 32) for r in (512, 5000) for d in (64, 768)] + [(257, 128, 64)]
    for q, r, d in shapes:
        refs, queries = generated(r, d, 12345), generated(q, d, 98765)
        coords = [value for row in generated(r, 2, 45678) for value in row]
        for metric in ("euclidean", "cosine"):
            for route in ("built", "supplied"):
                name = f"performance-{q}-{r}-{d}-{metric}-{route}"
                result = run_probe(binary, dict(references=refs, queries=queries, coordinates=coords, dimensions=2,
                                   neighbors=15, metric=metric, route=route, samples=7), output, name)
                times = sorted(result["milliseconds"])
                reports.append(dict(queries=q, references=r, dimensions=d, metric=metric, route=route,
                    medianMS=statistics.median(times), p95NearestRankMS=times[math.ceil(0.95 * len(times)) - 1],
                    processPeakRSSBytes=result["processPeakRSSBytes"], thermalBefore=result["thermalBefore"],
                    thermalAfter=result["thermalAfter"], inputSHA256=result["inputSHA256"]))
                print(f'{name}: median {statistics.median(times):.3f} ms', flush=True)
    return reports


def words(binary, output):
    reports = []
    for name, refs, queries, coords, _, metric in fixtures():
        payload = dict(references=refs, queries=queries, coordinates=[x for row in coords for x in row],
                       dimensions=2, neighbors=min(8, len(refs)), metric=metric)
        observations = [run_probe(binary, payload, output, f"words-{name}-{i}") for i in range(3)]
        keys = ("words", "suppliedWords", "indices", "distanceWords", "rowOffsets")
        for run, row in enumerate(observations[1:], start=2):
            for key in keys:
                if row[key] != observations[0][key]:
                    raise ValueError(f"Cross-process {key} mismatch for fixture {name}, run {run}")
        digest = hashlib.sha256(json.dumps({key: observations[0][key] for key in keys}, sort_keys=True).encode()).hexdigest()
        reports.append({"fixture": name, "processes": 3, "wordsSHA256": digest})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--binary", type=Path, help="reuse a Probe that reports its build revision via --revision")
    parser.add_argument("--mode", choices=("all", "quality", "performance", "words"), default="all")
    args = parser.parse_args()
    if args.mode in ("all", "quality") and args.upstream is None:
        parser.error("quality observations require --upstream /path/to/pinned/umap_.py")
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = args.binary.resolve() if args.binary else build(root, output)
    revision = command([str(binary), "--revision"])
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Probe did not report a full build revision")
    metadata = {"revision": revision, "observerRevision": command(["git", "-C", str(root), "rev-parse", "HEAD"]),
                "observerDirty": command(["git", "-C", str(root), "status", "--porcelain"]),
                "binarySHA256": hashlib.sha256(binary.read_bytes()).hexdigest(), "platform": platform.platform(),
                "swift": command(["swift", "--version"]), "xcode": command(["xcodebuild", "-version"]),
                "hardware": command(["sysctl", "-n", "hw.model", "machdep.cpu.brand_string"]),
                "power": command(["pmset", "-g", "batt"]), "thermal": command(["pmset", "-g", "therm"]),
                "mode": args.mode}
    save(output / "metadata.json", metadata)
    if args.mode in ("all", "words"):
        save(output / "words.json", words(binary, output))
    if args.mode in ("all", "quality"):
        save(output / "quality.json", quality(binary, args.upstream, output))
    if args.mode in ("all", "performance"):
        save(output / "performance.json", performance(binary, output))
    print(str(output), flush=True)


if __name__ == "__main__":
    main()
