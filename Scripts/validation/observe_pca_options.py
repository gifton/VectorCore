#!/usr/bin/env python3
"""One-host Release PCA observations; descriptive evidence, not a performance gate.

Run on macOS with --output pointing at a new evidence directory. Uses only the
Python standard library and an ordinary-import Swift consumer.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def command(args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.STDOUT, timeout=120).strip()


def swift_string(value):
    return '"' + ''.join('\\\\' if c == '\\' else '\\"' if c == '"' else
                         f'\\u{{{ord(c):x}}}' if ord(c) < 32 else c for c in value) + '"'


def source_identity(root):
    names = command(["git", "ls-files", "Sources", "Package.swift"], root).splitlines()
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def summarize(result, timing):
    required = {"configuration", "rows", "dimensions", "cap", "fitRows", "mode", "selected", "milliseconds",
                "fingerprint", "thermalBefore", "thermalAfter", "lowPowerMode", "warmups", "samples", "seed", "varianceTarget"}
    if not isinstance(result, dict) or not required.issubset(result):
        raise ValueError("incomplete PCA probe result")
    counts = ("rows", "dimensions", "cap", "fitRows", "selected", "warmups", "samples", "seed")
    if any(type(result[key]) is not int for key in counts):
        raise ValueError("invalid integer probe field")
    if (result["mode"] not in ("fixed", "target", "plain", "white")
            or min(result["rows"], result["fitRows"]) < 2 or not 0 < result["cap"] < result["dimensions"]
            or result["seed"] != 67 or type(result["varianceTarget"]) is not float or result["varianceTarget"] != 0.9):
        raise ValueError("invalid PCA case identity")
    if (type(result["lowPowerMode"]) is not bool or any(type(result[k]) is not int or result[k] not in range(4)
                                                        for k in ("thermalBefore", "thermalAfter"))):
        raise ValueError("invalid probe power or thermal state")
    fingerprint = result["fingerprint"]
    if (not isinstance(fingerprint, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", fingerprint)
            or int(fingerprint) > (1 << 64) - 1):
        raise ValueError("expected a decimal UInt64 fingerprint")
    times = result["milliseconds"]
    if (result["configuration"] != "release" or result["warmups"] != 1 or result["samples"] != 7
            or not isinstance(times, list) or len(times) != 7 or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times)):
        raise ValueError("invalid Release timing samples")
    if (not 1 <= result["selected"] <= result["cap"]
            or (result["mode"] != "target" and result["selected"] != result["cap"])):
        raise ValueError("invalid retained count")
    match = re.search(r"^\s*(\d+)[ \t]+maximum resident set size[ \t]*$", timing, re.M)
    if not match or int(match.group(1)) <= 0:
        raise ValueError("missing process peak RSS")
    return dict(result, medianMS=statistics.median(times),
                p95NearestRankMS=sorted(times)[math.ceil(0.95 * len(times)) - 1],
                processPeakRSSBytes=int(match.group(1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    revision = command(["git", "rev-parse", "HEAD"], root)
    status = command(["git", "status", "--porcelain", "--untracked-files=all"], root)
    if status:
        raise ValueError("PCA observations require a clean checkout")
    output.mkdir(parents=True, exist_ok=False)
    inputs = source_identity(root)
    environment = {"revision": revision, "sourceSHA256": inputs, "status": status,
        "swift": command(["swift", "--version"]), "xcode": command(["xcodebuild", "-version"]),
        "macOS": command(["sw_vers"]), "architecture": platform.machine(),
        "hardware": command(["sysctl", "-n", "hw.model"]),
        "cpu": command(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memoryBytes": command(["sysctl", "-n", "hw.memsize"]),
        "powerBefore": command(["pmset", "-g", "batt"]),
        "thermalBefore": command(["pmset", "-g", "therm"])}
    for path in (Path(__file__), root / "Scripts/validation/PCAOptionsProbe.swift"):
        environment[path.name + "SHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(output / "environment.json", environment)
    package = output / "consumer"
    source = package / "Sources" / "Probe"
    source.mkdir(parents=True)
    (package / "Package.swift").write_text(
        '// swift-tools-version: 6.0\nimport PackageDescription\n'
        'let package = Package(name: "PCAObservation", platforms: [.macOS(.v15)], '
        'dependencies: [.package(name: "VectorCore", path: ' + swift_string(str(root)) + ')], '
        'targets: [.executableTarget(name: "Probe", dependencies: '
        '[.product(name: "VectorCore", package: "VectorCore")])])\n')
    (source / "main.swift").write_bytes((root / "Scripts/validation/PCAOptionsProbe.swift").read_bytes())
    build = ["swift", "build", "--package-path", str(package), "-c", "release", "--product", "Probe"]
    with (output / "build.log").open("w") as log:
        subprocess.run(build, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
    binary = Path(command(build + ["--show-bin-path"])) / "Probe"
    cases = [(n, d, k, mode, n) for n in (500, 5000) for d in (384, 1024)
             for k in (10, 30, 50) for mode in ("fixed", "target", "plain", "white")]
    cases += [(5000, d, k, mode, 500) for d in (384, 1024) for k in (10, 30, 50)
              for mode in ("plain", "white")]
    reports = []
    for case in cases:
        name = "-".join(map(str, case))
        stdout, timing = output / (name + ".json"), output / (name + ".time.txt")
        with stdout.open("w") as out, timing.open("w") as err:
            subprocess.run(["/usr/bin/time", "-l", str(binary), *map(str, case)],
                           stdout=out, stderr=err, check=True, timeout=600)
        result = json.loads(stdout.read_text())
        observed = tuple(result[k] for k in ("rows", "dimensions", "cap", "mode", "fitRows"))
        if observed != case:
            raise ValueError(f"wrong case identity: {observed}")
        report = summarize(result, timing.read_text())
        reports.append(report)
        print(f'{name}: {report["medianMS"]:.3f} ms', flush=True)
    if (source_identity(root) != inputs or command(["git", "rev-parse", "HEAD"], root) != revision
            or command(["git", "status", "--porcelain", "--untracked-files=all"], root) != status):
        raise ValueError("checkout or library sources changed during measurement")
    save(output / "summary.json", {"environment": environment, "cases": reports,
        "powerAfter": command(["pmset", "-g", "batt"]),
        "thermalAfter": command(["pmset", "-g", "therm"])})


if __name__ == "__main__":
    main()
