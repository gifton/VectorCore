"""Check the CodeQL version-update group against the workflow's action names."""
import json
from pathlib import Path
import re
import subprocess
import unittest


GITHUB = Path(__file__).resolve().parents[3] / ".github"


def read_yaml(path):
    command = ["ruby", "-ryaml", "-rjson", "-e",
               "puts JSON.generate(YAML.safe_load(File.read(ARGV[0])))", path]
    return json.loads(subprocess.check_output(command, text=True, timeout=15))


def version_group(name, groups):
    def matches(patterns):
        return any(re.fullmatch(re.escape(pattern).replace(r"\*", ".*"), name, re.IGNORECASE)
                   for pattern in patterns)

    for label, rule in groups.items():
        if rule.get("applies-to", "version-updates") != "version-updates":
            continue
        if matches(rule.get("patterns", ["*"])) and not matches(rule.get("exclude-patterns", [])):
            return label
    return None


class DependabotGroupTests(unittest.TestCase):
    def test_codeql_steps_share_one_version_update_group(self):
        updates = read_yaml(GITHUB / "dependabot.yml")["updates"]
        actions = next(update for update in updates
                       if update["package-ecosystem"] == "github-actions" and update.get("directory") == "/")
        groups = actions.get("groups", {})
        jobs = read_yaml(GITHUB / "workflows/codeql.yml")["jobs"]
        names = {step["uses"].split("@", 1)[0]
                 for job in jobs.values() for step in job.get("steps", []) if "uses" in step}
        witnesses = {"github/codeql-action/init", "github/codeql-action/analyze", "actions/checkout"}
        self.assertEqual(witnesses - names, set(), "missing workflow action for the grouping check")

        group = version_group("github/codeql-action/init", groups)
        self.assertIsNotNone(group, "CodeQL init needs a version-update group")
        self.assertEqual({name for name in names if version_group(name, groups) == group},
                         {name for name in names if name.startswith("github/codeql-action/")})
