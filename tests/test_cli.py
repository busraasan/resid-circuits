"""`residcircuits run`: the sbatch scripts and dependencies a dry run prints, and the manifest a job writes."""

import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from residcircuits import cli
from residcircuits.registry import MODELS

REPO = Path(__file__).resolve().parents[1]
PAPER_ENCODERS = 12  # distinct results directories the paper's encoding figures read (the ToM run is the sem run)


def _paths_file(d: Path) -> Path:
    keys = ("reference_results", "results", "moth_data", "tuckute_allroi_csv", "langloc_stimuli", "llm_modularity",
            "hf_cache")
    f = d / "paths.yaml"
    f.write_text(yaml.safe_dump({k: str(d / k) for k in keys}))
    return f


def dry_run(*args: str) -> dict[str, tuple[str, str]]:
    """{job name: (sbatch command, script)} that `run --dry-run` prints."""
    with tempfile.TemporaryDirectory() as d:
        env = {"RC_PATHS": str(_paths_file(Path(d)))}
        out = io.StringIO()
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
            cli.main(["run", "--results", f"{d}/root", "--dry-run", *args])
        assert not (Path(d) / "root").exists(), "a dry run wrote files"
    jobs = {}
    for block in out.getvalue().split("$ sbatch")[1:]:
        cmd, script = block.split("\n", 1)
        name = re.search(r"/run/[^/]+/(\S+)\.sbatch$", cmd)[1]
        jobs[name] = (cmd, script)
    return jobs


def deps(cmd: str) -> list[str]:
    m = re.search(r"--dependency=afterok:(\S+?)'? ", cmd)
    return re.findall(r"<([^>]+)>", m[1]) if m else []


def directive(script: str, key: str) -> str:
    return re.search(rf"^#SBATCH --{key}=(\S+)$", script, re.M)[1]


class DryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpt2 = dry_run("--model", "gpt2-large")
        cls.gemma = dry_run("--model", "gemma-2b")

    def test_full_chain_has_every_paper_encoder(self):
        encoders = [n for n in self.gpt2 if n.startswith("encode-")]
        self.assertEqual(len(encoders), PAPER_ENCODERS)
        self.assertEqual(len(self.gpt2), PAPER_ENCODERS + 6)  # 2 features jobs, 4 selection jobs

    def test_bos_comes_from_the_registry(self):
        for jobs, alias in ((self.gpt2, "gpt2-large"), (self.gemma, "gemma-2b")):
            for name, (_, script) in jobs.items():
                self.assertIn(f"prepend_bos={MODELS[alias].prepend_bos}", script, name)
                self.assertIn(f"--model {alias}", script, name)
                self.assertNotIn("--prepend-bos", script, name)  # the stage CLIs read it from the registry
        self.assertFalse(MODELS["gpt2-large"].prepend_bos)
        self.assertTrue(MODELS["gemma-2b"].prepend_bos)

    def test_dependencies(self):
        want = {
            "features-moth": [], "features-tuckute": [], "langloc": [], "attribution-lan": [],
            "attribution-sem-tom-phys": [], "ttest-lan": ["attribution-lan"],
            "encode-moth_roi-lan-attribution": ["features-moth", "langloc", "attribution-lan"],
            "encode-moth_roi-lan-ttest": ["features-moth", "langloc", "ttest-lan"],
            "encode-moth_voxel-sem-attribution": ["features-moth", "langloc", "attribution-sem-tom-phys"],
            "encode-tuckute_persubj-lan-attribution": ["features-tuckute", "langloc", "attribution-lan"],
            "encode-tuckute-phys-attribution": ["features-tuckute", "langloc", "attribution-sem-tom-phys"],
        }
        for name, needs in want.items():
            cmd = self.gpt2[name][0]
            self.assertEqual(deps(cmd), needs, name)
            self.assertEqual("--kill-on-invalid-dep=yes" in cmd, bool(needs), name)

    def test_jobs_are_printed_after_what_they_need(self):
        order = list(self.gpt2)
        for name, (cmd, _) in self.gpt2.items():
            self.assertTrue(all(order.index(d) < order.index(name) for d in deps(cmd)), name)

    def test_gpu_pins(self):
        pins = {"features-moth": "gpu:b200:1", "features-tuckute": "gpu:h200:1", "langloc": "gpu:h200:1",
                "attribution-lan": "gpu:h200:1", "attribution-sem-tom-phys": "gpu:b200:1", "ttest-lan": "gpu:b200:1"}
        for name, (_, script) in self.gpt2.items():
            self.assertEqual(directive(script, "gres"), pins.get(name, "gpu:1"), name)

    def test_per_model_gpu_pin_overrides_the_stage_pin(self):
        xl = dry_run("--model", "gpt2-xl")
        self.assertEqual(directive(xl["features-moth"][1], "gres"), "gpu:rtx_pro_6000:1")
        self.assertEqual(directive(xl["features-tuckute"][1], "gres"), "gpu:h200:1")

    def test_encoders_read_and_write_the_chain_root(self):
        _, script = self.gpt2["encode-moth_roi-lan-attribution"]
        line = next(s for s in script.splitlines() if "residcircuits.encode" in s)
        roots = set(re.findall(r"--(?:features|rankings|results)-root (\S+)", line))
        self.assertEqual(len(roots), 1)
        self.assertIn(f"RC_PATHS={roots.pop()}/run/paths.yaml", script)

    def test_every_job_ends_with_its_manifest(self):
        for name, (_, script) in self.gpt2.items():
            self.assertRegex(script.strip().splitlines()[-1], rf"-m residcircuits.cli manifest \S+/{name}.json ")

    def test_stage_subset_drops_dependencies_on_unsubmitted_jobs(self):
        jobs = dry_run("--model", "gpt2-large", "--stage", "encode")
        self.assertEqual(len(jobs), PAPER_ENCODERS)
        self.assertTrue(all(not deps(cmd) for cmd, _ in jobs.values()))

    def test_one_config_needs_only_its_jobs(self):
        jobs = dry_run("--model", "gpt2-large", "--config", str(REPO / "configs" / "c4_tuckute_roi.yaml"))
        self.assertEqual(list(jobs), ["features-tuckute", "langloc", "attribution-lan", "ttest-lan",
                                      "encode-tuckute-lan-ttest"])
        overlap = dry_run("--model", "gpt2-large", "--config", str(REPO / "configs" / "c5_overlap.yaml"))
        self.assertEqual(list(overlap), ["langloc", "attribution-lan"])


class Submitted(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.paths = cli.load_paths(_paths_file(self.d))
        self.root = self.d / "root"

    def tearDown(self):
        self.tmp.cleanup()

    def test_refuses_a_job_already_submitted_to_the_root(self):
        (self.root / "run" / "gpt2-large").mkdir(parents=True)
        (self.root / "run" / "gpt2-large" / "langloc.json").write_text("{}")
        with mock.patch.object(cli.subprocess, "run") as sbatch, self.assertRaisesRegex(SystemExit, "already submitted"):
            cli.submit("gpt2-large", ["select"], cli.paper_configs(), self.root, self.paths, dry_run=False)
        sbatch.assert_not_called()

    def test_submits_in_order_with_slurm_ids(self):
        ids = iter(range(100, 200))
        fake = lambda cmd, **kw: mock.Mock(stdout=f"{next(ids)};cluster\n")  # noqa: E731
        with mock.patch.object(cli.subprocess, "run", side_effect=fake) as sbatch, \
                contextlib.redirect_stdout(io.StringIO()):
            got = cli.submit("gpt2-large", list(cli.STAGES), cli.paper_configs(), self.root, self.paths, False)
        calls = {Path(c.args[0][-1]).stem: c.args[0] for c in sbatch.call_args_list}
        self.assertIn(f"--dependency=afterok:{got['attribution-lan']}", calls["ttest-lan"])
        self.assertEqual(yaml.safe_load((self.root / "run" / "paths.yaml").read_text())["results"], str(self.root))
        spec = json.loads((self.root / "run" / "gpt2-large" / "ttest-lan.json").read_text())
        self.assertEqual(spec["inputs"], ["attribution/gpt2-large/Lan__*/*"])

    def _spec(self, name: str) -> Path:
        jobs = {j.name: j for j in cli.chain("gpt2-large", cli.paper_configs())}
        run = self.root / "run" / "gpt2-large"
        run.mkdir(parents=True, exist_ok=True)
        (self.root / "run" / "paths.yaml").write_text(yaml.safe_dump(cli.run_paths(self.paths, self.root)))
        path = run / f"{name}.json"
        path.write_text(json.dumps(cli.spec_of(jobs[name], "gpt2-large", self.root, jobs)))
        return path

    def test_manifest_hashes_inputs_and_outputs(self):
        spec = self._spec("ttest-lan")
        for kind, task in (("attribution", "Lan__npi"), ("tasksel_ttest", "Lan__npi")):
            out = self.root / kind / "gpt2-large" / task
            out.mkdir(parents=True)
            np.save(out / "resid_attribution.npy", np.arange(3))
        record = json.loads(cli.write_manifest(spec, started=0.0).read_text())
        self.assertEqual(list(record["inputs"]), ["attribution/gpt2-large/Lan__npi/resid_attribution.npy"])
        self.assertEqual(list(record["outputs"]), ["tasksel_ttest/gpt2-large/Lan__npi/resid_attribution.npy"])
        self.assertEqual(len(record["code"]["git_commit"]), 40)
        self.assertEqual(record["job"]["resources"]["gpu"], "b200")

    def test_manifest_fails_when_an_output_is_missing(self):
        spec = self._spec("langloc")
        with self.assertRaisesRegex(SystemExit, "no file matches"):
            cli.write_manifest(spec)
        self.assertFalse((self.root / "manifests").exists())


if __name__ == "__main__":
    unittest.main()
