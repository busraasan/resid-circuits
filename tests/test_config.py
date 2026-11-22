import ast
import os
import tempfile
import unittest
from pathlib import Path

from residcircuits.config import Config, OverlapConfig, SelectionCompareConfig, load_config
from residcircuits.paths import load_paths
from residcircuits.registry import MODELS, PERCENTS, TASKS, k_of

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")


def write_yaml(text: str) -> Path:
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    f.write(text)
    f.close()
    return Path(f.name)


BASE = "task_selection: attribution\ntask_set: lan\n"


class InvalidConfigs(unittest.TestCase):
    def assert_rejected(self, text: str, rule: str):
        with self.assertRaisesRegex(ValueError, rule):
            load_config(write_yaml(text))

    def test_tuckute_voxel(self):
        self.assert_rejected("dataset: tuckute\nresolution: voxel\n" + BASE, "ALLOWED_DATA")

    def test_moth_persubj(self):
        self.assert_rejected("dataset: moth\nresolution: roi\naggregation: persubj\n" + BASE, "ALLOWED_DATA")

    def test_moth_wholebrain(self):
        self.assert_rejected("dataset: moth\nresolution: roi\naggregation: wholebrain\n" + BASE, "ALLOWED_DATA")

    def test_unknown_model(self):
        self.assert_rejected("dataset: moth\nresolution: roi\nmodels: [gpt2-small]\n" + BASE, "models-in-registry")

    def test_pct_not_in_percents(self):
        self.assert_rejected("dataset: moth\nresolution: roi\npercents: [0.1]\n" + BASE, "percents-in-PERCENTS")

    def test_unknown_key(self):
        self.assert_rejected("dataset: moth\nresolution: roi\nselection: langloc\n" + BASE, "known-keys")

    def test_unknown_task(self):
        self.assert_rejected("dataset: moth\nresolution: roi\ntasks: [svagreement]\n" + BASE, "tasks-in-task-set")

    def test_task_from_another_set(self):
        self.assert_rejected("dataset: moth\nresolution: roi\ntasks: [npi, animacy]\n" + BASE, "tasks-in-task-set")

    def test_chord_with_two_sizes_or_a_test(self):
        self.assert_rejected("figure: chord\npercents: [1, 5]\n", "chord-one-size")
        self.assert_rejected("figure: chord\npercents: [1]\nfdr: bh\n", "chord-one-size")

    def test_overlap_config_takes_no_dataset(self):
        self.assert_rejected("figure: overlap\ndataset: moth\n", "known-keys")

    def test_selection_compare_needs_two_distinct_selections_roi_and_no_fdr(self):
        head = "figure: selection_compare\ndataset: moth\ntask_set: lan\n"
        self.assert_rejected(head + "resolution: roi\nselections: [ttest]\n", "selection-compare-two")
        self.assert_rejected(head + "resolution: roi\nselections: [ttest, ttest]\n", "selection-compare-two")
        self.assert_rejected(head + "resolution: roi\nselections: [ttest, attribution, ttest]\n",
                             "selection-compare-two")
        self.assert_rejected(head + "resolution: voxel\nselections: [ttest, attribution]\n", "selection-compare-roi")
        self.assert_rejected(head + "resolution: roi\nselections: [ttest, attribution]\nfdr: bh\n",
                             "selection-compare-no-fdr")
        self.assert_rejected(head + "resolution: roi\nselections: [ttest, langloc]\n", "selections")
        self.assert_rejected(head + "resolution: roi\n", "required-keys")

    def test_overlap_config_cannot_be_a_selection_compare(self):
        with self.assertRaisesRegex(ValueError, "overlap-figure"):
            OverlapConfig("selection_compare", (1.0,), "none", ("gpt2-xl",))

    def test_direct_construction_is_validated(self):
        with self.assertRaisesRegex(ValueError, "ALLOWED_DATA"):
            Config("tuckute", "voxel", "group", "attribution", "lan", (0.0625,), "none", ("gpt2-xl",))


class ValidConfigs(unittest.TestCase):
    def test_ttest_with_any_task_set(self):
        for task_set in ("lan", "sem", "tom", "phys"):
            cfg = load_config(write_yaml(f"dataset: moth\nresolution: roi\ntask_selection: ttest\ntask_set: {task_set}\n"))
            self.assertEqual(cfg.task_set, task_set)

    def test_voxel_accepts_every_size(self):
        cfg = load_config(write_yaml("dataset: moth\nresolution: voxel\npercents: [1, 5]\n" + BASE))
        self.assertEqual(cfg.percents, (1.0, 5.0))


class Defaults(unittest.TestCase):
    def test_defaults_fill_unset_fields(self):
        cfg = load_config(write_yaml("dataset: moth\nresolution: roi\n" + BASE))
        self.assertEqual(cfg.aggregation, "group")
        self.assertEqual(cfg.percents, (0.03125, 0.0625, 0.125))
        self.assertEqual(cfg.fdr, "none")
        self.assertEqual(cfg.models, tuple(MODELS))
        self.assertIsNone(cfg.tasks)

    def test_overlap_defaults_to_the_four_paper_sizes_uncorrected(self):
        cfg = load_config(write_yaml("figure: overlap\n"))
        self.assertIsInstance(cfg, OverlapConfig)
        self.assertEqual(cfg.percents, (0.03125, 0.0625, 1.0, 5.0))
        self.assertEqual(cfg.fdr, "none")
        self.assertEqual(cfg.models, tuple(MODELS))

    def test_selection_compare_defaults_and_sides(self):
        cfg = load_config(write_yaml("figure: selection_compare\ndataset: tuckute\nresolution: roi\ntask_set: lan\n"
                                     "selections: [ttest, attribution]\n"))
        self.assertIsInstance(cfg, SelectionCompareConfig)
        self.assertEqual(cfg.percents, (0.03125, 0.0625, 0.125))
        self.assertEqual(cfg.models, tuple(MODELS))
        self.assertEqual([(c.task_selection, c.aggregation, c.dataset) for c in cfg.sides],
                         [("ttest", "group", "tuckute"), ("attribution", "group", "tuckute")])

    def test_tasks_parse_to_a_tuple(self):
        cfg = load_config(write_yaml("dataset: moth\nresolution: roi\ntasks: [npi, wug]\n" + BASE))
        self.assertEqual(cfg.tasks, ("npi", "wug"))


class Registry(unittest.TestCase):
    def test_prepend_bos_set(self):
        self.assertEqual(
            {m.alias for m in MODELS.values() if m.prepend_bos},
            {"gemma-2b", "gemma-7b", "llama-2-7b", "llama-2-13b", "llama-3.1-8b-instruct", "mistral-7b-v0.3"},
        )

    @unittest.skipUnless(PATHS_FILE.exists(), "needs paths.yaml to locate the reference code")
    def test_matches_reference_models(self):
        common = load_paths(PATHS_FILE).reference_results.parent / "scripts" / "common_alk.py"
        tree = ast.parse(common.read_text())
        node = next(
            n.value for n in tree.body
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "MODELS" for t in n.targets)
        )
        reference = ast.literal_eval(node)
        self.assertEqual({a: m.hf_name for a, m in MODELS.items()}, reference)

    def test_task_set_sizes(self):
        self.assertEqual({k: len(v) for k, v in TASKS.items()}, {"lan": 8, "sem": 3, "tom": 9, "phys": 9})

    def test_k_of(self):
        self.assertEqual(PERCENTS, (0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2, 5))
        self.assertEqual(k_of(0.0625, 36 * 1280), 28)


class Files(unittest.TestCase):
    def test_every_config_loads(self):
        files = sorted((REPO / "configs").glob("*.yaml"))
        self.assertEqual(len(files), 23)
        for f in files:
            with self.subTest(f.name):
                load_config(f)

    def test_paths_example_has_every_field(self):
        load_paths(REPO / "paths.yaml.example")


if __name__ == "__main__":
    unittest.main()
