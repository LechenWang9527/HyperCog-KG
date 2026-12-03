"""Self-tests for the DS-10 census script (statistics + isolation firewall)."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "census_367.py"
ROOT = HERE.parents[2]

FORBIDDEN_IMPORT_TOKENS = (
    "evaluate",
    "cogeer_acc",
    "po_seen",
    "valid",
    "heldout",
    "embedding_upgrade",
    "kg_edu_baselines",
    "kg_edu_baseline",
)
FORBIDDEN_SOURCE_TOKENS = (
    "runs/embedding_upgrade",
    "runs/kg_edu_baselines",
    "runs/po_seen",
    "tools/embedding_upgrade",
    "tools/cogeer_acc",
    "test_triples",
    "valid_triples",
    "sameq_priority",
    "J_seen",
    "reference.npz",
    "valid_uids",
)


def _imported_modules(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                yield node.module
            for alias in node.names:
                yield f"{node.module or ''}.{alias.name}"


class TestStaticIsolation(unittest.TestCase):
    def setUp(self):
        self.source = SCRIPT.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source)

    def test_imports_are_clean(self):
        modules = list(_imported_modules(self.tree))
        self.assertTrue(modules, "script must import something")
        for module in modules:
            low = module.lower()
            for token in FORBIDDEN_IMPORT_TOKENS:
                self.assertNotIn(token, low, f"forbidden import {module}")

    def test_no_forbidden_paths(self):
        for token in FORBIDDEN_SOURCE_TOKENS:
            self.assertNotIn(token, self.source, f"forbidden asset reference {token}")

    def test_script_builds_out_path(self):
        self.assertIn("kg_graph_innovation_20261127", self.source)


class TestCensusOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "census_367.json"
        proc = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--out", str(cls.out)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"census failed\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        cls.payload = json.loads(cls.out.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_required_sections(self):
        for key in (
            "meta",
            "counts",
            "relation_bin_audit",
            "q_coverage",
            "structural_gap",
            "item_statistics",
            "content_topology",
            "item_transitions",
            "zpd_match",
        ):
            self.assertIn(key, self.payload)
        fams = self.payload["relation_bin_audit"]["families"]
        for fam in ("mlkc", "pkc", "exfr"):
            for field in (
                "bins_total",
                "nonzero_bins",
                "zero_bins",
                "zero_bins_count",
                "lt5_bins",
                "lt20_bins",
                "min_bin_count",
                "max_bin_count",
                "adjacent_pairs_filled",
            ):
                self.assertIn(field, fams[fam])

    def test_triple_totals(self):
        counts = self.payload["counts"]
        fams = counts["triples_by_family"]
        self.assertEqual(
            fams["mlkc"] + fams["pkc"] + fams["exfr"] + counts["rec_edges"], 483706
        )
        self.assertEqual(counts["total_triples"], 483706)
        self.assertEqual(fams["mlkc"], 367 * 112)
        self.assertEqual(fams["pkc"], 367 * 112)
        self.assertEqual(fams["exfr"], 367 * 1084)

    def test_roster_and_kc_partition(self):
        self.assertEqual(self.payload["counts"]["train_uids_used"], 367)
        gap = self.payload["structural_gap"]
        self.assertEqual(gap["isolated_kcs"] + gap["dag_kcs"], 112)
        self.assertEqual(gap["dag_kcs"], 48)
        self.assertEqual(gap["isolated_kcs"], 64)
        self.assertEqual(len(gap["isolated_details"]), 64)

    def test_bin_arithmetic(self):
        fams = self.payload["relation_bin_audit"]["families"]
        for fam in ("mlkc", "pkc", "exfr"):
            item = fams[fam]
            self.assertEqual(item["bins_total"], 101)
            self.assertEqual(item["nonzero_bins"] + item["zero_bins_count"], 101)
            self.assertEqual(len(item["zero_bins"]), item["zero_bins_count"])
            self.assertEqual(item["adjacent_pairs_filled"], self._adjacent(item["zero_bins"]))
            self.assertLessEqual(item["lt5_bins"], 101)

    @staticmethod
    def _adjacent(zero_bins):
        zeros = set(int(x) for x in zero_bins)
        return sum(1 for i in range(100) if i not in zeros and (i + 1) not in zeros)

    def test_item_and_q_consistency(self):
        q = self.payload["q_coverage"]
        self.assertEqual(q["items"], 1084)
        self.assertEqual(q["kcs"], 112)
        self.assertEqual(q["nonzero_entries"], 10642)
        items = self.payload["item_statistics"]
        self.assertEqual(items["seen"] + items["never_seen"], 1084)
        self.assertLessEqual(items["ge30_steps"], items["ge10_steps"])
        self.assertLessEqual(items["ge10_steps"], items["seen"])

    def test_ratios_bounded(self):
        hits = []

        def walk(node, path):
            if isinstance(node, dict):
                for k, v in node.items():
                    walk(v, f"{path}.{k}")
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    walk(v, f"{path}[{i}]")
            elif isinstance(node, float):
                if any(tag in path.lower() for tag in ("ratio", "share", "frac", "density")):
                    hits.append((path, node))

        walk(self.payload, "root")
        self.assertTrue(hits)
        for path, value in hits:
            self.assertGreaterEqual(value, 0.0, path)
            self.assertLessEqual(value, 1.0, path)

    def test_zpd_and_transitions_sane(self):
        zpd = self.payload["zpd_match"]
        self.assertEqual(zpd["rec_edges_all"], 3670)
        self.assertEqual(zpd["rec_edges"] + zpd["rec_unseen_item_edges"], zpd["rec_edges_all"])
        self.assertGreaterEqual(zpd["within_0.2_ratio"], zpd["within_0.1_ratio"])
        trans = self.payload["item_transitions"]
        self.assertGreater(trans["transitions_total"], 0)
        self.assertLessEqual(trans["scaffold_edge_count"], trans["unique_pairs"])
        self.assertLessEqual(trans["scaffold_occurrences"], trans["transitions_total"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
