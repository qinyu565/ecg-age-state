"""Repository integrity, syntax, privacy, and clean-release audit tests."""

from __future__ import annotations

import json
import os
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "outputs", "data", "models", "cache", "__pycache__", ".pytest_cache"}
FORBIDDEN_TOKENS = (
    "/Users/",
    "qinyu",
    "kiris",
    "WSorBT30M",
    "LOCAL_HOME",
    "ecg_res",
    "CIRCEP_投稿",
    "gate1_ecgrdvq",
)
FORBIDDEN_DATA_EXTS = {".dat", ".hea", ".w", ".xlsx", ".pt", ".pth", ".ckpt"}
ZH_RE = re.compile(r"[\u4e00-\u9fff]")


class TestRepoIntegrity(unittest.TestCase):
    def _walk_repo(self):
        for dp, dn, fns in os.walk(REPO_ROOT):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for fn in fns:
                yield Path(dp) / fn

    def test_no_symlinks_anywhere(self) -> None:
        symlinks = []
        for dp, dn, fns in os.walk(REPO_ROOT):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for name in list(dn) + list(fns):
                p = Path(dp) / name
                if p.is_symlink():
                    symlinks.append(str(p.relative_to(REPO_ROOT)))
        self.assertEqual(symlinks, [], f"Found symlinks in release repo: {symlinks}")

    def test_no_raw_waveforms_or_weights_tracked(self) -> None:
        bad = []
        for p in self._walk_repo():
            if p.suffix.lower() in FORBIDDEN_DATA_EXTS:
                bad.append(str(p.relative_to(REPO_ROOT)))
        self.assertEqual(bad, [], f"Found forbidden binary/raw data files: {bad}")

    def test_no_personal_paths_or_chinese_characters(self) -> None:
        leaks = []
        for p in self._walk_repo():
            if p.suffix.lower() in {".npz", ".png", ".pdf", ".tiff", ".zip", ".pyc"}:
                continue
            if p.name == "test_repo_integrity.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            rel = str(p.relative_to(REPO_ROOT))
            if ZH_RE.search(txt):
                leaks.append((rel, "CHINESE_CHARS"))
            # Ignore the public repository URL itself when scanning for local-username leaks
            txt_clean = txt.replace("https://github.com/qinyu565/ecg-age-state", "")
            for tok in FORBIDDEN_TOKENS:
                if tok in txt_clean:
                    leaks.append((rel, tok))
        self.assertEqual(leaks, [], f"Found privacy/path/language leaks: {leaks}")

    def test_all_python_files_compile(self) -> None:
        """Compile all Python files in memory without writing .pyc bytecode to disk."""
        py_files = sorted(p for p in self._walk_repo() if p.suffix == ".py")
        self.assertGreater(len(py_files), 30)
        for p in py_files:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")

    def test_fig1_metadata_has_no_record_id(self) -> None:
        meta = json.loads((REPO_ROOT / "results/figure_inputs/fig1_beat_II.json").read_text(encoding="utf-8"))
        self.assertNotIn("ecg_id", meta)
        self.assertNotIn("patient_id", meta)

    def test_sanitized_results_present(self) -> None:
        for sub in ("synthetic", "invivo", "dissection", "figure_inputs"):
            d = REPO_ROOT / "results" / sub
            self.assertTrue(d.is_dir(), f"Missing results/{sub}")
            self.assertGreater(len(list(d.iterdir())), 0, f"Empty results/{sub}")


if __name__ == "__main__":
    unittest.main()
