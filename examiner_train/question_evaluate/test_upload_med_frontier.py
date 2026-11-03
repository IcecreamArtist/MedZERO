from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("upload_med.py")


class UploadMedFrontierTest(unittest.TestCase):
    def test_triplet_admission_modes(self) -> None:
        cases = [
            ("frontier", {"frontier"}),
            ("all", {"easy", "frontier", "hard"}),
            ("none", set()),
            ("random", None),
        ]
        for mode, expected_heads in cases:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw_tmp:
                tmp_path = Path(raw_tmp)
                generated = tmp_path / "generated_question"
                generated.mkdir()
                payload = [
                    {
                        "question": "easy",
                        "answer": "A",
                        "score": 0.9,
                        "triplets": [{"head": "easy", "relation": "r", "tail": "t"}],
                    },
                    {
                        "question": "frontier",
                        "answer": "B",
                        "score": 0.5,
                        "triplets": [
                            {"head": "frontier", "relation": "r", "tail": "t"}
                        ],
                    },
                    {
                        "question": "hard",
                        "answer": "C",
                        "score": 0.1,
                        "triplets": [{"head": "hard", "relation": "r", "tail": "t"}],
                    },
                ]
                (generated / "case_0_results.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )
                triplets = tmp_path / "triplets.csv"
                env = os.environ.copy()
                env.update(
                    {
                        "STORAGE_PATH": str(tmp_path),
                        "KG_DATA_CURATION_EXTRA_TRIPLETS_CSV": str(triplets),
                    }
                )
                subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        "--experiment_name",
                        "case",
                        "--min_score",
                        "0.3",
                        "--max_score",
                        "0.7",
                        "--triplet_admission_mode",
                        mode,
                        "--triplet_random_seed",
                        "17",
                    ],
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )

                if expected_heads == set():
                    self.assertFalse(triplets.exists())
                    continue
                with triplets.open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                if expected_heads is None:
                    self.assertEqual(len(rows), 1)
                else:
                    self.assertEqual({row["head"] for row in rows}, expected_heads)


if __name__ == "__main__":
    unittest.main()
