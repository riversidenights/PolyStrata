"""Tests for setup.py's Nemotron 3.5 Bolt 74B-A9B (docs/models/nemotron.md): NVIDIA's one pinned 2-bit file, its
estimates, NVIDIA only, and the install by GLM's steps with no draft model and no image encoder.  Mocked like
tools/test_setup_glm.py, whose harness this uses.

    python -m unittest tools.test_setup_nemotron
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from tools import test_setup_glm as glm_tests  # noqa: E402

FAM = setup.FAMILIES["nemotron"]
FILE = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
SIZE = "IQ2_XXS"


class Pins(unittest.TestCase):
    def test_the_file(self):
        self.assertEqual(list(setup.family_models("nemotron")), [SIZE])
        self.assertRegex(FAM["hf"], r"^https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/"
                                    r"resolve/[0-9a-f]{40}/$")
        self.assertEqual((setup.model_file(FAM, SIZE, 1), setup.model_shards(FAM, SIZE)), (FILE, 1))
        n, sha = FAM["sha256"][FILE]
        self.assertEqual(n, 22018326528)
        self.assertRegex(sha, r"^[0-9a-f]{64}$")
        self.assertAlmostEqual(n / 1e9, FAM["models"][SIZE]["download_gb"], delta=0.05)
        self.assertEqual(setup.POLY_GGUF_ARCHS["nemotron"], ("nemotron_h_moe",))

    def test_the_estimates(self):
        d = FAM["models"][SIZE]
        # a 24 GB card (23.99 GiB) holds every expert; a 12 GB one about a third, the rest in RAM
        self.assertEqual(setup.poly_held_gb(d, 24564 / 1024), d["arena_gb"])
        self.assertLess(setup.poly_held_gb(d, 12.0), d["arena_gb"] / 2)
        self.assertEqual(d["ram_gb"], round(setup.poly_ram_need(d, 12.0)))
        self.assertIn(f"~{d['ram_gb']} GB of RAM beside a 12 GB card", FAM["about"])
        self.assertIn("not measured", d["memory_basis"])
        self.assertIs(FAM.get("untested"), True)
        self.assertIn("not run yet", FAM["about"])


class Main(unittest.TestCase):
    setUp, tearDown, main = glm_tests.Main.setUp, glm_tests.Main.tearDown, glm_tests.Main.main

    def test_install(self):
        code, out, cfg = self.main(family="nemotron", model=SIZE, ram=32.0, vram=12282 / 1024)
        self.assertEqual(code, 0, out)
        self.assertIn("NOT RUN YET", out)
        self.assertIn("the rest stay in RAM", out)
        self.assertEqual(self.downloads, [FAM["hf"] + FILE])
        self.assertEqual(self.verified, [(FILE, *FAM["sha256"][FILE])])
        tag = "nemotron-bolt-" + SIZE
        self.assertEqual([Path(r[1]).name for r in self.runs], ["strata_tokenizer.py"])
        args = cfg["args"]
        self.assertEqual(Path(args[args.index("--model") + 1]), self.t / "models" / tag / FILE)
        self.assertNotIn("--draft-model", args)
        self.assertNotIn("--prompt-batch", args)   # the engine's 1,024: no larger batch was measured beside it
        self.assertEqual(cfg["model_name"], f"nemotron-3.5-bolt-74b-a9b-{SIZE.lower()}")
        self.assertNotIn("vision", cfg)   # --yes alone: no pictures unless asked

    def test_little_ram_is_said(self):
        # named with --model and --yes: said plainly, then taken as the owner's choice (confirm_risk())
        code, out, _ = self.main(family="nemotron", model=SIZE, ram=12.0, vram=12282 / 1024)
        self.assertEqual(code, 0, out)
        self.assertIn("wants about 22 GB on this card", out)
        self.assertIn("going on with 12 GB of RAM", out)

    def test_pictures_on_the_cpu(self):
        mmproj = FAM["mmproj"]
        for asked in ("yes", "gpu"):   # its tower has no GPU reader: --vision gpu is taken as cpu, and said
            with self.subTest(asked):
                self.downloads, self.runs, self.verified = [], [], []
                code, out, cfg = self.main(["--vision", asked], family="nemotron", model=SIZE, ram=32.0,
                                           vram=24564 / 1024)
                self.assertEqual(code, 0, out)
                self.assertIn("images: on (encoder on the CPU)", out)
                self.assertEqual(cfg["vision"]["device"] if "device" in cfg["vision"] else "cpu", "cpu", cfg["vision"])
                if asked == "yes":   # (the second run finds the first one's files)
                    self.assertIn(FAM["mmproj_hf"] + mmproj, self.downloads)
                    self.assertIn((mmproj, *FAM["sha256"][mmproj]), self.verified)
                else:
                    self.assertIn("runs on the CPU only", out)

    def test_the_amd_menu_does_not_list_it(self):
        self.assertNotIn("nemotron", setup.menu_families(True))
        self.assertIn("nemotron", setup.menu_families(False))


if __name__ == "__main__":
    unittest.main()
