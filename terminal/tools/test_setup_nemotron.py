"""Tests for setup.py's Nemotron 3.5 Bolt 74B-A9B (docs/NEMOTRON.md): NVIDIA's one pinned 2-bit file, the whole model on
the card, NVIDIA only, and the install by GLM's steps with no draft model and no image encoder.  Mocked like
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

    def test_every_expert_is_on_the_card(self):
        d = FAM["models"][SIZE]
        # the engine keeps them all in VRAM: none is left for the RAM, whatever the card
        for vram in (8.0, 24.0, 32.0):
            self.assertEqual(setup.poly_held_gb(d, vram), d["arena_gb"])
            self.assertEqual(setup.poly_ram_need(d, vram), setup.POLY_RAM_BESIDE_GB)
        self.assertLess(d["vram_beside_gb"], 24 * 1000 ** 3 / 1024 ** 3)   # a 24 GB card's GiB
        self.assertIn("not measured", d["memory_basis"])
        self.assertIs(FAM.get("untested"), True)
        self.assertIn("not run yet", FAM["about"])


class Main(unittest.TestCase):
    setUp, tearDown, main = glm_tests.Main.setUp, glm_tests.Main.tearDown, glm_tests.Main.main

    def test_install(self):
        code, out, cfg = self.main(family="nemotron", model=SIZE, ram=32.0, vram=24564 / 1024)
        self.assertEqual(code, 0, out)
        self.assertIn("NOT RUN YET", out)
        self.assertIn("The whole model goes onto the card", out)
        self.assertNotIn("stay in RAM", out)
        self.assertEqual(self.downloads, [FAM["hf"] + FILE])
        self.assertEqual(self.verified, [(FILE, *FAM["sha256"][FILE])])
        tag = "nemotron-bolt-" + SIZE
        self.assertEqual([Path(r[1]).name for r in self.runs], ["strata_tokenizer.py"])
        args = cfg["args"]
        self.assertEqual(Path(args[args.index("--model") + 1]), self.t / "models" / tag / FILE)
        self.assertNotIn("--draft-model", args)
        self.assertNotIn("--prompt-batch", args)   # the engine's 1,024: no larger batch was measured beside it
        self.assertEqual(cfg["model_name"], f"nemotron-3.5-bolt-74b-a9b-{SIZE.lower()}")
        self.assertNotIn("vision", cfg)

    def test_a_small_card_is_asked(self):
        code, out, _ = self.main(family="nemotron", model=SIZE, ram=32.0, vram=16.0, answers={})
        self.assertNotEqual(code, 0, out)
        self.assertTrue(any("NOT RUN YET" in q or "Go on" in q for q in self.asked), self.asked)

    def test_the_amd_menu_does_not_list_it(self):
        self.assertNotIn("nemotron", setup.menu_families(True))
        self.assertIn("nemotron", setup.menu_families(False))


if __name__ == "__main__":
    unittest.main()
