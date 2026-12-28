import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ProcessTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "data").mkdir()

    def build_case(self, directory, images=()):
        folder = self.root / "OCRGenBench" / directory
        folder.mkdir(parents=True)
        (folder / "page.1.json").write_text('{"prompt": "Read"}', encoding="utf-8")
        for image in images:
            (folder / image).touch()

        script = Path(__file__).resolve().parents[1] / "process.py"
        subprocess.run([sys.executable, script], cwd=self.root, check=True, stdin=subprocess.DEVNULL)
        manifest = self.root / "data" / "test_cases.json"
        case, = json.loads(manifest.read_text(encoding="utf-8"))
        return case

    def test_nested_generation_output(self):
        case = self.build_case("handwritten/T2I/paragraph")
        self.assertEqual(case["output_path"], "./output/holder/handwritten/T2I/page.1.png")

    def test_nested_editing_images(self):
        case = self.build_case("handwritten/Editing/paragraph", ["page.1.jpg", "page.1-gt.jpg"])
        folder = Path("OCRGenBench/handwritten/Editing/paragraph")
        self.assertEqual(Path(case["input_image_path_1"]), folder / "page.1.jpg")
        self.assertEqual(Path(case["gt_image_path"]), folder / "page.1-gt.jpg")

    def test_restoration_without_other_tasks(self):
        images = ["page.1.jpg", "page.1-mask.png", "page.1-gt.jpg"]
        case = self.build_case("historical/Restoration", images)
        folder = Path("OCRGenBench/historical/Restoration")
        self.assertEqual(Path(case["input_image_path_1"]), folder / images[0])
        self.assertEqual(Path(case["input_image_path_2"]), folder / images[1])
        self.assertEqual(Path(case["gt_image_path"]), folder / images[2])
