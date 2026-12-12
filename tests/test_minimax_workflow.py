import unittest
from pathlib import Path

from image_service.models.minimax_h3_image.config import MODEL_FILES
from image_service.models.minimax_h3_image.workflow import generation_workflow, load_workflow


class MiniMaxWorkflowTest(unittest.TestCase):
    def test_raw_prompt_and_base_weights(self):
        original = load_workflow()
        graph = generation_workflow(original, "山间薄雾", 768, 1024)
        inputs = graph["23:5"]["inputs"]
        self.assertEqual(inputs["prompt"], ["23:24", 0])
        self.assertEqual(graph["23:24"]["inputs"]["value"], "山间薄雾")
        self.assertEqual(original["23:24"]["inputs"]["value"], "")
        self.assertEqual((inputs["width"], inputs["height"]), (768, 1024))
        names = {
            value
            for node in graph.values()
            for key, value in node["inputs"].items()
            if key in {"unet_name", "clip_name", "vae_name"}
        }
        self.assertEqual(len(MODEL_FILES), 3)
        self.assertEqual(names, {Path(path).name for path in MODEL_FILES})
        for node in graph.values():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], graph)
