import unittest

from image_service.models.kook_moss_guanlan import workflow as guanlan
from image_service.models.moss_size import generation_size


class MossSizeTest(unittest.TestCase):
    def test_long_edge_and_aspect_ratio(self):
        for requested, expected in [
            ((2304, 3456), (1024, 1536)),
            ((3840, 2160), (1536, 864)),
            ((720, 1280), (864, 1536)),
            ((1024, 1024), (1536, 1536)),
            ((1152, 1536), (1152, 1536)),
            ((1000, 700), (1536, 1072)),
            ((1000, 600), (1536, 928)),
            ((1, 9999), (16, 1536)),
        ]:
            with self.subTest(requested=requested):
                self.assertEqual(generation_size(*requested), expected)

    def test_guanlan_latent_size(self):
        graph = guanlan.generation_workflow(guanlan.load_workflow(), "test", 2160, 3840)
        self.assertEqual(graph["6"]["inputs"], {"width": 864, "height": 1536, "batch_size": 1})
