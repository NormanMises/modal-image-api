import unittest

from image_service.models.white_moss.workflow import generation_size


class WhiteMossSizeTest(unittest.TestCase):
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
