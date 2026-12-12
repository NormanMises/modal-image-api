import unittest
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

from image_service.models.kook_h3_chenxing.config import LORA_FILENAME, LORA_URL


class ChenxingDownloadTest(unittest.TestCase):
    def test_lora_request_target(self):
        target = Request(LORA_URL).selector
        self.assertTrue(target.isascii(), target)
        self.assertEqual(LORA_FILENAME, "KOOK-Minimax-H3-image-尘星.safetensors")
        self.assertEqual(
            parse_qs(urlsplit(target).query, strict_parsing=True),
            {
                "Revision": ["fbfc3a171e215636db79319f95c3551a6a663af3"],
                "FilePath": [LORA_FILENAME],
            },
        )
