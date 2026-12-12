import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

from image_service.models.kook_h3_chenxing.config import LORA_FILENAME, LORA_URL, MODEL_FILES
from image_service.models.kook_h3_chenxing.workflow import load_workflow
from image_service.models.minimax_h3_image.config import PROMPT_ENHANCER_FILE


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

    def test_downloads_match_workflow_loaders(self):
        names = {
            value
            for node in load_workflow().values()
            for key, value in node["inputs"].items()
            if key in {"unet_name", "clip_name", "vae_name"}
        }
        self.assertEqual({Path(path).name for path in MODEL_FILES}, names)
        self.assertNotIn(PROMPT_ENHANCER_FILE, MODEL_FILES)
