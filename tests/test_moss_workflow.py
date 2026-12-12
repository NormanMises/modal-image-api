import unittest

from image_service.models.kook_moss_guanlan import workflow as guanlan
from image_service.models.white_moss import workflow as white


class MossWorkflowTest(unittest.TestCase):
    def test_native_sampler_inputs(self):
        for module, source, count in [(white, "UNETLoader", 9), (guanlan, "SkipLayerGuidanceDiTSimple", 11)]:
            with self.subTest(model=module.__name__):
                graph = module.generation_workflow(module.load_workflow(), "test", 3840, 2160)
                self.assertEqual(len(graph), count)
                nodes = {node["class_type"]: node["inputs"] for node in graph.values()}
                self.assertEqual(nodes["CLIPLoader"]["clip_name"], "qwen3.5_9b_int8_convrot.safetensors")
                self.assertEqual(nodes["VAELoader"]["vae_name"], "flux2-vae.safetensors")
                sampler = nodes["KSampler"]
                self.assertEqual((sampler["steps"], sampler["cfg"]), (25, 3.5 if module is white else 3.0))
                self.assertEqual(graph[sampler["model"][0]]["class_type"], source)
                self.assertEqual(graph[sampler["positive"][0]]["inputs"]["text"], "test")
                self.assertEqual(len(graph[sampler["negative"][0]]["inputs"]["text"]), 427)
                latent = graph[sampler["latent_image"][0]]["inputs"]
                self.assertEqual((latent["width"], latent["height"]), (1536, 864))
                if module is guanlan:
                    slg = nodes[source]
                    self.assertEqual((slg["double_layers"], slg["single_layers"]), ("", "22"))
                    self.assertEqual((slg["start_percent"], slg["end_percent"]), (0.0, 0.5))
                    lora = graph[slg["model"][0]]
                    self.assertEqual(lora["class_type"], "LoraLoaderModelOnly")
                    self.assertEqual(lora["inputs"]["strength_model"], 1.0)
                else:
                    self.assertNotIn("SkipLayerGuidanceDiTSimple", nodes)
