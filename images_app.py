"""Compose model deployments and expose the shared OpenAI-compatible API.

Deploy with: modal deploy images_app.py
"""

from time import perf_counter

import modal

from image_service.timing import log_timing
from image_service.catalog import MODEL_DEPLOYMENTS
from image_service.config import API_SECRET_NAME, APP_NAME
from image_service.deployment import register_models, with_source

app = modal.App(APP_NAME)
registry = register_models(app, MODEL_DEPLOYMENTS)
api_image = with_source(
    modal.Image.debian_slim(python_version="3.12").uv_pip_install("fastapi[standard]")
)


@app.server(
    name="images_http", image=api_image, secrets=[modal.Secret.from_name(API_SECRET_NAME)],
    min_containers=0, unauthenticated=True, exit_grace_period=300,
)
class ImagesServer:
    @modal.enter()
    def start(self):
        from threading import Thread

        import uvicorn

        from image_service.api import create_images_app

        config = uvicorn.Config(create_images_app(registry), host="0.0.0.0", port=8000)
        self.server = uvicorn.Server(config)
        self.thread = Thread(target=self.server.run, daemon=True)
        self.thread.start()

    @modal.exit()
    def stop(self):
        started = perf_counter()
        log_timing("server_exit_start", started)
        self.server.should_exit = True
        self.thread.join()
        log_timing("server_exit_complete", started)
