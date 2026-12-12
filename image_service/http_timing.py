import asyncio
from contextlib import suppress
from time import perf_counter
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .timing import log_timing, request_id


class HttpTiming:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/v1/images/generations":
            await self.app(scope, receive, send)
            return

        token = request_id.set(uuid.uuid4().hex)
        started = perf_counter()
        log_timing("http_request_start", started)
        watcher = None
        disconnected = False
        sent = 0

        async def observe_disconnect() -> None:
            nonlocal disconnected
            if (await receive())["type"] == "http.disconnect":
                disconnected = True
                log_timing("http_disconnect", started, sent_bytes=sent)

        async def read_body() -> Message:
            nonlocal watcher, disconnected
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
                log_timing("http_disconnect", started, sent_bytes=sent)
            elif not message.get("more_body", False):
                # The JSON endpoint finishes reading the body before starting inference.
                watcher = asyncio.create_task(observe_disconnect())
            return message

        async def write_response(message: Message) -> None:
            nonlocal sent
            if message["type"] == "http.response.start":
                log_timing("http_response_start", started, status=message["status"])
            if message["type"] == "http.response.body" and sent == 0:
                log_timing("http_body_start", started, disconnected=disconnected)
            await send(message)
            if message["type"] == "http.response.body" and not disconnected:
                sent += len(message.get("body", b""))
                if not message.get("more_body", False):
                    if watcher:
                        watcher.cancel()
                    log_timing("asgi_send_complete", started, sent_bytes=sent)

        try:
            await self.app(scope, read_body, write_response)
        except (Exception, asyncio.CancelledError) as exc:
            log_timing("http_interrupted", started, error=type(exc).__name__, sent_bytes=sent)
            raise
        finally:
            request_id.reset(token)
            if watcher:
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher
