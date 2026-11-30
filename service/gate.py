"""Front gate: API key and body size checked BEFORE any request body is read.

Why this exists (found in review, 2026-11-30): FastAPI parses a multipart body
(request.form(), fastapi/routing.py) BEFORE it runs dependencies such as the API-key
check, and Starlette spools every uploaded file of more than 1 MB to a temporary file
on disk with no size limit. So without this gate any client, even one with no key,
could stream gigabytes per request onto the server's disk and only then get 401; the
20 MB check in limits.read_limited() ran after the whole upload had been stored.

This pure ASGI middleware runs first, on the raw request:
  - POST without the right X-API-Key: 401, and the body is never read;
  - Content-Length above max_body: 413, body never read;
  - no or lying Content-Length (chunked upload): bytes are counted as they arrive,
    and at max_body + 1 the gate answers 413 and stops reading.
GET (healthz, readyz) passes untouched. The endpoint dependency keeps checking the key
too (defence in depth), so removing the gate by mistake does not open the API.
"""
import hmac
import json


class TooLarge(Exception):
    """Raised into the app's receive() to stop it reading a body over the limit."""


async def reply(send, status, detail):
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class Gate:
    def __init__(self, app, api_key: str, max_body: int):
        self.app, self.key, self.max_body = app, api_key.encode(), max_body

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD"):
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])                 # names are lower-case bytes
        if not hmac.compare_digest(headers.get(b"x-api-key", b""), self.key):
            return await reply(send, 401, "missing or wrong X-API-Key")
        length = headers.get(b"content-length", b"0")
        if not length.isdigit() or int(length) > self.max_body:
            return await reply(send, 413, f"body larger than {self.max_body} bytes")
        seen, answered = 0, False

        async def counted():
            nonlocal seen, answered
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self.max_body:
                if not answered:
                    answered = True
                    await reply(send, 413, f"body larger than {self.max_body} bytes")
                raise TooLarge()
            return message

        async def guarded(message):
            if not answered:                 # our 413 went out: drop the app's reply
                await send(message)

        try:
            await self.app(scope, counted, guarded)
        except TooLarge:
            pass
