"""Minimal FastAPI proxy for a deployed A2A agent (Agent Runtime, agents-cli 1.1.0+).

The browser talks ONLY to this proxy (same origin, no CORS, no GCP creds in the
browser). The proxy authenticates with Application Default Credentials and
forwards chat to the deployed agent over the A2A protocol, returning replies as
structured parts the chat UI knows how to show:

  * {"kind": "text", "text": ...}  -> a normal chat bubble
  * {"kind": "a2ui", "data": ...}  -> one A2UI message (beginRendering /
    surfaceUpdate); static/index.html renders these as a card.
"""

import json
import os
import uuid

import google.auth
import google.auth.transport.requests
import httpx
from a2a.client import ClientConfig, ClientFactory
from a2a.types import (
    AgentCard,
    Message,
    Part,
    Role,
    SendMessageRequest,
)
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from google.protobuf.json_format import MessageToDict, ParseDict

RESOURCE = os.environ.get(
    "AGENT_ENGINE_RESOURCE_NAME",
    "projects/155941594943/locations/us-east1/reasoningEngines/5296567413322547200",
)
AGENT_DIRECTORY = os.environ.get("AGENT_DIRECTORY", "app")
LOCATION = RESOURCE.split("/locations/")[1].split("/")[0]

A2A_BASE = (
    f"https://{LOCATION}-aiplatform.googleapis.com/reasoningEngines/v1/"
    f"{RESOURCE}/api/a2a/{AGENT_DIRECTORY}"
)
A2A_CARD_URL = f"{A2A_BASE}/.well-known/agent-card.json"

_A2UI_MIME = "application/json+a2ui"

_creds, _ = google.auth.default(
    scopes=["https://www.googleapis.com/auth/cloud-platform"]
)


def _auth_headers() -> dict[str, str]:
    _creds.refresh(google.auth.transport.requests.Request())
    return {
        "Authorization": f"Bearer {_creds.token}",
        "Content-Type": "application/json",
    }


app = FastAPI()


@app.exception_handler(Exception)
async def _json_errors(request: Request, exc: Exception):
    return JSONResponse(
        status_code=200,
        content={
            "parts": [{"kind": "text", "text": f"Error: {type(exc).__name__}: {exc}"}]
        },
    )


_contexts: dict[str, str] = {}
_card: AgentCard | None = None


async def _get_card(client: httpx.AsyncClient) -> AgentCard:
    global _card
    if _card is None:
        resp = await client.get(A2A_CARD_URL)
        resp.raise_for_status()
        _card = ParseDict(resp.json(), AgentCard(), ignore_unknown_fields=True)
    return _card


def _extract_parts(parts: list) -> list[dict]:
    out: list[dict] = []
    for p in parts:
        d = MessageToDict(p) if hasattr(p, "DESCRIPTOR") else (p if isinstance(p, dict) else {})
        text = d.get("text")
        if text:
            out.append({"kind": "text", "text": text})
        elif "data" in d:
            inner = d["data"]
            if isinstance(inner, dict):
                meta = inner.get("metadata", {})
                mime = meta.get("mimeType") if isinstance(meta, dict) else None
                a2ui_payload = inner.get("data") or inner
                if mime == _A2UI_MIME or (isinstance(a2ui_payload, dict) and any(k in a2ui_payload for k in ("beginRendering", "surfaceUpdate", "dataModelUpdate"))):
                    out.append({"kind": "a2ui", "data": a2ui_payload})
                else:
                    out.append({"kind": "text", "text": json.dumps(inner)})
            elif isinstance(inner, str):
                try:
                    parsed = json.loads(inner)
                    if isinstance(parsed, dict) and any(k in parsed for k in ("beginRendering", "surfaceUpdate", "dataModelUpdate")):
                        out.append({"kind": "a2ui", "data": parsed})
                    else:
                        out.append({"kind": "text", "text": inner})
                except Exception:
                    out.append({"kind": "text", "text": inner})
        elif "file" in d:
            uri = d["file"].get("uri") if isinstance(d["file"], dict) else getattr(d["file"], "uri", None)
            if uri:
                out.append({"kind": "text", "text": uri})
    return out


@app.post("/chat")
async def chat(req: Request):
    body = await req.json()
    message = body.get("message", "")
    user_id = body.get("user_id") or "web-user"
    parts: list[dict] = []

    async with httpx.AsyncClient(headers=_auth_headers(), timeout=120) as client:
        card = await _get_card(client)
        factory = ClientFactory(
            ClientConfig(
                httpx_client=client,
            )
        )
        a2a_client = factory.create(card)

        msg = Message(
            message_id=str(uuid.uuid4()),
            role=Role.ROLE_USER,
            parts=[Part(text=message)],
            context_id=_contexts.get(user_id),
        )
        send_req = SendMessageRequest(message=msg)

        last_task = None
        got_artifact_update = False
        async for event in a2a_client.send_message(send_req):
            if event.HasField("task"):
                last_task = event.task
                if event.task.context_id:
                    _contexts[user_id] = event.task.context_id
            if event.HasField("artifact_update"):
                got_artifact_update = True
                parts.extend(_extract_parts(event.artifact_update.artifact.parts))
            elif event.HasField("message"):
                parts.extend(_extract_parts(event.message.parts))

        if not got_artifact_update and last_task is not None:
            for artifact in getattr(last_task, "artifacts", []) or []:
                parts.extend(_extract_parts(artifact.parts))

    if not parts:
        parts = [{"kind": "text", "text": "(The agent didn't return a reply.)"}]
    return JSONResponse({"parts": parts})


app.mount("/", StaticFiles(directory="frontend/static" if os.path.exists("frontend/static") else "static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8085)))
