"""Structured completions from a configured OpenAI-compatible model server."""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class ModelSettings:
    server: str = "http://127.0.0.1:11434/v1"
    model: str = ""

    def __post_init__(self):
        server = self.server.strip().rstrip("/")
        url = urlsplit(server)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username
                or url.password or url.query or url.fragment):
            raise ValueError("Enter an HTTP or HTTPS API base URL without credentials or a query.")
        if not url.path:
            server += "/v1"
        object.__setattr__(self, "server", server)
        object.__setattr__(self, "model", self.model.strip())


class ModelServerError(RuntimeError):
    def __init__(self, status, detail):
        self.status = status
        self.detail = detail
        super().__init__(f"Model server returned HTTP {status}: {detail}")


class ModelConnectionError(RuntimeError):
    """The configured server did not complete the request."""


class OpenAIChatClient:
    def __init__(self, settings: ModelSettings):
        self.server = settings.server
        self.response_format = "json_schema"
        models = self.request("/models").get("data", [])
        if settings.model:
            selected = next((
                item for item in models
                if settings.model == item.get("id") or settings.model in (item.get("aliases") or [])
            ), None)
            if selected is None:
                raise RuntimeError(f"The model server does not list {settings.model!r}.")
        elif len(models) == 1:
            selected = models[0]
        else:
            names = ", ".join(item["id"] for item in models)
            raise RuntimeError(
                f"Choose a model ID in Refinement settings. Available models: {names}."
                if names else "The model server has no models available."
            )
        self.model = selected["id"]
        self.identity = (self.server, self.model)
        self.completion_options = {"temperature": 0, "max_tokens": 384}
        provider = selected.get("owned_by")
        if provider == "strata":
            self.completion_options.update(reasoning_effort="none", max_tokens=1024)
        elif provider in {"llamacpp", "llama.cpp"}:
            self.completion_options["chat_template_kwargs"] = {"enable_thinking": False}

    def request(self, path, payload=None):
        data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        request = Request(self.server + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=90 if data else 5) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read(700).decode("utf-8", errors="replace")
            raise ModelServerError(error.code, detail) from error
        except (URLError, OSError) as error:
            raise ModelConnectionError(f"Model server at {self.server} is unavailable: {error}") from error

    def complete_json(self, messages, schema):
        options = {**self.completion_options, "model": self.model, "messages": messages}
        if self.response_format == "json_schema":
            try:
                response = self.request("/chat/completions", {
                    **options,
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": "subtitle_decision", "strict": True, "schema": schema,
                    }},
                })
            except ModelServerError as error:
                if error.status not in {400, 422} or not any(
                    term in error.detail.lower() for term in ("json_schema", "response_format")
                ):
                    raise
                self.response_format = "json_object"
        if self.response_format == "json_object":
            instruction = "Return JSON matching this schema: " + json.dumps(schema)
            if messages and messages[0]["role"] == "system":
                instruction = messages[0]["content"] + "\n\n" + instruction
                messages = messages[1:]
            response = self.request("/chat/completions", {
                **options, "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": instruction},
                    *messages,
                ],
            })
        try:
            choice = response["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError(f"The model stopped with {choice['finish_reason']!r}.")
            return json.loads(choice["message"]["content"])
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("The model returned an invalid completion.") from error
