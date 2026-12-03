"""Cerebras Inference implementation of the Dataiku custom LLM contract.

DSS instantiates the BaseLLM subclass below once per connection, calls set_config()
with the values from llm.json, then process() / process_stream() per completion.
"""

import logging
import time
from contextlib import contextmanager

# Provided by DSS at runtime and not installable from PyPI -- never add it to a
# requirements file.
from dataiku.llm.python import BaseLLM  # type: ignore[import-not-found]

from dku_cerebras import DEFAULT_BASE_URL
from dku_cerebras.client import CerebrasClient
from dku_cerebras.credentials import api_key_from_config
from dku_cerebras.mapping import (build_payload, coerce_extra_body, parse_completion,
                                  reasoning_visibility_from_config, stream_to_dataiku_chunks)
from dku_cerebras.models import image_support

logger = logging.getLogger(__name__)


def _now_ms():
    """Wall-clock milliseconds, the unit DSS span timestamps are in."""
    return int(time.time() * 1000)


@contextmanager
def _traced(trace, name):
    """Yield a DSS trace span named `name`, or None if tracing is unavailable.

    Spans are begun and ended explicitly rather than with the span's own context
    manager, because process_stream() has to close its span at a point the `with`
    block cannot express -- see the footer handling there.

    Every call into the tracing API is guarded, and a span that fails to start
    degrades to None rather than propagating: tracing is observability, never a
    reason to fail the completion it was only meant to describe.
    """
    span = None
    started = False
    try:
        span = trace.subspan(name)
        span.begin(_now_ms())
        started = True
    except Exception:
        logger.debug("Could not start trace span '%s'", name, exc_info=True)

    try:
        yield span
    finally:
        # Only end a span that actually began; DSS rejects the mismatch.
        if started:
            try:
                span.end(_now_ms())
            except Exception:
                logger.debug("Could not end trace span '%s'", name, exc_info=True)


def _set_trace_attributes(span, attributes):
    """Record attributes on a DSS trace span, tolerating tracing API differences.

    Tracing is observability, never a reason to fail a completion.
    """
    if span is None:
        return
    try:
        for key, value in attributes.items():
            if value is not None:
                span.attributes[key] = value
    except Exception:
        logger.debug("Could not write trace attributes", exc_info=True)


class CerebrasLLM(BaseLLM):
    def __init__(self):
        self.config = {}
        self.plugin_config = {}
        self.model = None
        self.served_model = None
        self.image_support = None
        self.reasoning_effort = None
        self.reasoning_visibility = None
        self.extra_body = {}

    def set_config(self, config, plugin_config):
        self.config = config or {}
        self.plugin_config = plugin_config or {}

        # Presets hold only the credential -- shared or per-user, see credentials.py.
        # The endpoint lives on the connection so the two are managed independently.
        api_key = api_key_from_config(self.config)
        base_url = self.config.get("base_url") or DEFAULT_BASE_URL

        self.model = (self.config.get("model") or "").strip()
        if not self.model:
            raise ValueError(
                "No model configured. Set a Cerebras model ID such as gpt-oss-120b; see "
                "https://inference-docs.cerebras.ai/models/overview for the catalog."
            )

        self.extra_body = coerce_extra_body(self.config.get("extra_body"))

        # Extra payload fields are merged into the request last, so one naming a
        # model redirects every request on this connection. Capabilities, the
        # trace and the logs all follow the model that will actually serve it
        # rather than the one typed into the form.
        self.served_model = self.extra_body.get("model") or self.model
        if self.served_model != self.model:
            logger.warning(
                "Extra payload fields redirect this connection from model %s to %s.",
                self.model, self.served_model,
            )

        # /v1/models does not report capabilities, so they come from the catalog
        # in models.py, with the two connection checkboxes as overrides for
        # endpoints it cannot name.
        self.image_support = image_support(
            self.served_model,
            force_images=bool(self.config.get("supports_images", False)),
            force_tool_images=bool(self.config.get("supports_tool_images", False)),
        )

        self.reasoning_effort = self.config.get("reasoning_effort") or None
        # Opt-in, and resolved once here like every other connection setting.
        self.reasoning_visibility = reasoning_visibility_from_config(self.config)

        self.client = CerebrasClient(
            api_key=api_key,
            base_url=base_url,
            timeout=self.config.get("request_timeout", 300),
            max_retries=self.config.get("max_retries", 3),
        )

        logger.info(
            "Cerebras connection configured for model %s at %s (reasoning visibility %s)",
            self.served_model, base_url, self.reasoning_visibility,
        )

    def _build_payload(self, query, settings):
        return build_payload(
            model=self.served_model,
            query=query,
            settings=settings,
            supports_images=self.image_support.user_messages,
            supports_tool_images=self.image_support.tool_results,
            reasoning_effort=self.reasoning_effort,
            extra_body=self.extra_body,
        )

    def process(self, query, settings, trace):
        payload = self._build_payload(query, settings)

        with _traced(trace, "Cerebras chat completion") as span:
            _set_trace_attributes(span, {
                "model": self.served_model,
                "messageCount": len(payload.get("messages", [])),
                "stream": False,
            })

            response_data = self.client.chat_completion(payload)
            result = parse_completion(
                response_data,
                reasoning_visibility=self.reasoning_visibility,
            )

            # `_reasoning` is not part of the DSS response contract: surface it on the
            # trace for debugging, then drop it before returning.
            reasoning = result.pop("_reasoning", None)
            _set_trace_attributes(span, {
                "finishReason": result.get("finishReason"),
                "promptTokens": result.get("promptTokens"),
                "completionTokens": result.get("completionTokens"),
                "cerebrasTimeInfo": response_data.get("time_info"),
                "reasoning": reasoning or None,
            })

            return result

    def process_stream(self, query, settings, trace):
        payload = self._build_payload(query, settings)

        footer = None
        with _traced(trace, "Cerebras chat completion (streaming)") as span:
            _set_trace_attributes(span, {
                "model": self.served_model,
                "messageCount": len(payload.get("messages", [])),
                "stream": True,
            })

            response = self.client.stream_chat_completion(payload)
            try:
                for chunk in stream_to_dataiku_chunks(
                    response.iter_lines(),
                    reasoning_visibility=self.reasoning_visibility,
                ):
                    if "footer" in chunk:
                        _set_trace_attributes(span, chunk["footer"])
                        footer = chunk
                        break
                    yield chunk
            finally:
                response.close()

        # Held back until the span has closed above: DSS serializes the trace as
        # soon as it receives the footer.
        if footer is not None:
            yield footer
