"""Translation between the Dataiku LLM Mesh contract and the Cerebras chat completions API.

Everything here is pure: no network, no DSS imports. That keeps the tricky parts
(message rewriting, streaming assembly) testable outside DSS -- see tests/.

Cerebras is OpenAI-compatible, so the shapes below are the OpenAI ones with a few
Cerebras specifics called out inline.
"""

import json
import logging
from urllib.parse import urlsplit
from uuid import uuid4

logger = logging.getLogger(__name__)

# Dataiku CompletionSettings key -> Cerebras payload key, for settings that map 1:1.
SIMPLE_SETTINGS = {
    "temperature": "temperature",
    "topP": "top_p",
    "maxOutputTokens": "max_completion_tokens",
    "presencePenalty": "presence_penalty",
    "frequencyPenalty": "frequency_penalty",
    "stopSequences": "stop",
    "logitBias": "logit_bias",
    "seed": "seed",
    "logProbs": "logprobs",
    "topLogProbs": "top_logprobs",
}

# Cerebras accepts PNG and JPEG only, and only as base64 data URIs:
# https://inference-docs.cerebras.ai/capabilities/image-inputs
SUPPORTED_IMAGE_MIME_TYPES = frozenset(["image/png", "image/jpeg"])

IMAGE_INPUTS_DOC_URL = "https://inference-docs.cerebras.ai/capabilities/image-inputs"

# Base64 prefixes ("magic numbers") used to label inline images with a MIME type.
# Detecting rather than assuming means an unsupported format is named in the error
# the user sees, instead of going out as a mislabelled payload and coming back a 400.
# GIF and WebP are listed precisely because they are *not* supported -- recognising
# them is what lets the rejection say which format was supplied.
_BASE64_SIGNATURES = (
    ("iVBORw0KGgo", "image/png"),
    ("/9j/", "image/jpeg"),
    ("R0lGODlh", "image/gif"),
    ("UklGR", "image/webp"),
)

_DATA_URI_SCHEME = "data:"

# Prompt parts that carry an image. IMAGE_URL is the older DSS spelling of
# IMAGE_URI; both are handled because a plugin outlives the DSS version it was
# written against.
_IMAGE_PART_TYPES = ("IMAGE_INLINE", "IMAGE_URL", "IMAGE_URI")

# An unrecognised part is skipped, which is right for a part that does not change
# the answer and wrong for one that does. DSS has renamed image parts before, so
# anything announcing itself as an image is rejected loudly instead.
_IMAGE_PART_MARKER = "IMAGE"

STREAM_DONE_SENTINEL = "[DONE]"

# How much of the model's reasoning a connection hands back to its callers.
# Reasoning routinely restates the system prompt and quotes retrieved documents
# verbatim, so it is withheld unless an administrator asks for it -- see
# reasoning_visibility_from_config().
TRACE_ONLY = "TRACE_ONLY"
ARTIFACT = "ARTIFACT"
ARTIFACT_AND_TEXT = "ARTIFACT_AND_TEXT"

REASONING_VISIBILITIES = frozenset([TRACE_ONLY, ARTIFACT, ARTIFACT_AND_TEXT])

DEFAULT_REASONING_VISIBILITY = TRACE_ONLY


class UnsupportedPromptError(ValueError):
    """Raised when a prompt asks for something this model cannot do."""


def detect_mime_type(b64_string):
    """MIME type for a base64 payload from its magic number, or None if unrecognised.

    Returns None rather than guessing: an unrecognised payload is rejected, not
    relabelled as PNG and sent anyway.
    """
    for signature, mime_type in _BASE64_SIGNATURES:
        if b64_string.startswith(signature):
            return mime_type
    return None


def data_uri_mime_type(url):
    """The MIME type declared by a `data:<type>;base64,...` URI, lowercased.

    Returns "" when the URI declares none, as in `data:;base64,...`, which is then
    rejected like any other unsupported format.
    """
    header = url[len(_DATA_URI_SCHEME):].split(",", 1)[0]
    return header.split(";")[0].strip().lower()


def _unsupported_format_error(mime_type):
    return UnsupportedPromptError(
        "Cerebras accepts PNG and JPEG images only, but this prompt carries {}. "
        "Convert the image to PNG or JPEG and try again. See {}".format(
            mime_type or "an unrecognised image format", IMAGE_INPUTS_DOC_URL
        )
    )


def _safe_url_summary(url):
    """`scheme://host/...` for an error message, dropping the path and query string.

    Those can carry signed tokens, and this string reaches the DSS logs.
    """
    split = urlsplit(url)
    if split.scheme and split.netloc:
        return "{}://{}/...".format(split.scheme, split.netloc)
    return url[:40]


def normalize_tool_calls(tool_calls):
    """Coerce assistant tool calls into the OpenAI wire format.

    Accepts both the nested `{"function": {...}}` shape and the flatter variants
    DSS has used, and always emits `arguments` as a JSON string.
    """
    normalized = []
    for index, tool_call in enumerate(tool_calls or []):
        function = tool_call.get("function") or {}
        name = function.get("name") or tool_call.get("name") or tool_call.get("functionName")
        arguments = function.get("arguments")
        if arguments is None:
            arguments = tool_call.get("arguments")
        if arguments is None:
            arguments = "{}"
        elif not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        call_id = tool_call.get("id") or tool_call.get("callId") or "call_{}".format(index)
        normalized.append({
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })
    return normalized


def _build_content_parts(parts, role, supports_images):
    """Turn a Dataiku multimodal `parts` list into an OpenAI `content` array."""
    content_parts = []

    for part in parts:
        part_type = part.get("type")

        if part_type == "TEXT":
            content_parts.append({"type": "text", "text": part.get("text", "")})
            continue

        if part_type not in _IMAGE_PART_TYPES:
            if part_type and _IMAGE_PART_MARKER in part_type.upper():
                # Dropping this would send the request anyway and let the model
                # answer about an image it never received.
                raise UnsupportedPromptError(
                    "This prompt carries an image part of type '{}', which this plugin does "
                    "not know how to read. Supply the image as an inline base64 PNG or JPEG "
                    "instead. See {}".format(part_type, IMAGE_INPUTS_DOC_URL)
                )
            logger.warning("Ignoring unsupported prompt part of type %s", part_type)
            continue

        if not supports_images:
            if role == "tool":
                raise UnsupportedPromptError(
                    "This connection does not support images in tool results. Return text from "
                    "the tool or use a Dedicated endpoint that accepts tool images."
                )
            raise UnsupportedPromptError(
                "The prompt contains an image but this connection is not configured for a "
                "vision-capable model. Set Model to one that accepts image inputs (e.g. "
                "qwen-3.8-27b), or tick 'Force image input support' on the connection if "
                "it is a vision model the plugin does not recognise yet."
            )
        if role not in ("user", "tool"):
            raise UnsupportedPromptError(
                "Cerebras only accepts image inputs on user or supported tool messages, got role '{}'.".format(role)
            )

        if part_type == "IMAGE_INLINE":
            inline_image = part.get("inlineImage", "")
            mime_type = detect_mime_type(inline_image)
            if mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
                raise _unsupported_format_error(mime_type)
            url = "data:{};base64,{}".format(mime_type, inline_image)
        else:
            # `imageUrl` is what DSS serializes; `url` and `uri` are older
            # spellings. Reading all three means a DSS version this plugin was
            # not built against loses an error message, not the image.
            source_url = part.get("imageUrl") or part.get("url") or part.get("uri") or ""
            if not source_url.startswith(_DATA_URI_SCHEME):
                # The API does not fetch remote images, and neither does this plugin:
                # downloading a URL chosen by whoever wrote the prompt would make the
                # DSS backend fetch arbitrary addresses on their behalf, including ones
                # only it can reach. The image has to arrive in the prompt itself.
                raise UnsupportedPromptError(
                    "Cerebras does not accept remote image URLs, and this plugin does not "
                    "download them. Embed the image in the prompt as a base64 PNG or JPEG "
                    "data URI instead of linking to {}. See {}".format(
                        _safe_url_summary(source_url) or "a remote URL", IMAGE_INPUTS_DOC_URL
                    )
                )
            mime_type = data_uri_mime_type(source_url)
            if mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
                raise _unsupported_format_error(mime_type)
            url = source_url

        content_parts.append({"type": "image_url", "image_url": {"url": url}})

    return content_parts


def _build_tool_content(tool_output, supports_tool_images):
    """One tool result as Cerebras `content`: a string, or parts if it has an image.

    DSS supplies the result as an `output` string, a `parts` list, or both; the
    string comes first because it is the result proper and the parts annotate it.
    """
    output = tool_output.get("output", "")
    text = output if isinstance(output, str) else json.dumps(output)
    parts = _build_content_parts(tool_output.get("parts") or [], "tool", supports_tool_images)
    if text:
        parts.insert(0, {"type": "text", "text": text})

    # An empty text part says nothing in either shape, so it is dropped in both.
    parts = [part for part in parts if part["type"] != "text" or part["text"]]

    if any(part["type"] == "image_url" for part in parts):
        return parts
    return "\n".join(part["text"] for part in parts)


def build_messages(messages, supports_images=False, supports_tool_images=False):
    """Rewrite a Dataiku `query["messages"]` list into Cerebras `messages`."""
    built = []

    for message in messages or []:
        role = message.get("role")

        if role == "assistant" and message.get("toolCalls"):
            built.append({
                "role": "assistant",
                # Must be present alongside tool_calls, even when null.
                "content": message.get("content"),
                "tool_calls": normalize_tool_calls(message["toolCalls"]),
            })

        elif role == "tool" and message.get("toolOutputs"):
            # DSS batches every tool result into one message; the API wants one per call.
            for tool_output in message["toolOutputs"]:
                built.append({
                    "role": "tool",
                    "tool_call_id": tool_output.get("callId") or tool_output.get("id"),
                    "content": _build_tool_content(tool_output, supports_tool_images),
                })

        elif "parts" in message:
            built.append({
                "role": role,
                "content": _build_content_parts(message["parts"], role,
                                                supports_tool_images if role == "tool" else supports_images),
            })

        else:
            built.append({"role": role, "content": message.get("content", "")})

    return built


def _build_tool_choice(tool_choice):
    """Map a Dataiku toolChoice to the Cerebras `tool_choice` field."""
    if not tool_choice:
        return None

    if isinstance(tool_choice, str):
        value = tool_choice.lower()
        return value if value in ("auto", "none", "required") else None

    choice_type = (tool_choice.get("type") or "").lower()
    if choice_type in ("auto", "none", "required"):
        return choice_type
    if choice_type in ("tool_name", "function", "tool"):
        name = tool_choice.get("name") or (tool_choice.get("function") or {}).get("name")
        if name:
            return {"type": "function", "function": {"name": name}}
    return None


# Where nested schemas sit, keyed by how they are held: one schema, a list of them,
# or a name -> schema mapping. Walking these positions explicitly rather than every
# dict avoids mistaking a property *named* "properties" for a schema.
_NESTED_SCHEMA = ("items", "not", "if", "then", "else")
_NESTED_SCHEMA_LIST = ("anyOf", "allOf", "oneOf", "prefixItems")
_NESTED_SCHEMA_MAP = ("properties", "$defs", "definitions", "patternProperties")


def _prepare_strict_schema(schema):
    """Copy `schema` with additionalProperties:false on every object.

    Strict decoding rejects the request unless every object carries the key, and
    DSS routinely omits it -- so it is injected rather than demanded.

    Returns (prepared, strictable). `strictable` is False when the schema asks for
    additional properties somewhere, which strict mode cannot honour; the caller
    then sends the original schema unstrict instead of silently overruling it.
    """
    if not isinstance(schema, dict):
        return schema, True

    prepared = dict(schema)
    strictable = True

    for key in _NESTED_SCHEMA:
        if isinstance(prepared.get(key), dict):
            prepared[key], ok = _prepare_strict_schema(prepared[key])
            strictable = strictable and ok

    for key in _NESTED_SCHEMA_LIST:
        if isinstance(prepared.get(key), list):
            children = [_prepare_strict_schema(child) for child in prepared[key]]
            prepared[key] = [child for child, _ in children]
            strictable = strictable and all(ok for _, ok in children)

    for key in _NESTED_SCHEMA_MAP:
        if isinstance(prepared.get(key), dict):
            walked = {}
            for name, child in prepared[key].items():
                walked[name], ok = _prepare_strict_schema(child)
                strictable = strictable and ok
            prepared[key] = walked

    if prepared.get("type") == "object" or "properties" in prepared:
        allows_extra = prepared.get("additionalProperties")
        if allows_extra is None:
            prepared["additionalProperties"] = False
        elif allows_extra is not False:
            strictable = False

    return prepared, strictable


def _build_response_format(response_format):
    """Map a Dataiku responseFormat to the Cerebras `response_format` field."""
    if not response_format:
        return None

    format_type = (response_format.get("type") or "").lower()
    schema = response_format.get("schema") or response_format.get("jsonSchema")

    if schema:
        prepared, strictable = _prepare_strict_schema(schema)
        json_schema = {
            "name": response_format.get("name") or "response",
            "schema": prepared if strictable else schema,
        }
        if strictable:
            json_schema["strict"] = True
        else:
            # Unstrict still honours the schema as a prompt-level contract; the model
            # just is not constrained to it during decoding.
            logger.warning(
                "Not requesting strict decoding: the schema allows additional "
                "properties, which strict mode cannot express."
            )
        return {"type": "json_schema", "json_schema": json_schema}
    if format_type in ("json", "json_object"):
        return {"type": "json_object"}
    return None


def coerce_extra_body(extra_body):
    """Parse a DSS MAP param into payload fields.

    DSS MAP values are always strings, so `"true"` and `"{\"a\": 1}"` are decoded
    into real JSON types; anything that is not valid JSON is passed through as text.
    """
    coerced = {}
    for key, raw_value in (extra_body or {}).items():
        if not isinstance(raw_value, str):
            coerced[key] = raw_value
            continue
        try:
            coerced[key] = json.loads(raw_value)
        except (TypeError, ValueError):
            coerced[key] = raw_value
    return coerced


def build_payload(model, query, settings, supports_images=False, reasoning_effort=None,
                  extra_body=None, supports_tool_images=False):
    """Build the JSON body for POST /v1/chat/completions.

    The `stream` field is deliberately absent: CerebrasClient sets it, so it cannot
    disagree with the HTTP read mode.

    Capabilities arrive decided. Which model actually serves the request is a
    connection-level question -- extra payload fields can redirect it -- and is
    settled in set_config(), so nothing here has to know the catalog.
    """
    settings = settings or {}

    payload = {
        "model": model,
        "messages": build_messages(query.get("messages"), supports_images, supports_tool_images),
    }

    for dss_key, cerebras_key in SIMPLE_SETTINGS.items():
        if settings.get(dss_key) is not None:
            payload[cerebras_key] = settings[dss_key]

    tools = settings.get("tools")
    if tools:
        payload["tools"] = tools
        tool_choice = _build_tool_choice(settings.get("toolChoice"))
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

    response_format = _build_response_format(settings.get("responseFormat"))
    if response_format:
        if tools:
            # Some models reject requests carrying both, and the ones that accept them
            # prioritise tool calling, so response_format holds either way.
            logger.warning(
                "Dropping response_format: Cerebras does not support combining it with tools."
            )
        else:
            payload["response_format"] = response_format

    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    payload.update(coerce_extra_body(extra_body))
    return payload


def _usage_to_dataiku(usage):
    """Map Cerebras usage onto the DSS token counters."""
    usage = usage or {}
    prompt_tokens = usage.get("prompt_tokens", 0) or 0
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        # Some responses report only the total.
        completion_tokens = max((usage.get("total_tokens", 0) or 0) - prompt_tokens, 0)
    return {"promptTokens": prompt_tokens, "completionTokens": completion_tokens}


def _log_prob_entry(entry):
    """One scored token as DSS wants it, or None when the entry is unusable.

    A score with no token to attach it to, and a token with no score, each say
    nothing. Defaulting the missing half would say something false -- a logProb
    of 0.0 reads as "certain" -- so the entry is dropped instead.
    """
    if not isinstance(entry, dict):
        return None
    token = entry.get("token")
    log_prob = entry.get("logprob")
    if not isinstance(token, str) or not isinstance(log_prob, (int, float)):
        return None
    return {"token": token, "logProb": log_prob}


def _log_prob_entries(entries):
    """Map a list of scored tokens, dropping the ones that are unusable."""
    if not isinstance(entries, list):
        return []
    mapped = (_log_prob_entry(entry) for entry in entries)
    return [entry for entry in mapped if entry is not None]


def _log_probs_to_dataiku(logprobs):
    """Map the output token scores and alternatives on a Cerebras choice.

    Returns `{}` when there is nothing to report, so callers can merge the result
    unconditionally and a chunk carrying no scores is not emitted at all.

    Malformed entries are dropped rather than raised on. These are scores for an
    answer the model has already produced -- and, when streaming, partly
    delivered -- so losing them must not take the answer down with them.
    """
    tokens = logprobs.get("content") if isinstance(logprobs, dict) else None
    if not isinstance(tokens, list):
        return {}

    scored = []
    for entry in tokens:
        token = _log_prob_entry(entry)
        if token is None:
            continue
        token["topLogProbs"] = _log_prob_entries(entry.get("top_logprobs"))
        scored.append(token)

    dropped = len(tokens) - len(scored)
    if dropped:
        logger.warning(
            "Ignored %d Cerebras token log probabilities missing a token or a score.", dropped
        )
    return {"logProbs": scored} if scored else {}


def reasoning_visibility_from_config(config):
    """How much reasoning this connection returns to its callers.

    Returning reasoning is opt-in. A model's reasoning routinely restates the
    system prompt and quotes retrieved documents, so a connection that has never
    been told what to do with it must keep behaving as it did before artifacts
    existed: on the trace, never in the response.

    `include_reasoning_in_text` is the pre-artifact boolean this setting replaces.
    Connections saved while it was the only control still carry it, so it is
    honoured as the fallback -- an administrator who already chose to show
    reasoning to callers keeps that, and everyone else keeps trace-only.
    """
    raw = config.get("reasoning_visibility")
    name = raw.strip().upper() if isinstance(raw, str) else ""

    if name in REASONING_VISIBILITIES:
        return name
    if name:
        # Unlike an unrecognised credential mode, this cannot fail closed by
        # raising: the safe state *is* the fallback, and refusing to answer over a
        # cosmetic setting would be the worse outcome.
        logger.warning(
            "Unrecognised reasoning visibility '%s'; falling back to %s.",
            raw, DEFAULT_REASONING_VISIBILITY,
        )
    if config.get("include_reasoning_in_text"):
        return ARTIFACT_AND_TEXT
    return DEFAULT_REASONING_VISIBILITY


def _wrap_reasoning(reasoning):
    return "<thinking>\n{}\n</thinking>\n\n".format(reasoning.strip())


def _reasoning_artifact_id(completion_id):
    """A REASONING artifact id, derived from the completion rather than equal to it.

    Deriving leaves room for a second artifact type on the same completion
    without the two sharing an id. A stream that reports no completion id gets a
    generated one, which its caller then has to reuse for every delta -- hence
    deriving the id separately from building the artifact.
    """
    return "{}-reasoning".format(completion_id) if completion_id else uuid4().hex


def _reasoning_artifact(artifact_id, text):
    return {
        "id": artifact_id,
        "type": "REASONING",
        "parts": [{"type": "TEXT", "index": 0, "text": text}],
    }


def parse_completion(response_data, reasoning_visibility=DEFAULT_REASONING_VISIBILITY):
    """Turn a Cerebras chat completion into a Dataiku CompletionResponse.

    Returns text, token counts, tool calls, finish reason and, when
    `reasoning_visibility` allows it, a reasoning artifact. The private
    `_reasoning` field is always populated: it is how the caller reaches the
    trace, which is the one place reasoning goes under every visibility.
    """
    result = {
        "text": "",
        "promptTokens": 0,
        "completionTokens": 0,
        "toolCalls": [],
        "finishReason": "stop",
    }

    choices = response_data.get("choices") or []
    if choices:
        choice = choices[0]
        message = choice.get("message") or {}

        reasoning = message.get("reasoning") or ""
        text = message.get("content") or ""
        if reasoning and reasoning_visibility != TRACE_ONLY:
            result["artifacts"] = [_reasoning_artifact(
                _reasoning_artifact_id(response_data.get("id")), reasoning)]
            if reasoning_visibility == ARTIFACT_AND_TEXT:
                text = _wrap_reasoning(reasoning) + text
        result["text"] = text
        result["_reasoning"] = reasoning
        result.update(_log_probs_to_dataiku(choice.get("logprobs")))

        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            result["toolCalls"] = normalize_tool_calls(tool_calls)
            # The finish reason must say tool_calls or DSS will not run the tools.
            result["finishReason"] = "tool_calls"
        else:
            result["finishReason"] = choice.get("finish_reason") or "stop"

    result.update(_usage_to_dataiku(response_data.get("usage")))
    return result


def parse_stream_line(line):
    """Parse one SSE line into a dict. Returns None for keep-alives and comments."""
    if not line or not line.startswith("data:"):
        return None

    payload = line[len("data:"):].strip()
    if not payload:
        return None
    if payload == STREAM_DONE_SENTINEL:
        return {"_done": True}

    try:
        return json.loads(payload)
    except ValueError:
        logger.warning("Ignoring unparseable SSE chunk: %r", payload[:200])
        return None


def _merge_tool_call_deltas(accumulator, deltas):
    """Accumulate partial tool calls; `arguments` arrives split across chunks."""
    for delta in deltas:
        index = delta.get("index", 0)
        slot = accumulator.setdefault(
            index, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
        )
        if delta.get("id"):
            slot["id"] = delta["id"]
        function = delta.get("function") or {}
        if function.get("name"):
            slot["function"]["name"] = function["name"]
        if function.get("arguments"):
            slot["function"]["arguments"] += function["arguments"]


def stream_to_dataiku_chunks(lines, reasoning_visibility=DEFAULT_REASONING_VISIBILITY):
    """Convert an SSE line iterator into the chunk dicts DSS expects.

    Yields text and, when `reasoning_visibility` allows it, reasoning artifact
    deltas, then one `{"toolCalls": [...]}` once every call is fully assembled,
    then a final `{"footer": {...}}` carrying the token counts and finish reason.

    Streaming has no trace hook for reasoning, so TRACE_ONLY discards it here
    rather than recording it anywhere.
    """
    tool_calls = {}
    usage = None
    finish_reason = None
    reasoning_open = False
    completion_id = None
    reasoning_artifact_id = None

    for raw_line in lines:
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        chunk = parse_stream_line(line)
        if chunk is None:
            continue
        if chunk.get("_done"):
            break
        completion_id = completion_id or chunk.get("id")

        # Usage arrives on the terminal chunk, which may carry no choices.
        if chunk.get("usage"):
            usage = chunk["usage"]

        # Type-guarded: a malformed chunk would otherwise raise mid-stream.
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            continue

        for choice in choices:
            delta = choice.get("delta") or {}

            reasoning = delta.get("reasoning")
            if reasoning and reasoning_visibility != TRACE_ONLY:
                # Derived once: every delta of one completion's reasoning has to
                # carry the same id for DSS to associate them.
                reasoning_artifact_id = (
                    reasoning_artifact_id or _reasoning_artifact_id(completion_id)
                )
                yield {"type": "content", "artifacts": [
                    _reasoning_artifact(reasoning_artifact_id, reasoning)]}
                if reasoning_visibility == ARTIFACT_AND_TEXT:
                    if not reasoning_open:
                        yield {"text": "<thinking>\n"}
                        reasoning_open = True
                    yield {"text": reasoning}

            content = delta.get("content")
            if content and reasoning_open:
                yield {"text": "\n</thinking>\n\n"}
                reasoning_open = False
            content_chunk = _log_probs_to_dataiku(choice.get("logprobs"))
            if content or content_chunk:
                content_chunk["text"] = content or ""
                yield content_chunk

            if delta.get("tool_calls"):
                _merge_tool_call_deltas(tool_calls, delta["tool_calls"])

            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    if reasoning_open:
        yield {"text": "\n</thinking>\n\n"}

    assembled_tool_calls = [tool_calls[index] for index in sorted(tool_calls)]
    if assembled_tool_calls:
        yield {"toolCalls": normalize_tool_calls(assembled_tool_calls)}

    footer = _usage_to_dataiku(usage)
    footer["finishReason"] = "tool_calls" if assembled_tool_calls else (finish_reason or "stop")
    yield {"footer": footer}
