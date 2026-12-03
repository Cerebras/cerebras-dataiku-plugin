"""Model catalog knowledge that the Cerebras API does not expose.

`GET /v1/models` returns only `id` and `owned_by` -- no context window, no capability
flags -- so vision support has to be known locally. The connection has a checkbox to
force it on for anything newer than this list.
"""

import collections

# All three sets are kept in step with
# https://inference-docs.cerebras.ai/capabilities/image-inputs.
#
# Tool-result images are the narrower capability, so the vision catalog is derived
# from it rather than listed twice. kimi-k2.7-code is customer-trials-only, so most
# keys cannot reach it; listing it costs nothing and saves the few who can from
# ticking an override.
TOOL_IMAGE_MODELS = frozenset(["gemma-4-31b", "kimi-k2.7-code", "kimi-k3", "kimi-k3.1-pro"])

# Documented as accepting images in user messages only: the Shared endpoint
# rejects an image in a tool message.
USER_IMAGE_ONLY_MODELS = frozenset(["qwen-3.8-27b"])

VISION_MODELS = TOOL_IMAGE_MODELS | USER_IMAGE_ONLY_MODELS


ImageSupport = collections.namedtuple("ImageSupport", "user_messages tool_results")


def image_support(model_id, force_images=False, force_tool_images=False):
    """Which messages `model_id` accepts images on, as an ImageSupport pair.

    The catalog above covers the documented models. The two overrides exist for
    Dedicated endpoints serving them under an organization-specific ID, which no
    list can anticipate.

    An override can only widen what the catalog does not know about, never
    contradict what it does: forcing tool images on a model documented as
    user-messages-only is ignored, because ticking a box does not change what the
    endpoint accepts. It would only move the rejection from a clear error here to
    an opaque 400 from the API.
    """
    tool_results = model_id in TOOL_IMAGE_MODELS or (
        force_tool_images and model_id not in USER_IMAGE_ONLY_MODELS
    )
    # Every endpoint that takes an image in a tool result takes one in a user
    # message, so enabling the narrower capability implies the wider one.
    user_messages = tool_results or model_id in VISION_MODELS or force_images
    return ImageSupport(user_messages=user_messages, tool_results=tool_results)


def model_label(model_id):
    """Human label for a model ID, flagging the ones that accept images.

    Used by tests/live_check.py; nothing in the plugin calls this at runtime.
    """
    return "{} (vision)".format(model_id) if model_id in VISION_MODELS else model_id
