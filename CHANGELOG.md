# Changelog

## Unreleased

**Behaviour change.** Reasoning returned by the model is now available to callers
as a `REASONING` artifact, controlled by the new **Reasoning visibility** setting
on the connection. The default, **Trace only**, matches the previous behaviour:
reasoning reaches the query trace and never the caller. Existing connections keep
what they had — review the setting if you want reasoning surfaced to users.

The **Include reasoning in the answer** checkbox is replaced by that setting.
Connections still storing it are migrated on read: off stays **Trace only**, on
becomes **Artifact and text**.

## Version 1.0.0 - Initial release - 2026-09-08

Adds Cerebras Inference to the Dataiku LLM Mesh as a custom LLM connection, making
Cerebras models available anywhere Dataiku offers an LLM.
