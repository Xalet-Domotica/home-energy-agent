# Xalet Energy

Home Assistant add-on that turns Energy Dashboard meters into a 7-day kilowatt-hour and euro summary. Open the Ingress panel and run the analysis. The report only reads. If you turn on `allow_automation_apply`, you can approve a proposed automation, and disable or remove it again. See [DOCS.md](DOCS.md#what-the-add-on-writes).

The add-on starts in deterministic mode, so it boots before you configure a language model. Use the Ingress **Language model** panel to test Ollama, OpenAI, or Anthropic, then apply a model for the current session. Energy Dashboard auto-discovery is on by default.
