# API access finding

- config.yaml: llm.provider = mock (model mock-1). Supported providers listed: mock | anthropic | openai. api_key_env default ANTHROPIC_API_KEY (commented).
- .env: defines GEMINI_API_KEY (non-empty). Does not define ANTHROPIC_API_KEY or OPENAI_API_KEY. Key value not printed.
- Gap: config/provider code lists no gemini provider, so the configured providers (anthropic/openai) have no key. Real LLM use needs a Gemini adapter (not verified in code) or a different key. Network call not tested.
- Conclusion: mock runs work now. Real-LLM access: a Gemini key exists, but not usable by existing providers without an adapter.
