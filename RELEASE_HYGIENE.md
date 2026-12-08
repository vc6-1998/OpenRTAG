# Sanitized publication candidate

Legacy credential literals, including commented examples, have been removed.
Optional hosted APIs now read runtime environment variables. See .env.example
and textprocess/README.md. The provider URLs, prompts, model defaults,
experimental methods, configurations and recorded results are unchanged.
Personal server paths in documentation use relative links; the optional conda
activation example resolves the local conda installation.

Before packaging, run:

    python tools/check_release_hygiene.py
    python tests/test_release_credentials.py

The scan checks common credential patterns and personal server paths. It is an
offline check, not a service-side revocation or a universal anonymity guarantee.
It does not download models, contact API providers, or run experiments.
