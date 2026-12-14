---
name: Artifact production entrypoint
description: Deployment constraint and chosen architecture for the bot's web artifact.
---

Artifact-mode deployments use the service definitions in `.replit-artifact/artifact.toml`; the root `.replit` deployment run command is ignored. The dashboard artifact therefore uses one production entrypoint that starts the Telegram/Flask process and serves the built status page, with the dashboard proxying health requests to the bot's internal Flask port.

**Why:** A static web service alone would publish the status page but leave the Telegram polling process stopped in production, while the artifact schema does not accept a second production service in this web artifact.

**How to apply:** Keep production startup changes in `deployment_entrypoint.py` and the artifact's production `run`/`build` settings. After Publish, verify both the dashboard startup probe and Telegram polling logs.