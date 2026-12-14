---
name: Bot health server
description: Durable startup and workflow constraint for the Telegram bot's embedded Flask health-check.
---

The Telegram bot embeds a lightweight Flask health server in a daemon thread. The server listens on the workflow `PORT` (default 5000) and exposes `/` and `/health`; Telegram polling remains on the main asyncio thread.

**Why:** Requiring the console workflow to wait for the HTTP port caused workflow startup timeouts even though Flask was already listening and the bot was polling normally.

**How to apply:** Keep the Telegram workflow configured as a console process without `waitForPort`. Use the Flask endpoint for external health checks when the hosting environment exposes the process port.