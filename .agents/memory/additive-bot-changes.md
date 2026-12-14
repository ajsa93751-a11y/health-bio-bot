---
name: Additive bot changes
description: The user's standing project constraint for extending the Telegram bot without removing or replacing existing code.
---

When extending the Telegram bot, do not delete, rename, or rewrite existing functions. Prefer new UI helpers and handlers; only add narrow call-site wiring when the user has approved it. Before changing bot files, show the discovered functionality and the proposed additions, then wait for confirmation.

**Why:** The user has repeatedly emphasized that existing bot behavior and code must remain intact.

**How to apply:** Keep analysis, model, health-server, and existing report logic unchanged unless the user explicitly approves a specific change. Verify diffs contain only the additive wiring that was approved.
