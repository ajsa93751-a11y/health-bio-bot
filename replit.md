# Workspace

## Overview

pnpm workspace monorepo using TypeScript + Python Telegram bot. Each package manages its own dependencies.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm
- **TypeScript version**: 5.9
- **API framework**: Express 5
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)
- **Python**: 3.12 (Telegram bot)

## Telegram Bot — AI Mental Health Bio-feedback

### Location
`bot/mental_health_bot.py`

### Libraries
- **aiogram 3.13.1** — Telegram Bot framework
- **openai** — OpenAI API client (GPT-4o-mini)
- **python-dotenv** — environment variable management

### Features
- `/start` — начать новую сессию
- `/help` — справка
- `/history` — история анализов за сессию
- Анализ текста: эмоции, уровень стресса (0-10), ключевые сигналы, обратная связь, рекомендация

### Required Secrets
- `TELEGRAM_BOT_TOKEN` — токен бота от @BotFather
- `OPENAI_API_KEY` — ключ OpenAI API

### Running
Workflow: `Telegram Mental Health Bot`
Command: `python bot/mental_health_bot.py`

## Key Commands

- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- `pnpm --filter @workspace/api-server run dev` — run API server locally

See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details.
