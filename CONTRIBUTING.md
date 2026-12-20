# Contributing to GENIXX

Thanks for your interest in improving GENIXX. This bot can move real money, so changes are reviewed with care.

## Ground rules

- **Never commit secrets.** No private keys, Telegram tokens, database URLs, GitHub tokens or wallet addresses in code, issues, PRs or screenshots. Keep them in `.env` (git-ignored).
- **Test in demo mode.** Any change to discovery, filters, sizing or exits must be exercised with Demo ON and the real sniper OFF before it is proposed.
- **Do not post trading results as claims.** Describe what a change does, not how much it earned.

## Development setup

```bash
git clone https://github.com/The-Geek-dev/GENIXX.git
cd GENIXX
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in your own values; use a throwaway wallet and a local/dev Postgres
python bot.py
```

Use a separate Telegram bot token and database for development so you never touch a live instance.

## Workflow

1. Fork the repository and create a branch from `main`, e.g. `fix/stop-loss-rounding` or `feat/new-filter`.
2. Keep changes focused. One fix or feature per pull request.
3. Before you push, at minimum run:
   ```bash
   python3 -m py_compile bot.py agent_link.py
   ```
   `agent_link.py` is free of `bot.py` globals, so its rule functions can be unit-tested on their own; tests for it are welcome.
4. If you add a setting, give it a default in `state["settings"]`, a button and input handler, and document it in the README settings table.
5. If you add an environment variable, add it to `.env.example` and the README configuration table.
6. If you change which settings the monitoring agent may touch, update `AGENT_BOUNDS` in `agent_link.py` and explain the bounds in the PR.
7. Bump `BOT_VERSION` in `bot.py` for behaviour changes.
8. Open a pull request using the template and describe how you tested it in demo mode.

## Reporting bugs and requesting features

Use the issue templates under **Issues → New issue**. Include the bot version, what you expected, what happened, and relevant log lines with any keys, addresses and IDs removed.

## Code style

- Python 3.10+, async throughout (`asyncio`, `aiohttp`, `asyncpg`).
- Match the existing style in the file you are editing.
- Log errors through `log_error(...)` rather than swallowing them silently.
