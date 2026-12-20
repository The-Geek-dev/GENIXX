# GENIXX

**A self-hosted Telegram bot that finds new Solana memecoins, filters them for risk, and trades them automatically, with a built-in demo (paper-trading) mode.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![python-telegram-bot](https://img.shields.io/badge/python--telegram--bot-20%2B-26A5E4?logo=telegram&logoColor=white)
![Solana](https://img.shields.io/badge/Solana-mainnet-9945FF?logo=solana&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-asyncpg-4169E1?logo=postgresql&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)
![Railway](https://img.shields.io/badge/Deploy-Railway-0B0D0E?logo=railway&logoColor=white)

> [!WARNING]
> **Read this before you run the bot.**
> - Trading memecoins is **extremely high risk**. Most new tokens lose most or all of their value, and many are scams (rug pulls, honeypots, liquidity pulls).
> - **This bot can and will lose money.** Filters, RugCheck scores and the ML score reduce some risks; they do not remove them. Slippage, failed transactions, stale prices and API outages can all turn a planned exit into a larger loss.
> - **Start in demo mode.** Run it with Demo ON and real sniping OFF until you understand how every setting behaves. Only then fund a wallet with an amount you can afford to lose entirely.
> - **Never commit your `PRIVATE_KEY`** (or any `.env` file) to Git. Use a dedicated hot wallet for the bot, never your main wallet. Anyone with the key controls the funds.
> - **This is not financial advice.** The code is shared for learning and personal use, with no warranty of any kind. You are solely responsible for any trades it makes.

---

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Tech stack](#tech-stack)
- [How it works](#how-it-works)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Telegram menu](#telegram-menu)
  - [Settings reference](#settings-reference)
  - [Monitoring agent (optional)](#monitoring-agent-optional)
- [Project structure](#project-structure)
- [Deployment](#deployment)
- [Known limitations](#known-limitations)
- [Contributing](#contributing)
- [License](#license)
- [Author](#author)

---

## Overview

GENIXX is a single-process Python bot that you control entirely from a private Telegram chat. It:

1. **Discovers** newly listed or trending Solana tokens from DexScreener (and, optionally, from Raydium pool-creation logs over a Helius WebSocket).
2. **Evaluates** each token against configurable filters: liquidity, token age, 5-minute volume, short-term price action, buy/sell pressure, a RugCheck risk score, and a score from a small machine-learning model trained on the bot's own past trades.
3. **Buys** tokens that pass (with USDC, routed through Jupiter), either as real on-chain swaps or as simulated demo positions.
4. **Manages exits** automatically: stop loss, breakeven stop, take-profit, tiered trailing stops, partial profit-taking, dump detection and a maximum hold time.
5. **Persists everything** (settings, open positions, trade history, ML training data) in PostgreSQL, so a restart or redeploy picks up exactly where it left off.

Only one Telegram user, set by `AUTHORIZED_USER_ID`, can use the bot. Everyone else gets "Unauthorized."

## Features

- **Inline-button dashboard** — everything is driven from buttons after `/start`; no long command list to remember.
- **Demo mode** — paper-trades with a simulated position size so you can test settings without risking funds. Demo and real P&L are tracked separately.
- **Auto-sniper** — continuous discovery and evaluation loop, with a 3-minute re-evaluation cooldown per token and a permanent "already traded" list so it never re-buys the same mint.
- **Manual trading** — buy any token by sending its mint address and symbol (with a confirmation step), and sell open positions from a list.
- **Entry filters** — minimum liquidity, minimum and maximum token age, 5m volume as a share of liquidity, 5m/1h price-change guards (separate thresholds for young and older tokens), anti-chase caps on recent pumps, pump-exhaustion and momentum-product guards, minimum buy/sell ratio, RugCheck risk score and an ML score threshold.
- **RugCheck handling** — by default, tokens are skipped when RugCheck could not actually run; an automatic bypass can switch that requirement off while RugCheck is rate-limited and back on when it recovers, with notifications.
- **ML scoring** — a scikit-learn `RandomForestClassifier` over 18 market features (liquidity, volume, price changes, transaction counts, market cap, age, buy-size ratio, hour of day). It trains itself once there are at least 10 closed trades with both wins and losses, and retrains as new outcomes arrive. Optional conviction sizing scales trade size by score.
- **Exit engine** — stop loss, breakeven stop after a chosen multiple, early profit-take, take-profit, tiered trailing stops at 5x/10x/20x/50x, partial sells at 5x/10x/20x, a fast pre-take-profit trailing stop, multi-signal dump detection (sell-pressure flip, volume exhaustion, momentum drop and more), a stagnation exit and a maximum hold time.
- **House money mode** — after take-profit, sells enough to recover the original stake and lets the rest ride.
- **Risk controls** — maximum open demo and real positions, a daily loss limit that pauses the sniper for a set number of hours, and a price-spike sanity check that confirms suspicious price jumps against a fresh DexScreener read before acting on them.
- **Health and watchdog alerts** — API success rates, circuit-breaker status, recent errors, and Telegram alerts for things like a stalled position monitor, restart loops, losing streaks, long idle periods and RugCheck outages.
- **Optional monitoring-agent link** — uploads trade snapshots to a private GitHub repository and reads back setting suggestions, which are bounded, rate-limited and (in real mode) always require your approval. See [Monitoring agent](#monitoring-agent-optional).

## Tech stack

| Area | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Telegram | [python-telegram-bot](https://python-telegram-bot.org/) v20+ (async, inline keyboards, `ConversationHandler`) |
| Blockchain | [solana-py](https://github.com/michaelhly/solana-py) `0.34.3`, [solders](https://github.com/kevinheavey/solders) `0.21.0`, `base58` |
| Swaps and prices | Jupiter quote/swap API, Jupiter price API, DexScreener, GeckoTerminal |
| Token safety | RugCheck API |
| Database | PostgreSQL via `asyncpg` |
| HTTP | `aiohttp` |
| ML | scikit-learn (`RandomForestClassifier`, `StandardScaler`), NumPy |
| Config | `python-dotenv` |
| Hosting | Railway (Nixpacks builder) |

## How it works

```
                    ┌──────────────────────────────┐
  Telegram  ◀──────▶│  bot.py (single async app)   │
  (you)             │                              │
                    │  auto_sniper_loop ───────────┼──▶ DexScreener (discovery, pair data)
                    │    └─ evaluate_new_token ────┼──▶ RugCheck (risk score)
                    │         └─ ML score          │
                    │  execute_buy / execute_sell ─┼──▶ Jupiter quote + swap ──▶ Solana RPC
                    │  monitor_positions (0.5 s) ──┼──▶ Jupiter / DexScreener / GeckoTerminal prices
                    │  watchdog_loop (60 s)        │
                    │  raydium_ws_sniper (opt-in) ─┼──▶ Helius WebSocket (Raydium pool logs)
                    │  export / suggestion loops ──┼──▶ private GitHub repo (optional)
                    └──────────────┬───────────────┘
                                   ▼
                              PostgreSQL
              (settings, positions, trades, ml_data, bot_state)
```

- On startup, `main()` validates the required environment variables, loads the wallet keypair, and starts Telegram long polling.
- `post_init` creates the database tables if they don't exist, restores all state, and launches the background loops.
- Real buys spend **USDC** from the bot wallet and real sells return **USDC**. The wallet also needs some **SOL** for network and priority fees.
- `agent_link.py` holds the watchdog rules, the GitHub data-exchange client and the safety bounds for agent suggestions. It has no dependency on `bot.py` globals.

## Prerequisites

- **Python 3.10 or newer** (the code uses `X | None` type syntax). No exact version is pinned in the repo.
- **PostgreSQL** database you can reach from where the bot runs (Railway's PostgreSQL plugin works out of the box).
- **A Telegram bot token** from [@BotFather](https://t.me/BotFather), and **your own numeric Telegram user ID**.
- **A dedicated Solana wallet** (public address and base58-encoded private key) holding some USDC for trades and SOL for fees. Demo mode needs no funds, but the wallet variables are still required for the bot to start, so use a fresh throwaway wallet.
- **A Solana RPC endpoint.** The public mainnet RPC is the default; a private RPC (for example Helius) is far more reliable for sending transactions.
- Optional: a Helius RPC URL (for the Raydium WebSocket sniper) and a GitHub fine-grained token plus a private repository (for the monitoring agent).

## Installation

```bash
# 1. Clone
git clone https://github.com/The-Geek-dev/GENIXX.git
cd GENIXX

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
# Only if you plan to enable the Raydium WebSocket sniper:
pip install websockets

# 4. Configure
cp .env.example .env
# then edit .env and fill in your own values (never commit this file)

# 5. Run
python bot.py
```

When the bot starts it sends you a "Bot restarted" message. Open your chat with the bot and send `/start`.

## Configuration

All configuration comes from environment variables (loaded from `.env` locally via `python-dotenv`). See [`.env.example`](.env.example).

| Variable | Required | What it does | Default |
| --- | --- | --- | --- |
| `TELEGRAM_TOKEN` | Yes | Bot token from @BotFather. | — |
| `AUTHORIZED_USER_ID` | Yes | Numeric Telegram user ID of the only person allowed to use the bot. Also where alerts are sent. | — |
| `WALLET_ADDRESS` | Yes | Public address of the bot's Solana wallet. | — |
| `PRIVATE_KEY` | Yes | Base58-encoded private key of that wallet, used to sign swaps. **Keep secret.** | — |
| `DATABASE_URL` | Yes | PostgreSQL connection string. | — |
| `RPC_URL` | No | Solana JSON-RPC endpoint for balances and sending transactions. | Public mainnet-beta RPC |
| `DB_SSL` | No | Set to `true` to force SSL for the database connection (for external Postgres hosts). Leave off for Railway's internal URL. | `false` |
| `RUGCHECK_SCORE_MIN` | No | Fallback RugCheck risk-score limit, used only if the setting is missing from the database. | `500` |
| `HELIUS_RPC` | No | Helius RPC URL; used only by the Raydium WebSocket sniper. | empty |
| `ENABLE_RAYDIUM_WS_SNIPER` | No | Set to `true` (with `HELIUS_RPC`) to subscribe to Raydium pool-creation logs. Uses a lot of Helius credits. | `false` |
| `GITHUB_TOKEN` | No | Fine-grained GitHub token with Contents read/write on the data repo. Enables the monitoring-agent link. | empty |
| `GITHUB_DATA_REPO` | No | `owner/repo` of a **private** repository for trade snapshots and agent suggestions. | empty |

If any required variable is missing, the bot exits on startup with a list of what's missing.

Trading settings (take profit, filters, position limits and so on) are **not** environment variables. You change them from the Telegram Settings menu, and they are saved in the database.

## Usage

### Telegram menu

Send `/start` (the only slash command) to open the dashboard. It shows real, daily and demo P&L, win/loss count, sniper and demo status, ML model status, and the active core settings. The buttons:

| Button | What it does |
| --- | --- |
| 💰 Positions | Lists open real positions with live multiple and P&L. |
| 📊 P&L | Real and demo profit and loss summary. |
| 🛒 Buy Token | Asks for a mint address and a symbol, shows the current price, amount and estimated fees, and waits for you to confirm. In demo mode the buy is simulated. |
| 💸 Sell Token | Lists open real positions; pick one and confirm to sell it. |
| 🟢/🔴 Sniper ON/OFF | Turns real-money auto-sniping on or off. |
| 📝 Demo ON/OFF | Turns demo (paper-trading) mode on or off. While demo mode is on, auto-buys are simulated. |
| 📝 Demo Trades | Demo status (open demo positions with Close and "TP Now" buttons), demo history, and a demo on/off toggle. |
| 🧠 ML Stats | Training sample count, win/loss split and model status (with precision/recall once trained). |
| ⚙️ Settings | Opens the settings menu (below). |
| 🏥 Health | API success rates (price, quote, swap, confirmation), circuit-breaker state and recent errors. |
| 📜 History | Recent closed trades. |
| 📈 P&L Breakdown | Real and demo P&L for the last 1h, 3h, 6h, 8h and 24h. |
| 💼 My Wallet | SOL, USDC and token balances of the bot wallet. |

To change a numeric setting, tap its button, then send the new value as a normal message. The bot validates it and returns you to the menu.

**Suggested first run:** leave **Sniper OFF**, turn **Demo ON**, and watch the demo positions and alerts for a while before you consider real trading.

### Settings reference

The values below are the code defaults for a fresh database. Once you change a setting, your value is stored in PostgreSQL and survives restarts.

**Settings menu**

| Button | Setting | Default | Meaning |
| --- | --- | --- | --- |
| 🎯 Take Profit | `take_profit` | `3.0`x | Multiple at which take-profit logic starts. |
| 📉 Trailing | `trailing_stop` | `15`% | Base trailing stop after take-profit. |
| 🛑 Stop Loss | `stop_loss` | `0.5`x | Exit when price falls to this multiple of entry. |
| 💵 Amount | `trade_amount` | `$10` | USDC spent per real trade. (Demo size `demo_trade_amount` defaults to `$100`.) |
| ⚡ Entry / Exit Slip | `entry_slippage_bps` / `exit_slippage_bps` | `100` / `200` bps | Jupiter slippage tolerance for buys and sells. |
| 🚀 Priority Fee | `priority_fee` | `20,000` micro-lamports | Priority fee sent with swaps. |
| 🧠 Min Score | `min_score` | `50%` | Minimum ML score to buy. Until the model is trained every token scores 50%. |
| 💧 Min Liq | `min_liquidity` | `$50,000` | Minimum pool liquidity. |
| 🛡️ Max Rug | `min_rugcheck` | `500` | Highest RugCheck risk score allowed (higher means riskier). |
| ⏱ Min Age / 🔝 Max Age | `min_token_age_sec` / `max_token_age_sec` | `120` s / `120` min | Token age window. `0` max age disables the upper limit. |
| 📊 Vol5m≥ | `min_vol5m_pct` | `10`% | 5-minute volume as a percentage of liquidity. |
| ⏳ 5m Age Split, 🟢 Young 5m≥, 🔵 Old 5m≥ | `price5m_*` | `60` min, `-5%`, `+1%` | Minimum 5m price change, with a looser rule for younger tokens. |
| 📉 1h Dump Guard Age, 📉 1h Min% | `price1h_*` | `30` min, `0%` | Rejects older tokens whose 1h trend is below the minimum. |
| 🚀 Max 1h Pump, 🏃 Max 5m Pump | `price1h_max_pct`, `price5m_max_pct` | `500%`, `30%` | Skip tokens that have already pumped too far (`0` = off). |
| 😮 Exhaustion Ratio | `pump_exhaustion_ratio` | `0.05` | Reject if 5m change is below this fraction of the 1h change. |
| 🔥 Max Momentum | `max_momentum_product` | `10000` | Cap on 5m% × 1h% to avoid late entries. |
| 📊 Entry B/S Ratio | `min_entry_bs_ratio` | `1.2` | Minimum 5m buys-to-sells ratio. |
| 📂 Max Demo / Max Real | `max_demo_positions` / `max_real_positions` | `5` / `3` | Open-position limits. |
| 🏠 House Money | `house_money_mode` | ON | Recover the initial stake after take-profit. |
| 🧠 ML Real Only | `ml_real_only` | OFF | Train the ML model on real trades only (ignore demo outcomes). |
| ⚖️ Breakeven | `breakeven_mult` | `2.0`x | After this multiple, the stop moves to entry. |
| 🚨 Daily Loss | `daily_loss_limit_pct` | `20`% | Daily loss (as a % of trade amount × max real positions) that pauses the sniper for 4 hours. |
| 📐 Conviction Sizing | `conviction_sizing` | ON | Scale trade size by ML score once the model is trained. |
| 🤖 Agent | `agent_mode` | `AUTO` | Cycles AUTO → SUGGEST → OFF for monitoring-agent suggestions. |

**🚨 Dump Detection Settings**: pre-take-profit trailing stop (`3%` from peak, active from `1.1x`), number of dump signals needed to exit (`2`), momentum exit (`1.5%`), volume exhaustion (`50%`), sell-ratio flip (`1.2x`), stagnation exit (`2%` over `60` s, after take-profit) and max hold time (`120` min).

**📐 Tiered Trail Settings**: trailing stop once peak reaches 5x / 10x / 20x / 50x (`4%` / `3%` / `2%` / `1.5%`), an early partial sell (`30%` at `1.5x`; set `0` to disable), and partial sells of `25%` at each of 5x, 10x and 20x.

### Monitoring agent (optional)

If `GITHUB_TOKEN` and `GITHUB_DATA_REPO` are set, the bot:

- uploads a JSON snapshot of recent trades, settings, open positions and counters to `snapshots/YYYY/MM/DD/` in that repository every 30 minutes;
- checks `control/suggestions.json` every 5 minutes for setting changes proposed by an external review agent, and writes its answer to `control/responses/<id>.json`.

Suggestions are checked by `agent_link.validate_changes`: only a fixed list of settings may change, each within hard minimum/maximum bounds and a maximum step size, with at most 3 changes per suggestion. In **AUTO** mode changes are applied automatically only while real auto-sniping is off, and no more than once every 11 hours; otherwise you get Approve / Reject buttons, and applied changes come with an Undo button. **Use a private repository** — snapshots contain your trading history.

The watchdog alerts run whether or not the GitHub link is configured.

## Project structure

```
GENIXX/
├── bot.py              # The bot: config, state, DB, discovery, filters, ML, trading, exits, Telegram UI
├── agent_link.py       # Watchdog rules, GitHub data exchange, bounds for agent suggestions
├── requirements.txt    # Python dependencies
├── railway.toml        # Railway build/deploy config
├── procfile            # Process declaration: worker: python bot.py
├── .env.example        # Template for environment variables (copy to .env)
├── .gitignore
├── CONTRIBUTING.md
└── .github/
    ├── ISSUE_TEMPLATE/
    │   ├── bug_report.md
    │   └── feature_request.md
    └── PULL_REQUEST_TEMPLATE.md
```

At runtime the bot also writes rotating log files (`bot.log`, `bot_errors.log`) to the working directory; they are git-ignored.

## Deployment

The repository is set up for [Railway](https://railway.app/):

- `railway.toml` uses the **Nixpacks** builder, starts the bot with `python bot.py`, and restarts it on any exit (up to 10 retries).
- Add a **PostgreSQL** service to the project and set `DATABASE_URL` from it (Railway's internal URL does not need `DB_SSL`).
- Add the other environment variables from the [Configuration](#configuration) table in the service's Variables tab. Never put them in the repository.
- Run a **single instance**. The bot uses Telegram long polling and in-memory state; two copies would conflict and could double-trade.

The `procfile` (`worker: python bot.py`) describes the same process for Procfile-based hosts.

Any other host that can run a long-lived Python process with access to PostgreSQL will also work.

## Known limitations

- **High risk by design.** See the warning at the top. No filter combination makes memecoin trading safe.
- **Single user, single instance.** One authorized Telegram user; running more than one copy is not supported.
- **Depends on third-party APIs.** DexScreener, Jupiter, GeckoTerminal and RugCheck can rate-limit, change or go down. The bot has retries and circuit breakers, but outages can delay exits.
- **Fee figures are estimates.** `calc_fees` uses a fixed SOL price for priority and network fees, so reported fees and demo P&L are approximate.
- **Demo mode is a simulation.** Demo fills use quoted prices with no real slippage or failed transactions, so real results will differ.
- **ML model starts untrained.** It needs at least 10 closed trades with both wins and losses before it scores anything other than 50%, and a small sample can overfit.
- **`websockets` is not in `requirements.txt`.** Install it yourself if you enable the Raydium WebSocket sniper.
- **No automated tests or CI** are included yet.
- **Large single file.** Most logic lives in `bot.py`; contributions that split it into modules are welcome.

## Contributing

Contributions, bug reports and ideas are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first, and use the issue and pull-request templates. Never include keys, wallet addresses or `.env` contents in an issue or PR.

## License

No license has been chosen yet. Until one is added, all rights are reserved by the author.

## Author

**Austine Okoye**

- GitHub: [@The-Geek-dev](https://github.com/The-Geek-dev)
- LinkedIn: [austine-okoye](https://linkedin.com/in/austine-okoye/)
- Portfolio: [austine-okoye.vercel.app](https://austine-okoye.vercel.app)
- Fiverr: [austine_okoye](https://www.fiverr.com/austine_okoye)
