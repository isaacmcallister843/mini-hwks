# PROJECT CONTEXT (read first, do not edit)

> **READ-ONLY STANDING CONTEXT.** Every design (Fable) and implementation (Opus) thread must read this file before starting and keep it in mind throughout. **Do not edit, move or rewrite it.** If you find something here that is wrong or out of date, say so in your report and let the coordinator / Isaac update it.
>
> Written 2026-12-14; revised the same day after Isaac's account and capital clarifications. IBKR facts were checked on official IBKR pages on that date (sources inline). Items marked **[UNCONFIRMED]** could not be verified on an official page and must not be relied on without checking.

---

## 1. The one requirement that overrides everything

In Isaac's words, paraphrased: **the strategy must be ROBUST and make consistent (even small) profit WITHOUT needing rapid information or HFT-style thin margins on many trades.** Anything that only works with sub-second reaction, or on a tiny edge per trade repeated many times, will be wiped out by frictions (spread, fees, latency, queue position). We knew this at the start; round 1 confirmed it.

Practical tests every proposed strategy should pass before it is built:

1. **Latency test:** does the edge survive if every signal is acted on 0.5 to 2 seconds late? (Our realistic latency is 0.1 to 0.5 s, plus the API's ~4 Hz snapshot data, see section 3.)
2. **Cost test:** is the expected gross edge per trade at least ~3x the all-in round-trip cost (section 4), so one bad estimate of costs does not flip the sign?
3. **Exit test:** is P&L scored with an explicit, realistic exit (cross the spread or a passive exit with a fill model), never only a mid-price markout?
4. **Robustness test:** does it hold across several months / regimes, not one month?
5. **Executable test:** can it be placed through the IBKR API with order types listed in section 3, on US products (not Canadian-listed ones)?
6. **Account test:** does it work with **no leverage and no options** (Isaac's preference), at a capital of **a few thousand USD**, after the per-order commission minimum (section 4)? State which account type it needs (cash or unleveraged margin, section 5) and check it against that account's settlement or day-trading rules.

Horizons from seconds to weeks are all open, as long as the strategy is feasible on IBKR and passes the tests above. Sections 4 and 5 are constraints to account for, not a mandate for any particular holding period.

## 2. Who, where, with what

| Item | Fact |
|---|---|
| Trader | Retail, one person (Isaac), Vancouver, BC, Canada. US citizen, no US address. |
| Background | Strong math, weak finance. Reports must define finance terms plainly, be visual (plots), and report results honestly, including negative ones. |
| Broker | Interactive Brokers, expected via **IB Canada** (Canadian resident). See section 3. |
| Instruments & leverage | Isaac's stated preference (2026-12-14): **no leverage, no options**; "just buying and selling" US stocks/ETFs. |
| Account type | **Open question:** cash account vs margin account used without leverage. Each has different trade-frequency limits (section 5). |
| Capital | **A few thousand USD** live. Start on the **paper account**; go live only with a strategy that works on paper. |
| Machine | Windows on ARM laptop. Everything runs **locally**. No cloud data shipping. |
| Python envs | `.venv-arm` for analysis (native). `.venv-x64` for the `databento` package only (no win_arm64 wheel). |
| Repo | `C:\Users\isaac\Desktop\mini-hwks`, package `src/minihawks`, experiments in `experiments/`, docs in `docs/`. |
| Data | Databento. Key in env var `DATABENTO_API_KEY`: **never print, log or commit it.** Budget **$35 total for the 5 upcoming rounds** (about $7/round). Reuse data already on disk in `data/` first. Log every spend in `data/spend_ledger.csv`. |
| Latency | Realistic 0.1 to 0.5 s order round trip from a home connection. No colocation, no direct market access. |

## 3. Interactive Brokers: what we can and cannot do

### 3.1 Account
* IB Canada (IBC) serves Canadian residents and is a CIRO member. A US citizen is a "US person" for tax and must file a **W-9** with an SSN ([IBKR tax page](https://interactivebrokers.ca/en/support/tax-us-initial.php)).
* IBKR says a *permanent US resident* must use IB LLC instead of IB Canada ([FAQ](https://www.interactivebrokers.com/support/faq/content/keep-ib-canada-account-if-38467212)). That is about residence, not citizenship. **[UNCONFIRMED]** that IB Canada opens accounts for US citizens resident in Canada; it very likely does, but Isaac should confirm with IBC (1-877-745-4222) before anything depends on it.
* IBKR Lite is described for US retail accounts only; assume **IBKR Pro pricing** (below).
* **Account minimum: USD 0** to open an individual account at IB Canada, no inactivity fee ([IBC required minimums](https://www.interactivebrokers.ca/en/accounts/required-minimums.php)). A margin account needs **CAD 2,500** for opening orders that use margin ([FAQ](https://www.interactivebrokers.com/support/faq/content/account-minimum-placing-trades-interactive-711833537); the older [IBC margin page](https://www.interactivebrokers.ca/html/retailAccount/stockMarginReq.html) says CAD 2,000).
* **Real-time market data subscriptions need USD 500 equity** in the account (section 3.4), plus the subscription fee. A few thousand USD clears both.
* Trading permissions available to Canadian clients include US stocks, US futures, US index options and currency conversion ([IBC permissions](https://www.interactivebrokers.ca/en/accounts/trading-and-market-data.php)).

### 3.2 The CIRO API restriction (hard constraint)
* IB Canada **does not allow API / automated orders on products traded on a Canadian exchange or marketplace**, including via third-party tools (TradingView, NinjaTrader). Rule: CIRO (ex-IIROC) Dealer Member Rule 3200 A.1(b)(i) ([TWS API docs](https://www.interactivebrokers.com/docs/tws-api/doc/notes-limitations/limitations/canadian-residents-restricted-from-programmatically-trading-canadian-products), [FAQ](https://www.interactivebrokers.com/support/faq/content/use-api-canada-73525898)).
* So: **TSX / TSXV / Canadian venues are out.** US-listed stocks and ETFs are the target. The wording limits the ban to Canadian-listed products, but no IBKR page explicitly says "US products via API are allowed" **[UNCONFIRMED, but strongly implied]**. Inter-listed names (e.g. a stock on both TSX and NYSE): trade only the US listing.

### 3.3 API options (all need a program running on the laptop)
| Option | What runs locally | Login |
|---|---|---|
| TWS API via **IB Gateway** (recommended) or TWS | IB Gateway (Java desktop app, ~40% lighter than TWS); our Python connects to it over a local socket. No headless mode. | Manual login. Designed to restart daily (auto-restart option). **Credentials must be re-entered weekly** after the weekend reset ([IB Gateway](https://www.interactivebrokers.com/docs/tws-api/doc/architecture/the-trader-workstation/the-ib-gateway), [reauth](https://www.interactivebrokers.com/docs/tws-api/doc/tws-settings/daily-weekly-reauthentication.md)). |
| Client Portal / Web API | Client Portal Gateway on localhost | Re-authenticate at least once a day after midnight; IBKR provides **no way to automate login** ([CPGW FAQ](https://www.interactivebrokers.com/docs/web-api/web-api-v-1-0-documentation/client-portal-gateway/client-portal-gateway-faq)). |
| FIX | Institutional; not realistic for us. | |

Implication: a human logs in at least weekly; the system must survive restarts and gaps. IB Gateway on Windows ARM (x64 emulation) and the pure-Python `ibapi` client in `.venv-arm` **[UNCONFIRMED, test early]**.

### 3.4 Live market data via API
* **Top of book (`reqMktData`) is not tick-by-tick**: "aggregate snapshots taken several times per second" ([docs](https://www.interactivebrokers.com/docs/tws-api/doc/market-data-live/top-of-book-l-1/introduction)). The commonly quoted figure is ~250 ms for stocks **[UNCONFIRMED number]**. Our Databento backtests see every event; live we will not.
* **Tick-by-tick** (`BidAsk`, `Last`, `AllLast`, `MidPoint`): at most **5% of market data lines** at once, i.e. **5 instruments** with the default 100 lines; one request per instrument per 15 s ([docs](https://www.interactivebrokers.com/docs/tws-api/doc/market-data-live/tick-by-tick-data/introduction)).
* **Market data lines:** 100 by default (later the max of commissions/8, equity x 100/$1M, or 100). **Depth (Level 2): 1 symbol per 100 lines, min 3** → **3 depth symbols** for us. Quote Booster $30/month per +100 lines ([pricing](https://www.interactivebrokers.com/en/pricing/market-data-pricing.php)).
* **Costs (non-professional, USD/month):** need **$500 equity** to subscribe. US Securities Snapshot & Futures Value Bundle $10 (waived at $30/month commissions); US Equity & Options Add-On Streaming $4.50; Nasdaq TotalView $16.50; NYSE OpenBook $25; Cboe One L1 $1; CME real-time L1 $1.55, L2 $12.10 (as listed on the page). Free non-consolidated streaming from Cboe One + IEX. Snapshots $0.01 each (US stocks).
* **Paper account:** shares the live user's data subscriptions only if run on the same machine; otherwise delayed data ([FAQ](https://www.interactivebrokers.com/support/faq/content/market-data-considerations-paper-trading-1136176599)).

### 3.5 Pacing and order limits
* API messages: **(market data lines / 2) per second = 50/s** by default; violations are queued, or in rejection mode three violations disconnect the session ([pacing](https://www.interactivebrokers.com/docs/tws-api/doc/pacing-limitations/introduction), [behavior](https://www.interactivebrokers.com/docs/tws-api/doc/pacing-limitations/pacing-behavior)).
* **Order Efficiency Ratio (OER):** IBKR-wide limit on orders submitted/modified/cancelled vs executed; hits accounts sending "thousands of orders without regular execution" ([OER](https://www.interactivebrokers.com/docs/general/order-types/notes-limitations/order-efficiency-ratio)). The exact threshold (often cited as 20:1) is **[UNCONFIRMED]**. Strategies that constantly re-quote are at risk.
* Historical data pacing (often cited as ~60 requests / 10 min) **[UNCONFIRMED]**; use Databento for research data anyway.

### 3.6 Order types and routing
From the [order types page](https://interactivebrokers.com/en/index.php?f=593): limit, market, stop, MOC/LOC; **Midprice** (US, SMART); **Pegged to Midpoint** (directed / IBKR ATS); **Relative / Pegged to Primary**; **Snap to Midpoint**; **Adaptive** algo (stocks and futures); **TWAP**, **VWAP** (IB algos); Accumulate/Distribute (TWS only, so not via API). API support for each algo should be checked in the TWS API docs before a design depends on it **[UNCONFIRMED per type]**.
* **SMART** routing: IBKR picks the venue. **Direct routing**: we pick the venue and pay/receive that venue's fees/rebates.
* Paper trading does not support Passive Relative, Pegged to Market, Auction, or Market-with-Protection on CME; fills are simulated from top of book only ([FAQ](https://www.interactivebrokers.com/support/faq/content/limitations-paper-trading-account-35807733)). **Paper fills are optimistic for passive orders.**

## 4. Costs (IBKR Pro, from IBC pages, 2026-12-14)

**US stocks** ([commissions](https://www.interactivebrokers.ca/en/index.php?f=49637)):
| | Tiered (≤300k sh/month) | Fixed |
|---|---|---|
| Per share | $0.0035 | $0.005 |
| Min / max per order | $0.35 / 1% of value | $1.00 / 1% of value |
| Clearing | +$0.0002/sh | included |
| Exchange fees / rebates | passed through (venue-specific; taking liquidity is typically ~$0.003/sh, adding may earn a rebate **[UNCONFIRMED amounts]**) | included |
| Regulatory | SEC $0.0000206 x sale value; FINRA CAT $0.000003/sh; FINRA TAF $0 (fee holiday Oct 1 to Dec 31, 2026); small NYSE/FINRA pass-throughs on commission | same SEC/TAF on sales |

Rule of thumb used in round 1: commission 0.35 ¢ + clearing 0.02 ¢ ∓ venue fee/rebate per share. The **bid-ask spread is usually the biggest cost**, not commission.

**Order size and the $0.35 minimum.** Tiered commission is the larger of $0.0035/share and $0.35/order, so any order under 100 shares pays $0.35. Commission alone, one side: a $500 order costs 7 bp, $2,000 costs ~1.75 bp, $5,000 costs ~0.7 bp (or less if it is over 100 shares of a cheap stock). A round trip doubles it, and the spread comes on top. At a few thousand USD, cost per trade in bp is fixed by order size, so the number of trades a strategy needs is the lever: compute **(trades per year) x (round-trip cost in bp)** and compare it with the expected gross return. Fixed pricing ($1.00 minimum) is worse at this size; assume Tiered.

**Fractional shares:** US stocks/ETFs can be bought in fractions from USD 1, with market and limit orders only ([IBC fractional](https://interactivebrokers.ca/en/index.php?f=45718)). API support and how the per-order minimum applies are **[UNCONFIRMED]**.

**CME micro futures** (MES: ~$1.23 per round trip incl. exchange fees, [futures](https://interactivebrokers.ca/en/pricing/commissions-futures.php), [CME fees](https://interactivebrokers.ca/en/accounts/fees/CME.php)): cheap per dollar of exposure, but they need a margin account and one contract controls 5 x the S&P 500 index (roughly $30k+ notional), which is leverage at a capital of a few thousand USD. **Out of scope under the no-leverage preference**; recorded so nobody re-researches it.

**Currency (CAD/USD)** ([FX](https://www.interactivebrokers.com/en/pricing/commissions-spot-currencies.php?re=amer)): spot conversion 0.20 bp of value, **minimum $2 per conversion**; automatic conversion adds ~0.03% to the rate. Convert once in bulk and hold USD; never convert per trade.

**Short selling** ([short sale cost](https://interactivebrokers.com/en/pricing/short-sale-cost.php)): only possible in a margin account. Daily borrow fee minus interest on proceeds; hard-to-borrow names can be expensive or unavailable; accounts under $100k NAV earn proportionally less interest on proceeds. Thin, small names are the likeliest to be hard to borrow. Whether shorting counts as "leverage" under Isaac's preference is his call; designs that need it should say so explicitly. In a cash account, downside exposure is only possible through inverse ETFs **[permissions UNCONFIRMED]**.

## 5. Account type: an open question (settlement vs day-trading rules)

Isaac has not yet chosen between the two options below. Designs should state which one they need.

**Common fact:** US stocks settle **T+1** (one business day after the trade) since May 28, 2024 ([IBKR FAQ](https://www.interactivebrokers.com/support/faq/content/will-settlement-cycle-change-t-630983556)).

### Option A: cash account
* **Free riding rule:** "an investor must pay for the purchase of a security (meaning, the trade must settle) prior to selling that security" ([IBKR](https://www.interactivebrokers.com/support/faq/content/free-riding-rule-1163245617)). IBKR checks at end of day. Penalty: **90 days of "Cash Up Front"** (new positions only with fully settled cash) ([FAQ](https://www.interactivebrokers.com/support/faq/content/free-riding-violation-cash-account-699745149), [FAQ](https://www.interactivebrokers.com/support/faq/content/29079698)). Sale proceeds are unsettled until T+1, and the "Total Cash Value" shown overstates usable cash.
* Consequence: **same-day round trips (buy and sell the same stock the same day) are blocked** by IBKR's wording, and each dollar can be recycled at most about once per business day. Whether a same-day round trip paid with already-settled cash is tolerated is **[UNCONFIRMED]**. Intraday strategies would need capital split into sleeves that each trade once per settlement cycle.
* No shorting. No PDT rule (it applies to margin accounts).

### Option B: margin account, used without leverage
* Keep positions at or below account equity, so no money is borrowed. This removes the settlement limit (IBKR: upgrading to margin "allows trading with unsettled funds", [FAQ](https://www.interactivebrokers.com/support/faq/content/29079698)) and makes **intraday trading and shorting** possible.
* Minimum CAD 2,500 (CAD 2,000 on the older page), see 3.1.
* **Pattern Day Trader (PDT) rule** (classic version: 4+ day trades in 5 business days requires $25,000 equity; under that, day trading is blocked). Status for Isaac is unclear:
  * The [IBC margin page](https://www.interactivebrokers.ca/html/retailAccount/stockMarginReq.html) says PDT applies to US stocks at IB Canada.
  * An IBKR FAQ says non-US residents with IB Canada accounts **are not subject** to PDT once migrated to intraday margin standards ([FAQ](https://www.interactivebrokers.com/support/faq/content/28216926)).
  * FINRA **replaced PDT and the $25,000 minimum** with an intraday margin rule (equity must cover intraday exposure), effective **June 4, 2026**, with phase-in allowed to Oct 20, 2027 ([FINRA RN 26-10](https://www.finra.org/rules-guidance/notices/26-10)). How IBKR applies this to a US citizen at IB Canada is **[UNCONFIRMED; ask IBKR]**.
  * Until confirmed, a design that needs more than 3 day trades per 5 business days should flag that it depends on this answer.

## 6. What we have learned so far (don't repeat these)
* **D1 (passive quoting + Hawkes toxicity filter): failed**, about −1.1 ¢/share. Our quote loses the spread within ~0.1 s to faster quoters; the Hawkes filter had no predictive power. Fits themselves are stable.
* **Round 1** (report `experiments/ROUND1_REPORT.md`, branch `claude/project-thread-p54tc1`):
  * E1 quote depth / model-gated quoting in liquid mid-caps: **dead**.
  * E2 thin-name "ponds": positive mid markout (+7.2 ¢, t 5.4) on paper, but **died on exit costs and inventory** (−27.7 ¢ crossing exit; −$50/name-day with inventory).
  * E3 SPY end-of-day momentum + Hawkes gate: **dead** (faded since 2024; gate t = −1.57).
* **Across all studies, Hawkes state has not beaten simple activity measures** (time since last trade, event counts, volatility). Hawkes fits are stable but showed **no directional predictive power**. Do not assume Hawkes adds value; test it against a simple baseline every time.
* **Mid markouts mislead** in wide-spread names; always score with an explicit exit.
* What these results point to (a lesson, not a rule): edges that need speed or queue priority have lost every time. Edges that come from a **slower signal**, with a **larger expected edge per trade** in **liquid US stocks/ETFs with tight spreads**, executed with order types that don't need speed (midpoint pegs, MOC/LOC, patient limits), fit our constraints better. Any horizon from seconds to weeks is open if it passes section 1.

## 7. How Isaac wants work done
* Honest results; negative results reported plainly.
* Visual reports with plots; every finance term defined on first use.
* Separate the P&L components (spread capture, adverse move, fees, rebates) rather than one net number.
* Fable threads focus only on the current design task; general context lives here.
* Don't spend effort critiquing his original report.
