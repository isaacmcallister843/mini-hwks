# R6-C: closed-end fund discounts. Buy a fund when its discount is unusually wide, sell when it normalises

Slot: dark horse. Folder: `experiments/r6c_closed_end_discounts/`. Data cap
**$2.00**. My odds: about 55% that a usable history of fund values can be
had within the rules below, about 15% that the rule then passes its test:
about 8% overall.

## 1. The idea

A closed-end fund is a portfolio of bonds or stocks whose shares trade on
the exchange like any stock. Unlike an ETF, nobody can hand shares back to
the fund for their value, so the share price can sit below the value of
what the fund holds, sometimes far below, for months. Each evening the fund
publishes that value per share (the NAV). The gap is public. The claim in
the literature is that the gap comes back toward its usual level, so a
fund bought when its discount is unusually wide earns more than what it
holds.

This is the dark horse because it is the only idea in six rounds where the
account's size is the advantage and not the handicap. These funds trade a
few hundred thousand to a few million dollars a day. A fund manager with
$100 million cannot buy them without moving the price; an $800 order is
invisible. And the sellers are mostly individuals: people booking a tax
loss in December, or leaving a fund after a bad quarter, with no regard to
what its holdings are worth.

**Terms.** *NAV* (net asset value): the value of the fund's holdings per
share, published daily after the close. *Discount*: $d_t = P_t/NAV_t - 1$
with $P$ the closing share price; −0.08 means the shares cost 8% less than
what they hold. *Sponsor*: the firm that runs the fund (BlackRock, Nuveen,
PIMCO and so on). *Distribution*: the cash a fund pays out, usually
monthly. *Leverage*: most of these funds borrow about a third of their
assets, so their NAV moves more than the bonds they hold.

**Evidence.**
* Pontiff, "Closed-end fund premia and returns: implications for financial
  market equilibrium" (*Journal of Financial Economics* 37, 1995; from
  memory): discounts revert, and funds at a 20% discount earned about 6% a
  year more than funds at no discount.
* Patro, Piccotti and Wu, "Exploiting closed-end fund discounts: a
  systematic examination of alphas" (*Journal of Financial Research* 40,
  2017; abstract and secondary summaries read, not the full text): most
  funds show significant mean reversion; the speed is 8.6% a month (a
  half-life of 7.7 months); a long-short portfolio sorted on the discount
  earned about 1.5% in the next month by one summary.
* Starks, Yong and Zheng, "Tax-loss selling and the January effect:
  evidence from municipal bond closed-end funds" (*Journal of Finance* 61,
  2006; abstract read): these funds rise in January while their holdings
  do not, explained largely by tax-loss selling at the previous year-end.
  Brauer and Chang (*Review of Financial Studies* 3, 1990; abstract read)
  found the same in the share prices and not in the NAVs.
* A caution from one review of the 2017 paper: most individual investors
  cannot hold enough funds to capture the average reliably. That is this
  account. The rule below holds three.

**Size.** A half-life of 7.7 months is slow. A fund bought 5 points wider
than its own norm should give back a little under 1 point in two months from
reversion alone. The trade only works if unusually wide discounts snap
back faster than the average, which is what the development gate asks.
Against that: a round trip in a thin fund costs about 20 bp, and two
months of a leveraged bond fund's own ups and downs are about 4%.

**Why it may not work.**
* Discounts widen together in every sell-off (2008, 2013, late 2018, March
  2020, 2022), so three positions are close to one bet.
* The wide discount can be right: a distribution cut is coming, or the fund
  is about to issue shares.
* Survivorship: a source that lists only today's funds drops those that
  were merged or wound up. Wind-ups pay out at NAV, which favours buyers at
  a discount, so the bias should run against the rule, but that is an
  argument, not a measurement.
* Holding periods of up to 12 weeks are longer than the brief's "seconds to
  weeks".

## 2. Stage C0: the data (binding; this is where the experiment most likely stops)

Needed: for each fund, every trading day, the closing share price, the NAV
and the distributions, back to 2012 at least and ideally to 2005.

I probed two sponsors while designing (2026-12-14): BlackRock's fund pages
give today's NAV and a distribution history but no NAV history; Nuveen's
site returned a "request blocked" page to a plain client.

**Ladder. Stop at the first rung that meets the gate.**

1. **Sponsors' own sites** (official). Spend at most 60 minutes and probe
   at most 10 sponsors, for example First Trust, Eaton Vance, PIMCO,
   abrdn, Gabelli, Cohen & Steers, Calamos, Franklin Templeton, Invesco,
   Guggenheim. Accept a sponsor only if a documented download or a table in
   the page source gives daily NAV and price history to a plain HTTP
   client. No logins, no captchas, no script-driven browser, no hidden
   endpoints guessed by trial.
2. **CEFConnect** (`cefconnect.com`: a public site run by Nuveen with
   Morningstar data; its terms speak of personal, non-commercial use).
   **Only if Isaac has said yes in the project.** Then: its documented
   pricing-history view per fund, one request per fund, at least 2 seconds
   apart, at most 150 funds, cached to disk, a generic client name. If it
   returns a blocked page, stop.
3. Nothing else. Not Yahoo, not a data vendor's trial, not a scraper
   service.

**Gate C0, all required:** at least 30 funds with at least 8 years of daily
price and NAV ending in 2026; at least two classes among municipal bond,
taxable bond and equity; for 10 sample funds the source's closing price
equals the official close (`EQUS.SUMMARY` `ohlcv-1d`, 2024-07-02 on; buy
it, cap $0.30) within 0.1% on at least 98% of days; and the source's NAV
for one fund on one recent date equals the figure on that fund's own page.
Otherwise **STOP**, and write two paragraphs: what was tried, with URLs and
what each returned; and what Isaac would have to allow or buy for this
experiment to run. That stop is a finding for the final report.

Universe after C0: funds with at least 3 years of history at the time of
entry, a share price of at least $3, and a median daily dollar volume of
at least $300,000 over the previous 60 days (volume from the source; if it
has none, from Databento `XNAS.ITCH` `ohlcv-1d` for the test years, cap
$0.50, and no volume filter in development, said so).

## 3. Definitions

* Discount $d_{i,t} = P_{i,t}/NAV_{i,t} - 1$.
* Own-history score $z_{i,t} = (d_{i,t} - \bar d_{i,t})/s_{i,t}$, with mean
  and standard deviation over the previous 252 trading days (at least 200
  observations, day $t$ excluded).
* Peer-relative score $\tilde z_{i,t} = z_{i,t} - \text{median}_{j \in
  \text{class}(i)}\, z_{j,t}$. It separates "this fund is being dumped"
  from "all discounts widened today".
* Total return of the shares and of the NAV: distributions added on the
  ex-date.
* **Timing.** The NAV of day $t$ is published in the evening. The signal
  uses the close and NAV of day $t$; the order is a market-on-close order
  on day $t+1$. Exits the same way. There is no faster version.

**The rule family** (four configurations, development picks one):
enter when $\tilde z_{i,t} \le \theta$, $\theta \in \{-1.5, -2.0\}$; exit
when $\tilde z_{i,t} \ge -0.5$ or after $H$ trading days, $H \in \{20,
60\}$. At most 3 positions, each one third of the sleeve at entry. If more
funds qualify than there are free slots, the lowest $\tilde z$ first. One
position per fund; no re-entry in a fund for 20 trading days after an exit.

**What each trade is measured against.**
1. Its own NAV: $a$ = share total return − NAV total return over the
   holding days. This is the part of the profit that comes from the
   discount closing and from nothing else.
2. The peers: the equal-weighted share return of the fund's class over the
   same days.
3. A placebo: the same funds and holding lengths with entry dates drawn at
   random (200 draws).

**Costs.** Research: 10 bp a side. Retail: `timing.retail_cost` on a
position of one third of $2,500 (the $0.35 minimum is about 4 bp there)
plus 5 bp a side for a closing auction in a thin fund. Doubled as a
sensitivity. If money remains under the cap, buy top-of-book quotes from
the funds' listing exchange (round 1 bought `mbp-1` from the NYSE and Arca
datasets; `EQUS.MINI` quotes are not the national best quote, do not use
them) for 15:45 to 16:00 on 20 days of 2025 for 10 funds, quote first, cap
$1.00, and report the median spread so the 5 bp can be judged.

## 4. Stages and gates

Development: rows to 2018-12-31. Test: 2019-01-02 to 2026-11-25.

**C1, all required for the configuration that is frozen; else STOP:**

a. Reversion reproduces: pooled regression of the monthly change in
   discount on last month's discount less the fund's mean gives a speed
   between 3% and 20% a month (paper: 8.6%).
b. Mean $a$ per trade ≥ 1.0% with t ≥ 3.0 (standard errors clustered by
   entry month).
c. The three-slot sleeve's net monthly return minus the peer benchmark's:
   mean > 0 with t ≥ 2.0.
d. At least 15 trades a year on average and the sleeve invested at least
   30% of days.
e. (b) holds with entries from September 2008 to March 2009 removed.
f. Mean gross $a$ per trade at least 3 times the research round trip
   (≥ 60 bp).
g. Sleeve maximum drawdown no worse than −35% (2008 is in the sample; this
   is a limit on ruin, not on discomfort).

Freeze the configuration with the highest t in (b) among those that pass
everything. Configurations examined: 4.

**PREREG.** Commit `PREREG.md` before reading any 2019 row:

> **R6-C pre-registration.** Universe and scores as in the spec. Enter at
> $\tilde z \le$ **[θ]**, exit at $\tilde z \ge -0.5$ or after **[H]**
> trading days, orders at the next official close, at most three
> positions. Test: 2019-01-02 to 2026-11-25. Four configurations were
> examined in development.
>
> **Pass rule, all required, on the test period:**
> 1. Mean $a$ (share return minus NAV return) per trade > 0 with t ≥ 2.0,
>    clustered by entry month.
> 2. Sleeve net monthly return minus the peer benchmark: mean > 0 with
>    t ≥ 1.65.
> 3. The sleeve's total net return exceeds that of bills.
> 4. Mean $a$ > 0 in at least 5 of the 8 calendar years of entry; > 0
>    without entries in February to April 2020; sleeve net of doubled
>    costs still above bills.
> 5. The sleeve's total net return is above the 95th percentile of the
>    200 placebo draws.
> 6. Retail account: $2,500 with real commissions ends above the same
>    $2,500 in bills.
> 7. Sleeve maximum drawdown no worse than −30%.
>
> No other threshold, holding limit or universe will be tested.

**C2. Test.** Run it once. Then, for information: trades entered from 15
November to 31 December against the rest (the tax-loss story), and by
class.

## 5. How it would run through IBKR

Each evening (or each Friday; say how much is lost by looking weekly): read
the NAVs, compute the scores, and if a fund qualifies place a
market-on-close order for the next day. These funds are listed on NYSE or
NYSE American. Cash account, positions held for weeks, a few orders a
month. Look up and cite, each marked verified or not: whether a resident
of Canada can buy US-listed closed-end funds at IBKR Canada; US
withholding on their distributions; whether IBKR treats any of them as
complex products; where the evening NAV would come from for a person
checking by hand (the fund's own page is enough for three funds).

For Isaac to know before any real trade: these funds borrow, typically a
third of their assets. The account has no leverage; the funds do.

## 6. What I want back

`report/REPORT.md` (about 150 lines) and `report/summary.json`:

* Bottom line and which gate decided it. If C0 stopped it, the two
  paragraphs.
* The data table: source, funds by class, first and last date, the price
  and NAV checks.
* `figs/C_discounts.png`: median discount by class over time, with the
  10th and 90th percentiles across funds.
* `figs/C_event.png`: the average path of the discount from 20 days before
  entry to 60 days after, for the frozen rule, development and test. This
  is the picture of the effect.
* `figs/C_trades.png`: histogram of $a$ per trade, development and test.
* `figs/C_equity.png`: the sleeve, the peer benchmark and bills, test.
* `figs/C_placebo.png`; `figs/C_season.png` (mean $a$ by entry month of
  the year).
* Trades a year, median holding days, share of exits by time limit, the
  worst trade and the worst month in dollars on a $2,500 sleeve.
* The IBKR items, the six context tests, spend, the PREREG commit hash.

What I am looking for, in order: (1) whether C0 can be passed at all with
official sources; (2) the event picture: does a discount that is wide
against its peers close within weeks, or keep widening; (3) $a$ per trade
after costs, which is the whole edge; (4) how much of it is December; (5)
what three positions look like in a sell-off.
