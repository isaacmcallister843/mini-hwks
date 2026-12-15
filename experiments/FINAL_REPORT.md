# Final report: six rounds of looking for a small, steady trading profit

Written 2026-12-14 by the design thread, after round 6. Page version with
interactive charts: https://claude.ai/artifact/4krNUJctfEbPMpt7sGzMtu

## The answer

You asked what it would take to turn the Hawkes project into a real trading
algorithm for a small Interactive Brokers account. After a first study and
six rounds (19 experiments designed, 18 run) the answer has three parts.

1. **The Hawkes model is not a trading signal.** It was tried in five roles
   and never beat a simple count of recent trades or a plain measure of
   recent volatility.
2. **One rule passed a test whose pass marks were fixed in advance.** Hold
   the Treasury bond fund IEF for the last five trading days of each month,
   and hold Treasury bills the rest of the time. On 94 months that nobody
   had looked at, it earned 0.19% a month more than bills after costs.
3. **That rule is small and stands on one leg.** It is worth about $71 a
   year on $2,500, or about $41 a year more than bills in a $5,000 account.
   The last round looked for the same effect in UK, German and Japanese
   government bonds and did not find it.

So there is no profit engine here. There is one candidate that costs
nothing to try on a paper account, a tested kit for trying it, and a clear
record of which kinds of edge a small, slow account can and cannot reach.

| 18 experiments run | The one pass | In dollars | Data spend |
|---|---|---|---|
| 1 passed, 17 did not | +19.0 bp a month over bills, t 2.39, 94 months | about +$41 a year over bills on $5,000 | $16.99 of a $35 budget |

A basis point (bp) is 0.01%. A t-statistic (t) is an estimate divided by
its standard error; about 2 means "unlikely to be luck alone".

## What was asked, and how every idea was judged

The account: a few thousand US dollars at Interactive Brokers, no borrowed
money, no options, US-listed stocks and funds, orders placed from a laptop
that reacts in half a second at best. The requirement, in your words: a
robust, consistent, even small profit that does not depend on speed or on
a thin margin repeated many times.

Every idea went through the same steps, and most stopped at step 2 or 3.

1. Start from a published result, or from a reason why someone is forced to
   trade at a bad price.
2. Reproduce the published number on old data. If it does not reproduce,
   stop.
3. Check it on development years with realistic costs and a real exit
   price. If it does not clear a gate set in the spec, stop.
4. Write down the one rule and its pass marks and commit them to git before
   looking at the remaining years (this is pre-registration).
5. Run it once on those unread years.

Every rule was also compared with doing nothing clever: holding Treasury
bills, or holding the same fund all the time.

The steps are strict because the search was wide. With 18 experiments and
often a dozen variants in each, something will look good by luck. Round 3
is the example: its two best rules out of 14 missed the gate by a hair
(t 1.98 and 1.90 against 2.0), and on new nights in round 4 they lost
14.7 bp a day.

## How the 19 experiments ended

| How it ended | Count | Which |
|---|---|---|
| Stopped on development data, before any test | 12 | first study, E1, E3, R2-A, R2-B, R3-A, R3-B, R4-B, R4-C, R5-A, R5-C, R6-B |
| Failed a test fixed in advance | 3 | R2-C, R4-A, R6-A |
| Passed a test, then failed when a real exit price was used | 1 | E2 |
| Never run, or no data | 2 | R3-C, R6-C |
| **Passed** | **1** | **R5-B** |

## Every experiment, in one table

| Round | Experiment | The question in plain words | How it ended | The number that decided it |
|---|---|---|---|---|
| 0 | First study: resting orders with a Hawkes filter | Can a model of how trades cluster tell a resting order when to step aside? | failed | lost 1.1 cents a share; the filter predicted nothing |
| 1 | E1: where to rest the order | Does resting deeper in the queue, or only at calm moments, pay in busy mid-size stocks? | closed | the best of 60 rules lost 0.48 cents a share |
| 1 | E2: quiet stocks | Are there thinly traded stocks where a resting order is rarely picked off? | passed on paper, failed on exit | +7.2 cents a share at the mid-price; −27.7 cents when the shares were actually sold |
| 1 | E3: SPY's last half hour | Does the day's direction continue into the close, and does Hawkes sharpen it? | closed | the Hawkes gate pointed the wrong way (t −1.57) |
| 2 | R2-A: holding the quiet-stock shares | Does the spread earned pay for holding the shares to the close? | stopped | +0.6 cents (t 0.06) |
| 2 | R2-B: twin share classes | Rest orders in a company's quiet share class and offset them with its busy one? | stopped | 0 of 35 pairs qualified |
| 2 | R2-C: closing auction | Buy what is being dumped at the close and sell at the next open? | failed its test | +5.1 bp (t 0.74) |
| 3 | R3-A: overnight | Can a stock's overnight move be predicted from its day? | stopped, a near miss | t 1.98 and 1.90, needed 2.0 |
| 3 | R3-B: morning gap | Do stocks that open sharply lower come back during the day? | stopped | best t 1.24 |
| 3 | R3-C: insider buying | Do clusters of purchases by a company's own officers still pay? | never run | needs a contact setting for the SEC's site |
| 4 | R4-A: overnight, again | Do round 3's near misses hold on new nights? | failed its test | −14.7 bp a day (t −0.92) |
| 4 | R4-B: volatility fund | Does a fund that sells market insurance, switched off in stress, beat its own risk? | stopped | alpha t 0.25 |
| 4 | R4-C: aftershocks | After a cluster of large moves, is the next move predictable? | stopped | best t 1.27; Hawkes did worse than a simple count |
| 5 | R5-A: buy after a fall | Does buying the index after a bad week beat holding it? | stopped | alpha t 0.52 (1.75 when scored fairly) |
| 5 | **R5-B: month-end Treasuries** | Do Treasury bonds earn their extra return in the last days of the month? | **passed its test** | **+19.0 bp a month net, t 2.39, 94 months** |
| 5 | R5-C: rebalancing | Trade ahead of funds that must rebalance between stocks and bonds? | stopped | t −2.13, needed −2.5 |
| 6 | R6-A: month-end abroad | Is R5-B's effect in other countries' bonds? | failed its test | pooled t 1.78; t −0.40 once the US move is removed |
| 6 | R6-B: turn of the month | Do stocks earn extra around the turn of the month? | stopped | 2006 to 2018: t −0.04 |
| 6 | R6-C: closed-end funds | Does buying a fund at an unusually wide discount pay a small account? | stopped for lack of data | 12 funds found, 30 needed |

Alpha is what a rule earns beyond holding the same average amount of
market risk all year.

## The one survivor: the month-end Treasury rule

**The rule.** Buy IEF (an exchange-traded fund holding 7- to 10-year US
Treasury bonds) at the closing price of the day with five trading days
left in the month. Sell at the closing price of the month's last trading
day. Two orders a month, dates known a year ahead, no data feed, no speed.

**Why it might exist.** The big bond indexes add the month's newly issued
Treasuries at the last close of the month, and funds that track those
indexes have to buy at that moment whatever the price. Nobody has proven
this is the reason. Two things in the data fit it. The months in which the
Treasury sells its largest batches of long bonds (February, May, August,
November) carry the effect in every period since 1990. And the effect
grows with the bond's maturity: about 18, 30 and 60 bp for 5-, 10- and
20-year bonds.

**The history.** Nothing before the mid 1980s, then positive in every
five-year block since 1987.

![Mean return of the window by five-year block](r5b_month_end_treasuries/report/figs/B_blocks.png)

**The test.** The rule was frozen on data to 2018 and run once on January
2019 to October 2026:

* 59 of 94 windows made money. The mean was +23 bp over bills before
  costs and +19.0 bp after 2 bp each way (t 2.39).
* Days inside the window beat the same month's other days by 7 bp a day
  (t 3.67), so this is the calendar and not a bond market that happened to
  rise.
* 6 of 8 calendar years were positive. A longer Treasury fund, TLT, showed
  the same thing (+32 bp, t 1.82).
* On $2,500: an average window made about $7, with a standard deviation
  of about $19. The worst lost $38 (December 2022), the best made $66
  (February 2020). After real commissions that is about $71 a year.

| For it | Against it |
|---|---|
| Reproduces the published result from Federal Reserve data, 1990 to 2018 (t 4.9) | One country only. In UK, German and Japanese bonds the pooled effect is t 1.78, and t −0.40 once the US move is removed |
| Passed eight checks fixed in advance, on months nobody had read | A t of 2.39 is modest. The pass mark was a t of 2, which luck alone clears about 1 time in 40; five tests in the project had a pass mark like that, so the chance that at least one cleared it by luck is about 1 in 9 |
| Positive in every five-year block since 1987 | Nobody has shown why it exists, so nobody can say when it would stop |
| Strongest in the Treasury's big-issue months in every period, and grows with maturity, as the index explanation predicts | Since 2019 it is spread thinly over five days where it used to sit in the last three; quarter-ends swing from +14 to +33 to −12 bp across periods |
| Its own window ranks first or second among eleven non-overlapping windows in every period | It was published in 2019, and published calendar effects can fade (see the turn of the month below) |
| Needs no speed, no data, two orders a month in a heavily traded bond fund | It is small: about $41 a year over bills on $5,000 |

## What the last round added

**The effect was not found abroad.** Each bar is how much more a 10-year
government bond earned per day in the last five days of the month than on
the month's other days. The UK looks like a smaller copy of the US, but
gilts move with Treasuries, and once the US move of the same and the
previous day is taken out, nothing is left in any of the three.

| Market | Raw, bp a day (t) | After removing the US move, bp a day (t) |
|---|---|---|
| United States | +5.63 (4.45) | |
| United Kingdom | +3.21 (2.63) | +0.72 (0.74) |
| Germany | +0.75 (0.68) | −1.20 (−1.52) |
| Japan | +0.37 (0.59) | −0.05 (−0.09) |

![Month-end effect by market](r6a_month_end/report/figs/A1_markets.png)

If index funds buying at month-end were the whole story, each country's
bonds should show their own bump, because each country's index is
rebalanced on its own last day. They do not. Either the US Treasury market
is special (its issue calendar is), or the explanation is incomplete.

**The whole account, in dollars.** A $5,000 account from January 2019 to
October 2026, with real commissions: $2,500 runs the rule and sits in a
bill fund on the other days, $2,500 stays in the bill fund. It made $187 a
year against $146 for bills alone, so the rule added about $41 a year. It
beat bills in 6 of 8 years.

| Year | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to Oct) |
|---|---|---|---|---|---|---|---|---|
| Dollars more than bills alone | +66 | +115 | −37 | +23 | −57 | +40 | +167 | +2 |

![The account in dollars](r6a_month_end/report/figs/A4_account.png)

One practical finding: if the $2,500 sits in plain cash between windows,
the gain over bills drops to about $5 a year, because bills paid 4 to 5%
in 2023 to 2025. And holding IEF all the time in place of the rule made
less than bills ($94 a year) with a worst month of −$115.

**A correction to something I told you.** In the round 6 plan I wrote that
buying the index after a bad week (R5-A) was "pay for risk": the days
after a fall are the riskiest, and risk is paid. Round 6 checked that
directly and I was wrong. The bounce keeps its full size (32 bp, t 2.81)
after recent volatility is accounted for, and among the riskiest tenth of
days only those after a fall paid (+64 bp). So the bounce is a real
feature of the US stock index. It still is not a strategy for this
account: scored fairly, its alpha is t 1.75 on the development years and
t 0.72 in 2019 to 2026.

## Why everything else failed: six lessons

1. **Without speed, a resting order is the last to be filled and the first
   to be wrong.** In busy stocks, others are ahead in the queue, so the
   order fills mostly when the price is about to move against it. The
   first study lost 1.1 cents a share, and none of 60 placement rules
   fixed it.
2. **Hawkes models describe clustering; they do not predict direction.**
   Five tries, five nulls. Each time a plain count of recent trades or
   recent volatility did as well or better.
3. **A profit measured at a price you cannot trade at is not a profit.**
   In quiet stocks a resting order looked 7.2 cents a share ahead two
   minutes later, measured at the midpoint between the buy and sell
   quotes. Selling those shares at a real price cost 27.7 cents.
4. **Published effects shrink, and some are gone.** The closing-auction
   trade made 5 bp, too little to tell from zero (t 0.74). The turn of
   the month in stocks, one of the most replicated calendar effects there
   is, reproduces almost exactly up to 2005 (t 7.95) and is zero from 2006 to
   2018.

   ![The turn-of-the-month effect by decade](r6b_turn_of_month/report/figs/B_decades.png)

5. **Making money is not the same as beating the simple alternative.** A
   fund that sells market insurance earned no more than its market risk
   explains (alpha t 0.25) and fell 38% along the way. Buying after
   falls is a real bounce and still does not beat a part-time holding of
   the index plus bills.
6. **At this size, cost and access decide a lot.** A round trip on $2,500
   costs about 5 bp, so anything that trades often needs a large edge per
   trade. Two ideas where being small is an advantage could not be tested
   at all: insider-buying clusters (the SEC's site needs a contact
   setting that was never provided) and closed-end fund discounts (only
   12 funds have a free official history of their values; 30 were needed).

The one idea that passed has the opposite profile of where the project
started: no model, no signal, no speed, two orders a month.

## What I would do next, and what would make me stop

I am not a licensed adviser and this is not investment advice. It is what
the evidence supports as the next step of the research; whether real money
ever follows is your decision.

1. **Run the rule on the paper account from the kit**
   (`experiments/r6a_month_end/kit/`). The first window: buy IEF with a
   market-on-close order on **Wednesday 23 December 2026**, sell with a
   market-on-close order on **Thursday 31 December 2026**. Enter each
   order before 15:40 New York time (12:40 in Vancouver); the morning is
   fine. The runbook is one page and the calendar covers all of 2027.
2. **Know what paper trading can and cannot tell you.** It can confirm the
   mechanics: that the order fills at the official closing price, what the
   commission is, how cash settlement behaves. It cannot confirm the edge.
   With a mean of 19 bp and a standard deviation of 77 bp per window, a
   year of twelve windows gives a t of about 0.9 even if the effect is
   exactly as measured. Telling it from zero at t 2 takes about 66 months.
   About four windows in ten lost money in the test years.
3. **If it is ever run with money, keep the idle sleeve in a bill fund**
   and leave one day in cash before each purchase, as the runbook says.
   That is the difference between +$41 and +$5 a year.
4. **Decide the stop rules now.** I suggest three. Stop if fills differ
   from the official close by more than a cent or two on a regular basis.
   Stop if the index providers change the day they rebalance or the
   Treasury changes its issue calendar. And stop if the average window is
   below zero after 36 windows: if the effect is as measured that happens
   about 1 time in 14, and if there is no effect it happens half the time.
5. **Three things would reopen the search:** setting `SEC_USER_AGENT` so
   the insider-buying experiment can run; a yes to using CEFConnect, or a
   bought history, for closed-end funds; or an account large enough to
   hold a hundred positions at once.

Items the kit could not verify without logging in, to check on the paper
account: that paper account numbers start with "DU" (the order script
refuses anything else), the exact cutoff time for market-on-close orders
(Interactive Brokers' own pages say 15:45, 15:50 and 15:55), and that IB
Canada lets you buy IEF.

## What it cost

| Round | 1 | 2 | 3 | 4 | 5 | 6 | Total |
|---|---|---|---|---|---|---|---|
| Market data bought | $8.22 | $3.68 | $1.29 | $2.46 | $1.29 | $0.05 | $16.99 |

The budget was $35. The first study, before the ledger, cost about $1.45
more. Spending fell as the ideas moved from order-by-order data in single
stocks to daily closing prices and free public data.

## Terms

* **Basis point (bp):** 0.01%. 19 bp of $2,500 is $4.75.
* **Treasury bill:** a US government loan of a few months; the nearest
  thing to a risk-free rate. "Over bills" means more than this.
* **IEF, TLT, SPY:** exchange-traded funds holding 7- to 10-year
  Treasuries, 20-year-plus Treasuries, and the S&P 500 stocks.
* **Market-on-close order:** an order filled at the day's official closing
  price, in the exchange's closing auction.
* **Window:** the days a calendar rule holds its position.
* **t-statistic:** estimate divided by its standard error.
* **Alpha:** what a rule earns beyond holding the same average market risk
  all year, with idle cash earning the bill rate.
* **Pre-registration:** committing the rule and its pass marks to git
  before reading the test data.
* **Hawkes process:** a model in which each event raises the chance of
  more events soon after; the starting point of this project.
* **Closed-end fund:** a fund whose shares trade on the exchange and can
  sit below the value of what the fund holds.

## Where everything is

* This report: `experiments/FINAL_REPORT.md`. The state of the search:
  `experiments/DESIGN_LOG.md`.
* One report per round: `experiments/ROUND1_REPORT.md` to
  `experiments/ROUND6_REPORT.md`, with numbers in `roundN_results.json`.
* The survivor: `experiments/r5b_month_end_treasuries/` (its
  pre-registration is commit `572659e`) and
  `experiments/r6a_month_end/` (the foreign test, pre-registration
  `d58485e`, and the kit).
* Standing constraints: `docs/PROJECT_CONTEXT.md`.
