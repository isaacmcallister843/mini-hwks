# R6-C: closed-end fund discounts

**Bottom line. STOP at gate C0 (data).** The gate needs at least 30 closed-end funds with 8 or more years of
daily share price and NAV from official sources. Probing all ten sponsors the rules allow (about 5 minutes of
requests, 2026-12-15 03:35 to 03:40 UTC, plain HTTP, generic client) found **at most 12 such funds at three
sponsors**. CEFConnect, the one site with every fund, is not approved by Isaac, so the ladder ends there. No
development or test row was read, no rule was examined, nothing was bought. Spend **$0** of a $2.00 cap. This
stop is a finding for the final report: the trade in which being small is the advantage cannot be tested on
free official data within this project's rules.

**Terms.** *Closed-end fund*: a fund whose shares trade on an exchange but cannot be handed back to the fund,
so the share price can sit below the value of the holdings. *NAV* (net asset value): the value of the holdings
per share, published each evening. *Discount*: share price / NAV − 1. *Sponsor*: the firm that runs the fund.

## What was tried (rung 1: the sponsors' own sites; every request logged in `data/r6/free/fetched_utc.txt`)

| Sponsor | Page(s) fetched | Result | Funds usable (≥ 8 years) |
|---|---|---|---|
| **Calamos** | calamos.com/funds/closed-end/ and the CHI fund page | 200. Each fund page carries its **full daily NAV and price table in the page source** (CHI: 2002-10-18 to 2026-12-14). Accepted | CHI, CHY, CSQ, CGO, CHW, CCD: **6** (CPZ starts 2019) |
| **Guggenheim** | guggenheiminvestments.com/cef, /cef/fund/gof and its "prices" page | 200. Daily price and NAV from inception in the page source (GOF: 2007-07-27 to 2026-12-14) and an export link. Accepted | GOF, GBAB, AVK: **3** (GUG starts 2021) |
| **First Trust** | ftportfolios.com CEF list and FFA's "Closing Market Price and NAV History" | 200 (through curl; Python's certificate store rejects the host). History is shown **one month at a time** through the page's month/year form, back to 2004. Usable but slow | FFA, FMY, FPF: **3** (FTHY starts 2021); only 4 funds listed |
| Eaton Vance | funds.eatonvance.com fund page; eatonvance.com CEF list | **403 Forbidden** (blocked) | 0 |
| Gabelli | gabelli.com fund and list pages | **503** twice | 0 |
| PIMCO | two fund/list URLs | 404; no fund page found without a search engine | 0 |
| abrdn (Aberdeen) | CEF investor centre and the ACP fund page | 200, but no price or NAV history in the page source (built by scripts) | 0 |
| Cohen & Steers | funds list (closed-end filter) and a fund URL | list built by scripts, no fund links in the source; the fund URL 404 | 0 |
| Franklin Templeton | GIM fund page | 200, a script-built page; its data comes from undocumented APIs, which the rules exclude | 0 |
| Invesco | VKQ fund page | 200, a script-built page with no history in the source (Invesco also refused plain scripts in round 5) | 0 |

**Gate C0, item by item.** At least 30 funds with 8+ years: **12 at most** (fail). Two asset classes: yes,
taxable bond (GOF, GBAB, FPF) and equity or convertible (Calamos, AVK, FFA), but **no municipal fund at
all**, and the municipal tax-loss story (Starks, Yong and Zheng) is the best-documented part of the idea.
The price and NAV checks against official closes were not run, because the first item already fails and they
would only cost money ($0.30 for `EQUS.SUMMARY`).

![C0 data](figs/C_data.png)

## What Isaac would have to allow or buy for this experiment to run

1. **Say yes to CEFConnect** (Nuveen's public site with Morningstar data; hundreds of funds in all three classes,
   daily price and NAV history per fund). The spec's rung 2 already describes the polite way to use it: one
   request per fund, at least 2 seconds apart, at most 150 funds, cached, a generic client name. Its terms
   speak of personal, non-commercial use, which is why it needs his yes. It still has survivorship bias:
   it lists today's funds, not the ones that were merged or wound up.
2. **Or buy a NAV history.** Databento sells exchange prices but not fund NAVs. The usual sources are CRSP
   (through a university), Morningstar Direct or Bloomberg; none is cheap for one person (prices not checked this round). A cheaper partial route is the funds' own SEC filings
   (N-CSR annual reports and N-PORT), which give NAV only at report dates, too sparse for a rule that reacts
   to daily discounts.
3. **Or accept a smaller universe**: the 12 funds above from Calamos, Guggenheim and First Trust. That fails the
   spec's 30-fund gate on purpose: three slots chosen from 12 funds in two sponsors' styles would be one bet,
   and the peer-relative score needs a class median across many funds.

## IBKR items (for a future round; looked up from the project context only)

US-listed closed-end funds are ordinary NYSE/NYSE American stocks, so the same MOC orders as R5-B apply; a
person checking by hand would take the evening NAV from each fund's own page (Calamos and Guggenheim publish it
daily). Not verified this round: whether IBKR flags any of these funds as complex products, and the
withholding on their distributions (as a US citizen filing a W-9, Isaac is taxed directly, not withheld at the
treaty rate). **These funds borrow**, typically a third of their assets: the account has no leverage, the funds do.

## Six context tests (as designed; not reached)

Latency pass (decided in the evening, filled at the next close); cost not measured (thin funds, about 20 bp a
round trip by the spec's estimate); exit pass (MOC); robustness **not testable** (no data); executable pass
(NYSE-listed); account pass with the leverage-inside-the-fund flag and holding periods up to 12 weeks.

Script: `probe_sponsors.py`. Spend $0. Configurations examined: 0.
