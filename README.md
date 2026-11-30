# gtm-sample-data

A synthetic B2B go-to-market dataset for testing GTM systems: CRM imports,
enrichment and dedupe tools, scoring models, dashboards and AI agents.

**All data is fictional.** Every company, person, sales rep, competitor and domain is
invented, and every domain ends in `.example`. The only real names are the ERP
products used as values in `erp_system` (NetSuite, Sage Intacct, Microsoft Dynamics
365, QuickBooks, SAP).

## The story

**Ledgerly** is a fictional accounts-payable automation SaaS. Its best customers are
finance teams at Mid-Market companies (200–2,000 employees) that run NetSuite or Sage
Intacct. The data covers 2025-01-01 to 2026-11-30.

## Tables

| Table | Rows | What it holds |
|---|---|---|
| `accounts` | 400 | Companies, with segment, ERP, owner and lifecycle stage |
| `contacts` | ~2,000 | People at those companies, mostly in finance and accounting |
| `opportunities` | ~530 | Deals, with stage, amount, close date, lost reason and competitor |
| `activities` | 12,000 | Emails, calls, meetings, web visits, webinars and downloads |
| `signals` | ~1,250 | Buying signals such as AP job posts, new finance leaders and intent spikes |
| `call_notes` | 300 | Short call summaries with pains and next steps |

Each table is a CSV in `data/`. Running the generator also builds `data/gtm.duckdb`,
which holds the same tables. The DuckDB file is git-ignored because it can be rebuilt
at any time.

The data has some patterns built in for analysis to find:
- Win rates are much higher for the ideal customer profile.
- Accounts with several signals close together convert to opportunities about twice as often as accounts with a single signal.
- Lost reasons differ by segment.

It also has some deliberate mess for cleanup practice: duplicate accounts, missing
titles, orphan contacts, uppercase emails and future-dated activities.

[`schema.md`](schema.md) documents every column, pattern and injected issue.

## Running it

Install [uv](https://docs.astral.sh/uv/). Then generate the data:

```bash
uv run generate.py
```

And check it:

```bash
uv run check.py
```

`generate.py` uses random seed 42, so every run produces identical CSVs.
`check.py` prints:
- Row counts
- Win rates overall, by segment and by ERP
- Signal-to-opportunity conversion
- Lost reasons by segment
- A count of each injected issue

To query the data:

```bash
uv run python -c "import duckdb; print(duckdb.connect('data/gtm.duckdb').sql('select segment, count(*) from accounts group by 1'))"
```

## Tuning

Volumes and pattern strengths are constants at the top of `generate.py`, for example
`P_WIN_ICP`, `P_OPP_AFTER_CLUSTER` and `N_ACTIVITIES`. After changing one, rerun both
scripts. The CSVs stay well under 10 MB in total (about 1.3 MB today).
