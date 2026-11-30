"""Sanity-check the generated dataset: counts, built-in patterns and injected issues.

Run:  uv run check.py   (after uv run generate.py)
"""

from __future__ import annotations

from pathlib import Path

import duckdb

DB = Path(__file__).parent / "data" / "gtm.duckdb"
DATA_END = "2026-11-30 23:59:59"
TABLES = ["accounts", "contacts", "opportunities", "activities", "signals", "call_notes"]

con = duckdb.connect(str(DB), read_only=True)


def show(title: str, sql: str) -> None:
    print(f"\n== {title}")
    rel = con.sql(sql)
    cols = rel.columns
    rows = rel.fetchall()
    widths = [max(len(str(c)), *(len(fmt(r[i])) for r in rows)) for i, c in enumerate(cols)]
    print("  " + "  ".join(str(c).ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  " + "  ".join(fmt(v).ljust(w) for v, w in zip(r, widths)))


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.1%}" if v <= 1 else f"{v:,.2f}"
    return "" if v is None else str(v)


show("Row counts", " UNION ALL ".join(
    f"SELECT '{t}' AS table_name, count(*) AS rows FROM {t}" for t in TABLES))

WIN_RATE = """
    count(*) FILTER (WHERE o.stage = 'Closed Won') AS won,
    count(*) AS closed,
    count(*) FILTER (WHERE o.stage = 'Closed Won') / count(*) AS win_rate
"""
CLOSED = "FROM opportunities o JOIN accounts a USING (account_id) WHERE o.stage LIKE 'Closed%'"

show("Win rate, overall (closed opportunities)", f"SELECT {WIN_RATE} {CLOSED}")
show("Win rate by segment", f"SELECT a.segment, {WIN_RATE} {CLOSED} GROUP BY 1 ORDER BY 1")
show("Win rate by ERP", f"SELECT a.erp_system, {WIN_RATE} {CLOSED} GROUP BY 1 ORDER BY win_rate DESC")
show("Win rate, ICP (Mid-Market on NetSuite or Sage Intacct) vs. the rest", f"""
    SELECT CASE WHEN a.segment = 'Mid-Market' AND a.erp_system IN ('NetSuite', 'Sage Intacct')
                THEN 'ICP' ELSE 'Other' END AS cohort, {WIN_RATE}
    {CLOSED} GROUP BY 1 ORDER BY 1""")

show("Closed Lost reasons by segment (share of that segment's losses)", """
    SELECT a.segment, o.closed_lost_reason AS reason, count(*) AS n,
           count(*) / sum(count(*)) OVER (PARTITION BY a.segment) AS share
    FROM opportunities o JOIN accounts a USING (account_id)
    WHERE o.stage = 'Closed Lost'
    GROUP BY 1, 2 ORDER BY 1, share DESC""")

# Signal -> opportunity conversion.
#   cluster trigger: a signal that makes 2+ distinct signal types within the trailing
#                    30 days (only the first trigger in any 30-day stretch counts)
#   lone signal:     no signal of a different type within 30 days either side
#   converted:       the account opens an opportunity within the next 60 days
# Only signals up to 60 days before the end of the data are scored.
show("Signal -> opportunity within 60 days", f"""
    WITH s AS (SELECT signal_id, account_id, signal_type, detected_at FROM signals),
    trig AS (
        SELECT s.* FROM s WHERE EXISTS (
            SELECT 1 FROM s s2 WHERE s2.account_id = s.account_id
              AND s2.signal_type <> s.signal_type
              AND s2.detected_at BETWEEN s.detected_at - INTERVAL 30 DAY AND s.detected_at)),
    first_trig AS (
        SELECT * FROM (
            SELECT *, lag(detected_at) OVER (PARTITION BY account_id ORDER BY detected_at) AS prev
            FROM trig)
        WHERE prev IS NULL OR detected_at > prev + INTERVAL 30 DAY),
    lone AS (
        SELECT s.* FROM s WHERE NOT EXISTS (
            SELECT 1 FROM s s2 WHERE s2.account_id = s.account_id
              AND s2.signal_type <> s.signal_type
              AND s2.detected_at BETWEEN s.detected_at - INTERVAL 30 DAY
                                     AND s.detected_at + INTERVAL 30 DAY)),
    scored AS (
        SELECT 'cluster (2+ types in 30 days)' AS kind, * FROM first_trig
        UNION ALL SELECT 'lone signal', *, NULL FROM lone),
    outcome AS (
        SELECT kind, EXISTS (
            SELECT 1 FROM opportunities o WHERE o.account_id = scored.account_id
              AND o.created_at > scored.detected_at
              AND o.created_at <= scored.detected_at + INTERVAL 60 DAY) AS converted
        FROM scored
        WHERE detected_at <= TIMESTAMP '{DATA_END}' - INTERVAL 60 DAY)
    SELECT kind, count(*) AS signals, count(*) FILTER (WHERE converted) AS converted,
           count(*) FILTER (WHERE converted) / count(*) AS conversion
    FROM outcome GROUP BY 1 ORDER BY 1""")

show("Injected issues", f"""
    WITH acc AS (
        SELECT account_id,
               regexp_replace(lower(domain), '^www\\.', '') AS norm_domain,
               regexp_replace(regexp_replace(lower(name), '[^a-z0-9 ]', '', 'g'),
                              '(\\s+(inc|llc|co))+$', '') AS norm_name
        FROM accounts)
    SELECT 'duplicate accounts (same domain after lowercasing and dropping www.)' AS issue,
           (SELECT count(*) - count(DISTINCT norm_domain) FROM acc) AS count
    UNION ALL SELECT 'duplicate accounts (same name after dropping Inc./LLC/Co.)',
           (SELECT count(*) - count(DISTINCT norm_name) FROM acc)
    UNION ALL SELECT 'account domains with uppercase or www.',
           (SELECT count(*) FROM accounts WHERE domain <> lower(domain) OR lower(domain) LIKE 'www.%')
    UNION ALL SELECT 'contacts missing a title',
           (SELECT count(*) FROM contacts WHERE title IS NULL OR trim(title) = '')
    UNION ALL SELECT 'contacts pointing to a missing account_id',
           (SELECT count(*) FROM contacts c WHERE NOT EXISTS (
               SELECT 1 FROM accounts a WHERE a.account_id = c.account_id))
    UNION ALL SELECT 'duplicate contacts (same email, case-insensitive)',
           (SELECT count(*) - count(DISTINCT lower(email)) FROM contacts)
    UNION ALL SELECT 'contact emails with uppercase letters',
           (SELECT count(*) FROM contacts WHERE email <> lower(email))
    UNION ALL SELECT 'activities dated after {DATA_END[:10]}',
           (SELECT count(*) FROM activities WHERE occurred_at > TIMESTAMP '{DATA_END}')""")

con.close()
