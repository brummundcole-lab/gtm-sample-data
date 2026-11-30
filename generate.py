"""Generate the Ledgerly synthetic GTM dataset.

Ledgerly is a fictional accounts-payable automation SaaS. This script writes six
CSVs to data/ and loads them into data/gtm.duckdb. Every company, person and
domain is made up, and every domain ends in .example.

Run:  uv run generate.py
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SEED = 42
START = datetime(2025, 1, 1)
END_DAY = (datetime(2026, 11, 30) - START).days  # last day of the data window
DATA = Path(__file__).parent / "data"

rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# Tunable volumes and pattern strengths
# ---------------------------------------------------------------------------
N_ACCOUNTS = 388  # clean accounts; duplicates are added on top
N_DUPLICATE_ACCOUNTS = 12  # ~3% of 400
N_ACTIVITIES = 12_000
N_CALL_NOTES = 300
N_FUTURE_ACTIVITIES = 15
MISSING_TITLE_RATE = 0.05
ORPHAN_CONTACT_RATE = 0.02
UPPERCASE_EMAIL_RATE = 0.03

LONE_SIGNALS_PER_ACCOUNT = 2.4  # over a full 23-month lifetime
CLUSTERS_PER_ACCOUNT = 0.80
P_OPP_AFTER_CLUSTER = 0.42
P_OPP_AFTER_LONE = 0.08
BASELINE_OPPS_PER_ACCOUNT = 1.45

ICP_ERPS = ("NetSuite", "Sage Intacct")
P_WIN_ICP = 0.50  # Mid-Market on NetSuite or Sage Intacct
P_WIN_OTHER = {"SMB": 0.15, "Mid-Market": 0.17, "Enterprise": 0.14}

# ---------------------------------------------------------------------------
# Reference lists (all invented)
# ---------------------------------------------------------------------------
NAME_PREFIXES = [
    "Alderpoint", "Amberfield", "Ashgrove", "Bellhaven", "Birchwood", "Bluestone",
    "Brackenridge", "Brightwater", "Cedarhill", "Clearbrook", "Cobalt Ridge",
    "Copperline", "Crestmoor", "Driftwood", "Eastmark", "Elmstead", "Fairhaven",
    "Fernbrook", "Foxglove", "Glenmora", "Granite Peak", "Greystone", "Halloway",
    "Harborview", "Hearthstone", "Hollowell", "Ironwood", "Juniper Hill", "Kestrel",
    "Lakemont", "Larkspur", "Lindenwood", "Maplecrest", "Marlowe Bay", "Meadowlark",
    "Millbrook", "Northgate", "Oakhurst", "Orchard Row", "Pebblecreek", "Pinecrest",
    "Quarry Lane", "Ravenwood", "Redfern", "Ridgeway", "Riverbend", "Rosemoor",
    "Saltmarsh", "Sandpiper", "Silverleaf", "Skyhollow", "Sparrowhawk", "Stonebridge",
    "Summerset", "Tamarack", "Thistledown", "Tidewater", "Timberline", "Upland",
    "Valemont", "Wexford Hill", "Westbrook", "Whitcombe", "Willowbend", "Windmere",
    "Wrenfield", "Yarrowdale", "Zephyr Point",
]

INDUSTRY_NOUNS = {
    "Manufacturing": ["Fabrication", "Components", "Machining", "Industries"],
    "Healthcare": ["Medical Group", "Health Partners", "Care Network", "Clinics"],
    "Logistics": ["Freight", "Logistics", "Transport", "Haulage"],
    "Construction": ["Builders", "Construction", "Contracting", "Structures"],
    "Retail": ["Outfitters", "Goods", "Mercantile", "Home Supply"],
    "Software": ["Software", "Labs", "Systems", "Digital"],
    "Professional Services": ["Advisors", "Consulting", "Partners", "Associates"],
    "Hospitality": ["Hospitality Group", "Hotels", "Resorts", "Inns"],
    "Wholesale Distribution": ["Distributors", "Wholesale", "Supply Co", "Trading"],
    "Food & Beverage": ["Foods", "Provisions", "Brewing", "Kitchens"],
    "Real Estate": ["Properties", "Realty", "Property Management", "Holdings"],
}
INDUSTRY_WEIGHTS = {
    "Manufacturing": 16, "Healthcare": 11, "Logistics": 10, "Construction": 9,
    "Retail": 8, "Software": 10, "Professional Services": 10, "Hospitality": 6,
    "Wholesale Distribution": 9, "Food & Beverage": 6, "Real Estate": 5,
}
LEGAL_SUFFIXES = {"": 4, " Inc.": 3, " LLC": 2, " Co.": 1}

SEGMENT_WEIGHTS = {"SMB": 0.30, "Mid-Market": 0.50, "Enterprise": 0.20}
ERP_BY_SEGMENT = {
    "SMB": {"QuickBooks": 45, "NetSuite": 20, "Sage Intacct": 12,
            "Microsoft Dynamics 365": 5, "SAP": 2, "Unknown": 16},
    "Mid-Market": {"NetSuite": 32, "Sage Intacct": 22, "Microsoft Dynamics 365": 14,
                   "QuickBooks": 8, "SAP": 6, "Unknown": 18},
    "Enterprise": {"SAP": 35, "Microsoft Dynamics 365": 25, "NetSuite": 15,
                   "Sage Intacct": 5, "Unknown": 20},
}
COUNTRY_WEIGHTS = {"US": 80, "CA": 10, "GB": 10}
US_STATES = {
    "CA": 14, "TX": 11, "NY": 8, "FL": 7, "IL": 6, "PA": 5, "OH": 5, "GA": 5,
    "NC": 5, "MA": 5, "WA": 5, "CO": 5, "NJ": 4, "MN": 4, "AZ": 4, "MI": 3,
    "TN": 2, "OR": 2, "UT": 2, "WI": 2,
}
CA_PROVINCES = {"ON": 45, "BC": 20, "QC": 20, "AB": 15}

# Reps work in segment teams.
OWNERS_BY_SEGMENT = {
    "SMB": ["Dana Merriweather", "Theo Castellano", "Nina Halvorsen"],
    "Mid-Market": ["Ravi Kendrick", "Lena Okonkwo-Price", "Sam Achterberg"],
    "Enterprise": ["Gabriela Tormey", "Owen Prescott-Vail"],
}

FIRST_NAMES = [
    "Aaron", "Abigail", "Adrian", "Aisha", "Alan", "Alicia", "Amir", "Andrea",
    "Angela", "Anthony", "Ben", "Bianca", "Brandon", "Brianna", "Caleb", "Camila",
    "Carlos", "Carmen", "Chloe", "Chris", "Claire", "Daniel", "Darius", "Deborah",
    "Derek", "Diana", "Elena", "Eli", "Emily", "Eric", "Farah", "Felix", "Fiona",
    "Gavin", "Grace", "Hannah", "Hector", "Imani", "Isaac", "Ivy", "Jacob", "Jada",
    "James", "Janelle", "Jason", "Jenna", "Joel", "Julia", "Karen", "Kevin", "Kira",
    "Laura", "Leah", "Liam", "Lucia", "Luis", "Malik", "Maria", "Mark", "Megan",
    "Mei", "Miguel", "Monica", "Nadia", "Nathan", "Nicole", "Noah", "Olivia", "Omar",
    "Paul", "Priya", "Rachel", "Rafael", "Rebecca", "Ryan", "Samira", "Sarah",
    "Sean", "Sofia", "Stephen", "Tanya", "Tessa", "Tomas", "Tyler", "Vanessa",
    "Victor", "Wendy", "Xavier", "Yusuf", "Zoe",
]
LAST_NAMES = [
    "Abernathy", "Alvarado", "Ambrose", "Ashby", "Baptiste", "Barlow", "Bellamy",
    "Bhatt", "Blackwood", "Brannigan", "Calloway", "Castillo", "Chandler", "Chen",
    "Cortez", "Dalton", "Delgado", "Dunmore", "Ellison", "Espinoza", "Farrow",
    "Fitzgerald", "Fontaine", "Garrison", "Gonzaga", "Greer", "Haddad", "Hale",
    "Hartwell", "Holloway", "Ibarra", "Iverson", "Jansen", "Kapoor", "Keane",
    "Kowalski", "Lambert", "Lindgren", "Lockhart", "Maddox", "Marchetti", "Mercer",
    "Moreau", "Nakamura", "Novak", "Okafor", "Oyelaran", "Pacheco", "Pemberton",
    "Quintero", "Radcliffe", "Ramsey", "Reyes", "Rosenthal", "Sandoval", "Sato",
    "Sinclair", "Smalls", "Sorensen", "Stanton", "Tate", "Thorne", "Underwood",
    "Valdez", "Vance", "Varga", "Wakefield", "Whitaker", "Winslow", "Yamada",
    "Yildiz", "Zamora", "Zeller",
]

# (title, department, seniority, weight)
TITLES = [
    ("Chief Financial Officer", "Finance", "C-level", 4),
    ("VP of Finance", "Finance", "VP", 5),
    ("Director of Finance", "Finance", "Director", 6),
    ("FP&A Manager", "Finance", "Manager", 4),
    ("Financial Analyst", "Finance", "IC", 6),
    ("Treasury Manager", "Finance", "Manager", 2),
    ("Chief Accounting Officer", "Accounting", "C-level", 1),
    ("Controller", "Accounting", "Director", 7),
    ("Assistant Controller", "Accounting", "Manager", 5),
    ("Accounting Manager", "Accounting", "Manager", 5),
    ("Accounts Payable Manager", "Accounting", "Manager", 7),
    ("AP Specialist", "Accounting", "IC", 8),
    ("Staff Accountant", "Accounting", "IC", 6),
    ("Senior Accountant", "Accounting", "IC", 5),
    ("Chief Information Officer", "IT", "C-level", 1),
    ("VP of IT", "IT", "VP", 1),
    ("IT Director", "IT", "Director", 3),
    ("ERP Administrator", "IT", "IC", 3),
    ("Systems Analyst", "IT", "IC", 2),
    ("Director of Procurement", "Procurement", "Director", 2),
    ("Procurement Manager", "Procurement", "Manager", 3),
    ("Purchasing Specialist", "Procurement", "IC", 2),
    ("Chief Operating Officer", "Operations", "C-level", 1),
    ("VP of Operations", "Operations", "VP", 2),
    ("Operations Manager", "Operations", "Manager", 3),
]
FINANCE_LEADER_TITLES = [
    "Chief Financial Officer", "VP of Finance", "Controller", "Accounts Payable Manager",
]
UNIQUE_SENIORITY = {"C-level", "VP", "Director"}  # one person per title at these levels
SENIORITY_RANK = {"IC": 1, "Manager": 2, "Director": 3, "VP": 4, "C-level": 5}

SIGNAL_TYPES = {
    "intent_spike": 22, "ap_job_posting": 16, "headcount_growth": 16,
    "competitor_review": 12, "new_finance_leader": 12, "erp_migration": 12,
    "funding_round": 10,
}
COMPETITORS = ["Vouchwell", "Remitrix", "Tallyforge", "Quillstack"]

LOST_REASONS_BY_SEGMENT = {
    "SMB": {"Price": 42, "Timing": 18, "No decision": 12, "Competitor": 16, "Missing feature": 12},
    "Mid-Market": {"Price": 20, "Timing": 22, "No decision": 20, "Competitor": 22, "Missing feature": 16},
    "Enterprise": {"Price": 12, "Timing": 16, "No decision": 42, "Competitor": 14, "Missing feature": 16},
}
CYCLE_DAYS = {"SMB": (20, 60), "Mid-Market": (40, 120), "Enterprise": (70, 200)}
AMOUNT = {  # (median, sigma, low, high)
    "SMB": (14_000, 0.30, 8_000, 25_000),
    "Mid-Market": (62_000, 0.35, 30_000, 120_000),
    "Enterprise": (190_000, 0.35, 100_000, 400_000),
}

OPP_ACTIVITY_MIX = {"email_sent": 38, "email_reply": 17, "call": 17, "meeting": 20,
                    "content_download": 5, "webinar_attended": 3}
BACKGROUND_ACTIVITY_MIX = {"email_sent": 45, "web_visit": 25, "webinar_attended": 9,
                           "content_download": 11, "email_reply": 5, "call": 5}

PAINS = [
    "manual invoice entry", "slow approval routing", "duplicate payments",
    "late payment fees", "a slow month-end close", "no visibility into open payables",
    "cutting paper checks", "vendor onboarding and W-9 collection",
    "matching POs by hand", "approvals stuck in email", "1099 reporting at year-end",
    "paying vendors across multiple entities", "missed early-payment discounts",
    "fraud risk from vendor bank-detail changes",
]
MISSING_FEATURES = [
    "multi-currency payments in more than 20 currencies",
    "a native integration with their procurement tool",
    "line-level approval rules by cost center",
    "on-premise hosting",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def wpick(weights: dict):
    keys = list(weights)
    p = np.array(list(weights.values()), dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def pick(seq):
    return seq[int(rng.integers(len(seq)))]


def at(day: float) -> datetime:
    """A datetime on the given day offset, during business hours."""
    return START + timedelta(days=int(day), hours=int(rng.integers(8, 18)),
                             minutes=int(rng.integers(0, 60)))


def day_of(dt: datetime) -> int:
    return (dt - START).days


def uniform_day(lo: float, hi: float) -> int:
    lo, hi = int(lo), int(hi)
    return lo if hi <= lo else int(rng.integers(lo, hi + 1))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------
def build_accounts() -> list[dict]:
    accounts, used = [], set()
    while len(accounts) < N_ACCOUNTS:
        industry = wpick(INDUSTRY_WEIGHTS)
        prefix, noun = pick(NAME_PREFIXES), pick(INDUSTRY_NOUNS[industry])
        base = f"{prefix} {noun}"
        if base in used:
            continue
        used.add(base)
        segment = wpick(SEGMENT_WEIGHTS)
        lo, hi = {"SMB": (15, 199), "Mid-Market": (200, 2000), "Enterprise": (2001, 30000)}[segment]
        employees = int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
        country = wpick(COUNTRY_WEIGHTS)
        state = wpick(US_STATES) if country == "US" else wpick(CA_PROVINCES) if country == "CA" else ""
        # Most accounts arrive in an initial CRM import; the rest trickle in.
        created_day = uniform_day(0, 60) if rng.random() < 0.55 else uniform_day(61, 640)
        accounts.append({
            "key": len(accounts),
            "name": base + wpick(LEGAL_SUFFIXES),
            "base_name": base,
            "domain": slug(base) + ".example",
            "industry": industry,
            "employee_count": employees,
            "hq_country": country,
            "hq_state": state,
            "erp_system": wpick(ERP_BY_SEGMENT[segment]),
            "segment": segment,
            "owner": pick(OWNERS_BY_SEGMENT[segment]),
            "lifecycle_stage": "prospect",
            "created_at": at(created_day),
            "dupe_of": None,
        })
    assert len({a["domain"] for a in accounts}) == len(accounts)
    return accounts


# ---------------------------------------------------------------------------
# Contacts
# ---------------------------------------------------------------------------
def person_email(first: str, last: str, domain: str, taken: set) -> str:
    local = f"{slug(first)}.{slug(last)}"
    email, n = f"{local}@{domain}", 2
    while email in taken:
        email, n = f"{local}{n}@{domain}", n + 1
    taken.add(email)
    return email


def build_contacts(accounts: list[dict]) -> list[dict]:
    title_weights = {t[0]: t[3] for t in TITLES}
    title_info = {t[0]: t for t in TITLES}
    contacts, emails = [], set()
    for acc in accounts:
        lo, hi = {"SMB": (3, 5), "Mid-Market": (4, 6), "Enterprise": (5, 8)}[acc["segment"]]
        n = int(rng.integers(lo, hi + 1))
        used_titles = []
        acc_day = day_of(acc["created_at"])
        for i in range(n):
            while True:
                title = pick(FINANCE_LEADER_TITLES) if i == 0 else wpick(title_weights)
                if title_info[title][2] in UNIQUE_SENIORITY and title in used_titles:
                    continue
                break
            used_titles.append(title)
            _, dept, seniority, _ = title_info[title]
            first, last = pick(FIRST_NAMES), pick(LAST_NAMES)
            created_day = uniform_day(acc_day + 1, min(acc_day + 120, END_DAY))
            contacts.append({
                "key": len(contacts), "account_key": acc["key"],
                "first_name": first, "last_name": last, "title": title,
                "department": dept, "seniority": seniority,
                "email": person_email(first, last, acc["domain"], emails),
                "created_at": at(created_day + 1),
            })
    return contacts


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
def signal_detail(sig_type: str, acc: dict) -> str:
    if sig_type == "ap_job_posting":
        role = pick(["Accounts Payable Specialist", "AP Manager", "Senior AP Clerk",
                     "AP Team Lead", "Payables Coordinator"])
        return f"Posted an opening for a{'n' if role[0] in 'AE' else ''} {role}."
    if sig_type == "new_finance_leader":
        role = pick(["CFO", "Controller", "VP of Finance", "Head of Accounting"])
        return f"Named a new {role} who started in the last month."
    if sig_type == "funding_round":
        amount = int(rng.choice([8, 12, 15, 20, 25, 30, 40, 60, 75]))
        kind = pick(["Series A", "Series B", "Series C", "growth equity", "debt"])
        return f"Announced a ${amount}M {kind} round."
    if sig_type == "erp_migration":
        if acc["erp_system"] in ("Unknown", "QuickBooks"):
            return pick(["Job posts mention an upcoming ERP selection project.",
                         "Finance team is evaluating a move off spreadsheets to a new ERP."])
        return f"Job posts and press point to a move onto {acc['erp_system']}."
    if sig_type == "intent_spike":
        topic = pick(["AP automation", "invoice processing software", "three-way matching",
                      "vendor payment platforms", "approval workflow tools"])
        return f"Research activity on {topic} jumped this week."
    if sig_type == "competitor_review":
        return f"A finance user reviewed {pick(COMPETITORS)} on a software review site."
    pct = int(rng.integers(12, 45))
    return f"Headcount grew about {pct}% over the last six months."


def build_signals(accounts: list[dict]) -> tuple[list[dict], list[dict]]:
    """Returns signals and 'episodes' (lone signal or cluster) used to seed opps."""
    signals, episodes = [], []
    types = list(SIGNAL_TYPES)
    for acc in accounts:
        acc_day = day_of(acc["created_at"])
        life = END_DAY - acc_day
        frac = life / END_DAY
        for _ in range(rng.poisson(LONE_SIGNALS_PER_ACCOUNT * frac)):
            d = uniform_day(acc_day + 1, END_DAY)
            t = wpick(SIGNAL_TYPES)
            signals.append({"account_key": acc["key"], "signal_type": t, "day": d})
            episodes.append({"account_key": acc["key"], "kind": "lone", "last_day": d})
        for _ in range(rng.poisson(CLUSTERS_PER_ACCOUNT * frac)):
            if life < 30:
                continue
            start = uniform_day(acc_day + 1, END_DAY - 25)
            k = 2 if rng.random() < 0.65 else 3
            p = np.array([SIGNAL_TYPES[t] for t in types], dtype=float)
            chosen = rng.choice(len(types), size=k, replace=False, p=p / p.sum())
            offsets = [0] + sorted(int(x) for x in rng.integers(1, 26, size=k - 1))
            for idx, off in zip(chosen, offsets):
                signals.append({"account_key": acc["key"], "signal_type": types[idx],
                                "day": start + off})
            episodes.append({"account_key": acc["key"], "kind": "cluster",
                             "last_day": start + offsets[-1]})
    acc_by_key = {a["key"]: a for a in accounts}
    for s in signals:
        acc = acc_by_key[s["account_key"]]
        s["detected_at"] = START + timedelta(days=s["day"], hours=int(rng.integers(0, 24)),
                                             minutes=int(rng.integers(0, 60)))
        s["strength"] = int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
        s["detail"] = signal_detail(s["signal_type"], acc)
    return signals, episodes


# ---------------------------------------------------------------------------
# Opportunities
# ---------------------------------------------------------------------------
def build_opportunities(accounts, contacts, episodes) -> list[dict]:
    proposals: dict[int, list[int]] = {a["key"]: [] for a in accounts}
    for ep in episodes:
        p = P_OPP_AFTER_CLUSTER if ep["kind"] == "cluster" else P_OPP_AFTER_LONE
        if rng.random() < p:
            proposals[ep["account_key"]].append(ep["last_day"] + int(rng.integers(5, 56)))
    for acc in accounts:
        acc_day = day_of(acc["created_at"])
        frac = (END_DAY - acc_day) / END_DAY
        for _ in range(rng.poisson(BASELINE_OPPS_PER_ACCOUNT * frac)):
            proposals[acc["key"]].append(uniform_day(acc_day + 7, END_DAY))

    contacts_by_acc: dict[int, list[dict]] = {}
    for c in contacts:
        contacts_by_acc.setdefault(c["account_key"], []).append(c)

    opps = []
    for acc in accounts:
        blocked_until = -1
        acc_day = day_of(acc["created_at"])
        for created in sorted(proposals[acc["key"]]):
            if created <= blocked_until or created > END_DAY - 1 or created < acc_day:
                continue
            seg = acc["segment"]
            icp = seg == "Mid-Market" and acc["erp_system"] in ICP_ERPS
            won = rng.random() < (P_WIN_ICP if icp else P_WIN_OTHER[seg])
            cycle = int(rng.integers(*CYCLE_DAYS[seg]))
            close_day = created + (cycle if won else int(cycle * rng.uniform(0.35, 1.0)))
            if close_day <= END_DAY:
                stage = "Closed Won" if won else "Closed Lost"
                blocked_until = close_day
            else:
                elapsed = (END_DAY - created) / cycle
                stage = ("Discovery" if elapsed < 0.25 else "Evaluation" if elapsed < 0.5
                         else "Proposal" if elapsed < 0.75 else "Negotiation")
                close_day = created + cycle  # expected close date
                blocked_until = 10**9
            reason = wpick(LOST_REASONS_BY_SEGMENT[seg]) if stage == "Closed Lost" else ""
            competitor = ""
            if reason == "Competitor" or rng.random() < 0.55:
                competitor = pick(COMPETITORS)
            median, sigma, lo, hi = AMOUNT[seg]
            amount = float(np.clip(rng.lognormal(np.log(median), sigma), lo, hi))
            amount = int(round(amount / 500) * 500)

            # Primary contact: a finance or accounting person, favoring seniority.
            pool = [c for c in contacts_by_acc[acc["key"]]
                    if c["department"] in ("Finance", "Accounting")]
            w = np.array([SENIORITY_RANK[c["seniority"]] for c in pool], dtype=float)
            primary = pool[int(rng.choice(len(pool), p=w / w.sum()))]
            if day_of(primary["created_at"]) >= created:
                primary["created_at"] = at(max(acc_day + 1, created - int(rng.integers(1, 21))))

            opps.append({
                "key": len(opps), "account_key": acc["key"], "primary_contact_key": primary["key"],
                "stage": stage, "amount": amount, "created_at": at(created),
                "close_day": close_day, "closed_lost_reason": reason, "competitor": competitor,
                "segment": seg,
            })
    return opps


def set_lifecycle(accounts, opps):
    by_acc: dict[int, list[dict]] = {}
    for o in opps:
        by_acc.setdefault(o["account_key"], []).append(o)
    for acc in accounts:
        mine = by_acc.get(acc["key"], [])
        wins = [o for o in mine if o["stage"] == "Closed Won"]
        if wins:
            last_win = max(o["close_day"] for o in wins)
            open_now = any(not o["stage"].startswith("Closed") for o in mine)
            churned = not open_now and END_DAY - last_win > 180 and rng.random() < 0.15
            acc["lifecycle_stage"] = "churned" if churned else "customer"
        elif any(not o["stage"].startswith("Closed") for o in mine):
            acc["lifecycle_stage"] = "open_opp"
        elif mine:
            acc["lifecycle_stage"] = "closed_lost"


# ---------------------------------------------------------------------------
# Call notes
# ---------------------------------------------------------------------------
OPENERS = [
    "Spoke with {name}, {title}, about how {company} handles AP today.",
    "{name} ({title}) walked us through their invoice process end to end.",
    "Call with {name} and two people from the AP team at {company}.",
    "Checked in with {name}, {title}, on where things stand.",
    "{name} brought their AP lead onto the call to go through approvals.",
]
VOLUME = [
    "They process about {inv:,} invoices a month across {ent} entities.",
    "AP is {fte} people handling roughly {inv:,} invoices a month.",
    "Invoice volume is around {inv:,} a month and growing.",
]
PAIN_LINES = [
    "Biggest frustration is {pain}.",
    "{Pain} came up several times; it costs them days at month-end.",
    "The team said {pain} is the main reason they started looking.",
]
ERP_LINES = [
    "Everything runs through {erp}, so they want approved bills to sync back without re-keying.",
    "They're on {erp} and asked detailed questions about the sync.",
    "{erp} is the system of record; IT wants to see the integration before going further.",
]
ERP_UNKNOWN_LINES = [
    "They haven't said which ERP they use yet.",
    "Still unclear what accounting system sits underneath; need to confirm.",
]
STAGE_LINES = {
    "Discovery": ["Early days: they are scoping the problem, not shopping yet.",
                  "No budget set yet, but finance leadership wants options this quarter."],
    "Evaluation": ["They asked for a sandbox to test their approval chains.",
                   "Demoed approval routing and invoice capture; the AP team reacted well."],
    "Proposal": ["Walked through pricing for {appr} approvers.",
                 "Sent the proposal; they want a phased rollout by entity."],
    "Negotiation": ["Procurement is reviewing our MSA redlines.",
                    "Down to contract terms; they asked for a multi-year discount."],
}
OUTCOME_LINES = {
    "Closed Won": ["They signed; kickoff is being scheduled with their finance systems admin.",
                   "Verbal yes from finance leadership; paperwork is with legal."],
    "Price": ["Budget came in well under our proposal and they couldn't close the gap.",
              "They liked the product but said the price was hard to justify at their volume."],
    "Timing": ["They're pausing until after their audit and asked us to circle back next quarter.",
               "A reorg froze new software spend for now."],
    "No decision": ["The project lost its sponsor and nobody picked it up.",
                    "No clear owner on their side; the evaluation stalled."],
    "Competitor": ["They chose {comp}, citing an existing relationship."],
    "Missing feature": ["They need {feature}, which we don't support yet."],
}
COMPETITOR_LINES = ["They're also talking to {comp}.",
                    "{comp} is in the deal; they liked its approval screens."]
NEXT_STEPS = {
    "Discovery": ["Book a demo with the Controller", "Send AP automation overview and case study",
                  "Get invoice volume and entity count by email"],
    "Evaluation": ["Send sandbox invite and schedule a technical review",
                   "Intro call with their IT lead about the ERP integration",
                   "Share ROI model by Friday"],
    "Proposal": ["Revise proposal with phased pricing", "Set up a reference call with a similar customer",
                 "Walk the CFO through the business case"],
    "Negotiation": ["Send redlined MSA back to procurement", "Confirm signature date and kickoff week",
                    "Get security questionnaire signed off"],
    "Closed Won": ["Hand off to onboarding", "Schedule implementation kickoff"],
    "Closed Lost": ["Check back next quarter", "Add to nurture sequence", "None; opportunity closed"],
}


def build_call_notes(opps, accounts, contacts) -> list[dict]:
    acc_by_key = {a["key"]: a for a in accounts}
    con_by_key = {c["key"]: c for c in contacts}
    eligible = [o for o in opps if min(o["close_day"], END_DAY) - day_of(o["created_at"]) >= 10]
    w = np.array([1.0 if o["stage"] == "Discovery" else 2.0 for o in eligible])
    first = rng.choice(len(eligible), size=min(230, len(eligible)), replace=False, p=w / w.sum())
    extra = rng.choice(first, size=N_CALL_NOTES - len(first), replace=True)
    plan = list(first) + list(extra)

    notes = []
    for idx in plan:
        o = eligible[int(idx)]
        acc, primary = acc_by_key[o["account_key"]], con_by_key[o["primary_contact_key"]]
        start, end = day_of(o["created_at"]), min(o["close_day"], END_DAY)
        d = uniform_day(start + 1, end)
        frac = (d - start) / max(1, o["close_day"] - start)
        closed = o["stage"].startswith("Closed")
        if closed and frac > 0.8:
            phase = o["stage"]
        else:
            phase = ("Discovery" if frac < 0.25 else "Evaluation" if frac < 0.5
                     else "Proposal" if frac < 0.75 else "Negotiation")
        fields = {
            "name": primary["first_name"], "title": primary["title"],
            "company": re.sub(r"( Inc\.| LLC| Co\.)$", "", acc["name"]),
            "inv": int(rng.integers(4, 60)) * 100 * (3 if acc["segment"] == "Enterprise" else 1),
            "ent": int(rng.integers(2, 9)), "fte": int(rng.integers(2, 12)),
            "erp": acc["erp_system"], "appr": int(rng.integers(5, 80)),
            "comp": o["competitor"] or pick(COMPETITORS), "feature": pick(MISSING_FEATURES),
        }
        pains = list(rng.choice(PAINS, size=int(rng.integers(1, 4)), replace=False))
        fields["pain"], fields["Pain"] = pains[0], pains[0][0].upper() + pains[0][1:]

        if phase == "Closed Won":
            stage_line, steps_key = pick(OUTCOME_LINES["Closed Won"]), "Closed Won"
        elif phase == "Closed Lost":
            stage_line, steps_key = pick(OUTCOME_LINES[o["closed_lost_reason"]]), "Closed Lost"
        else:
            stage_line, steps_key = pick(STAGE_LINES[phase]), phase
        erp_line = pick(ERP_UNKNOWN_LINES) if acc["erp_system"] == "Unknown" else pick(ERP_LINES)
        middle = [pick(VOLUME), pick(PAIN_LINES), erp_line]
        if o["competitor"] and phase != "Closed Lost":
            middle.append(pick(COMPETITOR_LINES))
        k = int(rng.integers(0, 3))  # 0-2 middle sentences -> 2-4 sentences total
        chosen = [middle[i] for i in sorted(rng.choice(len(middle), size=k, replace=False))]
        sentences = [pick(OPENERS)] + chosen + [stage_line]
        notes.append({
            "opp_key": o["key"], "account_key": acc["key"], "occurred_at": at(d),
            "summary": " ".join(s.format(**fields) for s in sentences),
            "pains": "; ".join(pains),
            "next_steps": pick(NEXT_STEPS[steps_key]),
            "contact_key": primary["key"],
        })
    return notes


# ---------------------------------------------------------------------------
# Activities
# ---------------------------------------------------------------------------
def build_activities(accounts, contacts, opps, signals, notes) -> list[dict]:
    contacts_by_acc: dict[int, list[dict]] = {}
    for c in contacts:
        contacts_by_acc.setdefault(c["account_key"], []).append(c)
    con_by_key = {c["key"]: c for c in contacts}

    def contact_on(acc_key: int, day: int, prefer: int | None = None):
        if prefer is not None and rng.random() < 0.5 and day_of(con_by_key[prefer]["created_at"]) < day:
            return prefer
        pool = [c["key"] for c in contacts_by_acc.get(acc_key, []) if day_of(c["created_at"]) < day]
        return pick(pool) if pool else None

    acts = []

    def add(acc_key, contact_key, act_type, day):
        if contact_key is None and act_type != "web_visit":
            act_type = "web_visit"
        acts.append({"account_key": acc_key, "contact_key": contact_key,
                     "activity_type": act_type, "occurred_at": at(day)})

    acc_by_key = {a["key"]: a for a in accounts}
    for o in opps:
        acc_day = day_of(acc_by_key[o["account_key"]]["created_at"])
        start = max(acc_day + 1, day_of(o["created_at"]) - 21)
        end = min(o["close_day"], END_DAY)
        n = int(np.clip(rng.poisson((end - start) / 4.5), 4, 45))
        for _ in range(n):
            d = uniform_day(start, end)
            t = wpick(OPP_ACTIVITY_MIX)
            add(o["account_key"], contact_on(o["account_key"], d, o["primary_contact_key"]), t, d)

    for s in signals:
        if s["signal_type"] in ("intent_spike", "competitor_review"):
            for _ in range(int(rng.integers(1, 4))):
                acc_day = day_of(acc_by_key[s["account_key"]]["created_at"]) + 1
                d = int(np.clip(s["day"] + rng.integers(-5, 6), acc_day, END_DAY))
                acts.append({"account_key": s["account_key"], "contact_key": None,
                             "activity_type": "web_visit", "occurred_at": at(d)})

    for note in notes:
        acts.append({"account_key": note["account_key"], "contact_key": note["contact_key"],
                     "activity_type": "call", "occurred_at": note["occurred_at"]})

    remaining = N_ACTIVITIES - len(acts)
    if remaining < 0:
        raise SystemExit(f"Too many opp/signal activities ({len(acts)}); lower the per-opp rate.")
    lifetimes = np.array([END_DAY - day_of(a["created_at"]) + 1 for a in accounts], dtype=float)
    counts = rng.multinomial(remaining, lifetimes / lifetimes.sum())
    for acc, n in zip(accounts, counts):
        acc_day = day_of(acc["created_at"])
        for _ in range(int(n)):
            d = uniform_day(acc_day + 1, END_DAY)
            t = wpick(BACKGROUND_ACTIVITY_MIX)
            add(acc["key"], None if t == "web_visit" else contact_on(acc["key"], d), t, d)
    return acts


# ---------------------------------------------------------------------------
# Injected mess
# ---------------------------------------------------------------------------
def add_duplicate_accounts(accounts, contacts) -> None:
    emails = {c["email"] for c in contacts}
    contacts_by_acc: dict[int, list[dict]] = {}
    for c in contacts:
        contacts_by_acc.setdefault(c["account_key"], []).append(c)
    originals = rng.choice(N_ACCOUNTS, size=N_DUPLICATE_ACCOUNTS, replace=False)
    for i, orig_idx in enumerate(originals):
        orig = accounts[int(orig_idx)]
        name = orig["base_name"] if orig["name"] != orig["base_name"] else orig["base_name"] + pick([" Inc.", " Inc", " LLC"])
        if rng.random() < 0.3:
            name = name.upper()
        style = i % 3
        if style == 0:
            domain = "www." + orig["domain"]
        elif style == 1:
            domain = orig["domain"].upper()
        else:
            domain = "WWW." + orig["domain"]
        created_day = uniform_day(day_of(orig["created_at"]) + 30, END_DAY)
        dupe = {**orig, "key": len(accounts), "name": name, "domain": domain,
                "owner": pick(sum(OWNERS_BY_SEGMENT.values(), [])),
                "lifecycle_stage": "prospect", "created_at": at(created_day),
                "dupe_of": orig["key"]}
        accounts.append(dupe)
        # The same person often ends up on both records, plus maybe a new one.
        src = pick(contacts_by_acc[orig["key"]])
        contacts.append({**src, "key": len(contacts), "account_key": dupe["key"],
                         "created_at": at(created_day + 1)})
        if rng.random() < 0.6:
            title = wpick({t[0]: t[3] for t in TITLES})
            info = next(t for t in TITLES if t[0] == title)
            first, last = pick(FIRST_NAMES), pick(LAST_NAMES)
            contacts.append({
                "key": len(contacts), "account_key": dupe["key"], "first_name": first,
                "last_name": last, "title": title, "department": info[1], "seniority": info[2],
                "email": person_email(first, last, orig["domain"], emails),
                "created_at": at(created_day + 1),
            })


def add_orphan_contacts(contacts, n_orphans: int, valid_ids: set[str]) -> None:
    emails = {c["email"] for c in contacts}
    candidates = [f"ACC-{i:04d}" for i in range(401, 600) if f"ACC-{i:04d}" not in valid_ids]
    for _ in range(n_orphans):
        title = wpick({t[0]: t[3] for t in TITLES})
        info = next(t for t in TITLES if t[0] == title)
        first, last = pick(FIRST_NAMES), pick(LAST_NAMES)
        domain = slug(pick(NAME_PREFIXES)) + pick(["group", "co", "hq", "corp"]) + ".example"
        contacts.append({
            "key": len(contacts), "account_key": None, "account_id_override": pick(candidates),
            "first_name": first, "last_name": last, "title": title,
            "department": info[1], "seniority": info[2],
            "email": person_email(first, last, domain, emails),
            "created_at": at(uniform_day(0, END_DAY)),
        })


def uppercase_email(email: str) -> str:
    local, domain = email.split("@")
    style = int(rng.integers(3))
    if style == 0:
        return "@".join([".".join(p.capitalize() for p in local.split(".")), domain])
    if style == 1:
        return email.upper()
    return "@".join([local, domain.capitalize()])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def fmt(dt) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S") if isinstance(dt, datetime) else ""


def main() -> None:
    accounts = build_accounts()
    contacts = build_contacts(accounts)
    signals, episodes = build_signals(accounts)
    opps = build_opportunities(accounts, contacts, episodes)
    set_lifecycle(accounts, opps)
    notes = build_call_notes(opps, accounts, contacts)
    acts = build_activities(accounts, contacts, opps, signals, notes)

    last_activity: dict[int, datetime] = {}
    for a in acts:
        k = a["contact_key"]
        if k is not None and (k not in last_activity or a["occurred_at"] > last_activity[k]):
            last_activity[k] = a["occurred_at"]

    # --- mess -------------------------------------------------------------
    add_duplicate_accounts(accounts, contacts)

    # IDs follow creation order, like a CRM's auto-increment.
    accounts.sort(key=lambda a: a["created_at"])
    acc_id = {a["key"]: f"ACC-{i:04d}" for i, a in enumerate(accounts, 1)}

    n_orphans = round(ORPHAN_CONTACT_RATE * len(contacts) / (1 - ORPHAN_CONTACT_RATE))
    add_orphan_contacts(contacts, n_orphans, set(acc_id.values()))

    n_missing = round(MISSING_TITLE_RATE * len(contacts))
    for i in rng.choice(len(contacts), size=n_missing, replace=False):
        contacts[int(i)]["title"] = ""
    n_upper = round(UPPERCASE_EMAIL_RATE * len(contacts))
    for i in rng.choice(len(contacts), size=n_upper, replace=False):
        contacts[int(i)]["email"] = uppercase_email(contacts[int(i)]["email"])

    contacts.sort(key=lambda c: c["created_at"])
    con_id = {c["key"]: f"CON-{i:05d}" for i, c in enumerate(contacts, 1)}
    opps.sort(key=lambda o: o["created_at"])
    opp_id = {o["key"]: f"OPP-{i:04d}" for i, o in enumerate(opps, 1)}
    signals.sort(key=lambda s: s["detected_at"])
    notes.sort(key=lambda n: n["occurred_at"])
    acts.sort(key=lambda a: a["occurred_at"])

    # A few activities get a year typo, landing in the future.
    in_2026 = [i for i, a in enumerate(acts) if a["occurred_at"].year == 2026]
    for i in rng.choice(in_2026, size=N_FUTURE_ACTIVITIES, replace=False):
        a = acts[int(i)]
        a["occurred_at"] = a["occurred_at"].replace(year=2027)

    # --- tables -------------------------------------------------------------
    tables = {
        "accounts": pd.DataFrame([{
            "account_id": acc_id[a["key"]], "name": a["name"], "domain": a["domain"],
            "industry": a["industry"], "employee_count": a["employee_count"],
            "hq_country": a["hq_country"], "hq_state": a["hq_state"],
            "erp_system": a["erp_system"], "segment": a["segment"], "owner": a["owner"],
            "lifecycle_stage": a["lifecycle_stage"], "created_at": fmt(a["created_at"]),
        } for a in accounts]),
        "contacts": pd.DataFrame([{
            "contact_id": con_id[c["key"]],
            "account_id": c.get("account_id_override") or acc_id[c["account_key"]],
            "first_name": c["first_name"], "last_name": c["last_name"], "title": c["title"],
            "department": c["department"], "seniority": c["seniority"], "email": c["email"],
            "created_at": fmt(c["created_at"]), "last_activity_at": fmt(last_activity.get(c["key"])),
        } for c in contacts]),
        "opportunities": pd.DataFrame([{
            "opp_id": opp_id[o["key"]], "account_id": acc_id[o["account_key"]],
            "primary_contact_id": con_id[o["primary_contact_key"]], "stage": o["stage"],
            "amount": o["amount"], "created_at": fmt(o["created_at"]),
            "close_date": (START + timedelta(days=o["close_day"])).strftime("%Y-%m-%d"),
            "closed_lost_reason": o["closed_lost_reason"], "competitor": o["competitor"],
        } for o in opps]),
        "activities": pd.DataFrame([{
            "activity_id": f"ACT-{i:06d}", "account_id": acc_id[a["account_key"]],
            "contact_id": con_id[a["contact_key"]] if a["contact_key"] is not None else "",
            "activity_type": a["activity_type"], "occurred_at": fmt(a["occurred_at"]),
        } for i, a in enumerate(acts, 1)]),
        "signals": pd.DataFrame([{
            "signal_id": f"SIG-{i:05d}", "account_id": acc_id[s["account_key"]],
            "signal_type": s["signal_type"], "detected_at": fmt(s["detected_at"]),
            "strength": s["strength"], "detail": s["detail"],
        } for i, s in enumerate(signals, 1)]),
        "call_notes": pd.DataFrame([{
            "call_id": f"CALL-{i:04d}", "opp_id": opp_id[n["opp_key"]],
            "account_id": acc_id[n["account_key"]], "occurred_at": fmt(n["occurred_at"]),
            "summary": n["summary"], "pains": n["pains"], "next_steps": n["next_steps"],
        } for i, n in enumerate(notes, 1)]),
    }

    DATA.mkdir(exist_ok=True)
    db_path = DATA / "gtm.duckdb"
    db_path.unlink(missing_ok=True)
    con = duckdb.connect(str(db_path))
    for name, df in tables.items():
        path = DATA / f"{name}.csv"
        df.to_csv(path, index=False)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_csv('{path}', header=true)")
        print(f"{name:14s} {len(df):>6,} rows  -> {path.relative_to(Path(__file__).parent)}")
    con.close()
    total_mb = sum((DATA / f"{n}.csv").stat().st_size for n in tables) / 1e6
    print(f"CSV total: {total_mb:.2f} MB; DuckDB: {db_path.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
