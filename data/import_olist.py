"""Convert the real Olist e-commerce dataset into RecoAgent's format, and pick a sample.

Olist is a real, anonymised Brazilian marketplace dataset (Kaggle: olistbr/brazilian-ecommerce,
licence CC BY-NC-SA 4.0). It has orders, order items and payments, but no refunds and no
bank settlements. See docs/REAL_DATA.md for the full explanation.

Usage (from the repo root):
    # 1. Convert every order (output is large, so it stays out of Git)
    python -m data.import_olist convert --raw data/olist_raw --out data/olist_full
    # 2. See what the rules find on all ~99,000 orders (free, no AI)
    python -m recoagent.cli match --data data/olist_full
    # 3. Pick a small, mixed, repeatable sample to investigate with the AI (committed)
    python -m data.import_olist sample --full data/olist_full --out data/olist

How the conversion works:
- Order amount = sum of (item price + delivery fee) for the order, in centavos.
  Centavos are 1/100 of a real, just as paise are 1/100 of a rupee, so all the integer
  money logic works unchanged. Currency is recorded as BRL.
- Each Olist payment row becomes one captured payment. Olist splits a purchase into several
  rows when the customer combined methods (for example card plus voucher).
- Olist status maps to the store status: delivered, shipped, invoiced, processing and
  approved mean the store considers it paid; canceled and unavailable mean cancelled;
  created means pending.
- Payment methods map to the closest Razorpay method: credit_card and debit_card to card,
  boleto (a bank payment slip) to netbanking, voucher to wallet.
- Emails are replaced with anonymous ids built from Olist's customer id.
- Olist timestamps are local Brazil time; they are stored as if UTC. Settlement timing is
  not checked for this data, so this does not affect any result.
- Skipped, and counted in source_stats.json: orders with no items (no amount to check),
  the payments of those orders (otherwise they would look like payments with no order),
  and payment rows worth zero or with an undefined method.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha1
from pathlib import Path

ORDER_FIELDS = ["order_ref", "razorpay_order_id", "customer_email", "amount_paise", "currency",
                "store_status", "created_at", "notes", "refunded_amount_paise"]
PAYMENT_FIELDS = ["id", "order_id", "amount", "currency", "status", "method", "captured",
                  "amount_refunded", "fee", "tax", "email", "created_at"]

STATUS_MAP = {
    "delivered": "paid", "shipped": "paid", "invoiced": "paid", "processing": "paid",
    "approved": "paid", "canceled": "cancelled", "unavailable": "cancelled",
    "created": "pending",
}
METHOD_MAP = {"credit_card": "card", "debit_card": "card", "boleto": "netbanking",
              "voucher": "wallet"}

ATTRIBUTION = ("Source: Olist, Brazilian E-Commerce Public Dataset "
               "(kaggle.com/datasets/olistbr/brazilian-ecommerce), CC BY-NC-SA 4.0. "
               "Converted to RecoAgent's format; emails replaced with anonymous ids.")


def to_minor_units(value: str) -> int:
    """'61.70' reais -> 6170 centavos. Round, never truncate, to avoid float drift."""
    return round(float(value) * 100)


def to_unix(ts: str) -> int:
    return int(datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC).timestamp())


def order_ref(olist_order_id: str) -> str:
    return "OL-" + olist_order_id[:10].upper()


def razorpay_style_order_id(olist_order_id: str) -> str:
    return "order_" + olist_order_id[:16]


def payment_id(olist_order_id: str, sequential: str) -> str:
    return "pay_" + sha1(f"{olist_order_id}:{sequential}".encode()).hexdigest()[:14]


def anon_email(customer_id: str) -> str:
    return f"{customer_id[:12]}@customer.olist"


def _read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def convert(raw: Path | str, out: Path | str) -> dict:
    """Convert Olist's orders, items and payments files. Returns the counts it wrote."""
    raw, out = Path(raw), Path(out)
    orders = _read(raw / "olist_orders_dataset.csv")
    items = _read(raw / "olist_order_items_dataset.csv")
    payments = _read(raw / "olist_order_payments_dataset.csv")

    amount = defaultdict(int)
    for it in items:
        amount[it["order_id"]] += to_minor_units(it["price"]) + to_minor_units(it["freight_value"])

    stats = Counter()
    order_rows, customer = [], {}
    for o in orders:
        oid = o["order_id"]
        customer[oid] = o["customer_id"]
        if amount[oid] <= 0:
            stats["orders_skipped_no_items"] += 1
            continue
        order_rows.append({
            "order_ref": order_ref(oid), "razorpay_order_id": razorpay_style_order_id(oid),
            "customer_email": anon_email(o["customer_id"]), "amount_paise": amount[oid],
            "currency": "BRL", "store_status": STATUS_MAP[o["order_status"]],
            "created_at": datetime.fromtimestamp(to_unix(o["order_purchase_timestamp"]), UTC)
            .strftime("%Y-%m-%dT%H:%M:%SZ"),
            "notes": "", "refunded_amount_paise": 0,
        })
        stats["orders_written"] += 1

    approved = {o["order_id"]: (o["order_approved_at"] or o["order_purchase_timestamp"])
                for o in orders}
    payment_rows = []
    for p in payments:
        oid = p["order_id"]
        if amount[oid] <= 0:
            # Its order was skipped (no items). Keeping the payment would wrongly make it
            # look like a payment with no order at all.
            stats["payments_skipped_order_has_no_items"] += 1
            continue
        value = to_minor_units(p["payment_value"])
        if value <= 0 or p["payment_type"] not in METHOD_MAP:
            stats["payments_skipped_zero_or_undefined"] += 1
            continue
        payment_rows.append({
            "id": payment_id(oid, p["payment_sequential"]),
            "order_id": razorpay_style_order_id(oid), "amount": value, "currency": "BRL",
            "status": "captured", "method": METHOD_MAP[p["payment_type"]], "captured": True,
            "amount_refunded": 0, "fee": 0, "tax": 0,
            "email": anon_email(customer.get(oid, "unknown")),
            "created_at": to_unix(approved.get(oid) or "2018-01-01 00:00:00"),
        })
        stats["payments_written"] += 1

    order_rows.sort(key=lambda r: r["order_ref"])
    payment_rows.sort(key=lambda r: r["id"])
    _write(out / "orders.csv", ORDER_FIELDS, order_rows)
    _write(out / "payments.csv", PAYMENT_FIELDS, payment_rows)
    # No refunds.csv and no settlements.csv on purpose: Olist has neither, and inventing
    # them would be faking data. The matcher skips those checks when the files are absent.
    summary = {"source": ATTRIBUTION, "raw_orders": len(orders), "raw_payments": len(payments),
               **dict(stats)}
    (out / "source_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def signal_family(signal: str) -> str:
    """'amount_differs:order=1,paid=2' -> 'amount_differs'."""
    return signal.split(":")[0]


def sample(full: Path | str, out: Path | str, n_exceptions: int = 50, n_clean: int = 150,
           n_split: int = 30, seed: int = 1) -> dict:
    """Pick a small, repeatable sample: exceptions spread across problem types, plus clean
    orders (some of them split payments, to show the matcher closes those correctly)."""
    from recoagent.ingest import load_dataset
    from recoagent.matcher import run_matcher

    full, out = Path(full), Path(out)
    ds = load_dataset(full)
    result = run_matcher(ds)
    rng = random.Random(seed)

    by_family: dict[str, list[str]] = defaultdict(list)
    for exc in result.exceptions:
        by_family[signal_family(exc.signals[0])].append(exc.key)
    families = sorted(by_family)
    for fam in families:
        rng.shuffle(by_family[fam])

    # Round-robin across problem types, so rare types are not drowned out by common ones.
    chosen: list[str] = []
    while len(chosen) < n_exceptions and any(by_family[f] for f in families):
        for fam in families:
            if by_family[fam] and len(chosen) < n_exceptions:
                chosen.append(by_family[fam].pop())

    split = [ref for ref in result.matched_order_refs
             if len(ds.payments_by_order_id.get(ds.order_by_ref[ref].razorpay_order_id, [])) > 1]
    split_set = set(split)
    single = [ref for ref in result.matched_order_refs if ref not in split_set]
    rng.shuffle(split)
    rng.shuffle(single)
    clean = split[:n_split] + single[: n_clean - min(n_split, len(split))]

    keep = set(chosen) | set(clean)
    orders = [o for o in ds.orders if o.order_ref in keep]
    rzp_ids = {o.razorpay_order_id for o in orders}
    pays = [p for p in ds.payments if p.order_id in rzp_ids]
    _write(out / "orders.csv", ORDER_FIELDS, [o.model_dump(mode="json") for o in orders])
    _write(out / "payments.csv", PAYMENT_FIELDS, [p.model_dump(mode="json") for p in pays])

    full_counts = Counter(signal_family(e.signals[0]) for e in result.exceptions)
    sample_counts = Counter()
    chosen_set = set(chosen)
    for exc in result.exceptions:
        if exc.key in chosen_set:
            sample_counts[signal_family(exc.signals[0])] += 1
    info = {
        "source": ATTRIBUTION,
        "full_dataset": {"orders": len(ds.orders), "payments": len(ds.payments),
                         "matched": len(result.matched_order_refs),
                         "exceptions": len(result.exceptions),
                         "matched_split_payments": len(split),
                         "exceptions_by_type": dict(sorted(full_counts.items()))},
        "sample": {"seed": seed, "orders": len(orders), "payments": len(pays),
                   "exceptions": len(chosen), "clean_orders": len(clean),
                   "clean_split_payments": min(n_split, len(split)),
                   "exceptions_by_type": dict(sorted(sample_counts.items()))},
    }
    stats_path = full / "source_stats.json"
    if stats_path.exists():
        info["conversion"] = json.loads(stats_path.read_text(encoding="utf-8"))
    (out / "sample_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="data.import_olist")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="convert the raw Olist files")
    c.add_argument("--raw", default="data/olist_raw")
    c.add_argument("--out", default="data/olist_full")
    s = sub.add_parser("sample", help="pick a small mixed sample for the AI run")
    s.add_argument("--full", default="data/olist_full")
    s.add_argument("--out", default="data/olist")
    s.add_argument("--exceptions", type=int, default=50)
    s.add_argument("--clean", type=int, default=150)
    s.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if args.cmd == "convert":
        print(json.dumps(convert(args.raw, args.out), indent=2))
    else:
        info = sample(args.full, args.out, args.exceptions, args.clean, seed=args.seed)
        print(json.dumps(info["full_dataset"], indent=2))
        print(json.dumps(info["sample"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
