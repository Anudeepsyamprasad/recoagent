"""Tests for the Olist converter, the split-payment rule on real-shaped data, and review."""

import csv
import json

from data.import_olist import convert, order_ref, sample, to_minor_units
from recoagent.cli import run_pipeline
from recoagent.ingest import load_dataset
from recoagent.llm import LLMResponse
from recoagent.matcher import run_matcher
from recoagent.review import export, report, summarize

ORDERS = ["order_id", "customer_id", "order_status", "order_purchase_timestamp",
          "order_approved_at"]
ITEMS = ["order_id", "price", "freight_value"]
PAYS = ["order_id", "payment_sequential", "payment_type", "payment_installments",
        "payment_value"]

# order id -> (status, [(price, freight)], [(seq, type, value)])
CASES = {
    "a" * 32: ("delivered", [("50.00", "7.68")], [("1", "credit_card", "57.68")]),  # clean
    "b" * 32: ("delivered", [("50.00", "7.68")], [("1", "credit_card", "61.70")]),  # overpaid
    "c" * 32: ("delivered", [("90.00", "10.00")],
               [("1", "credit_card", "60.00"), ("2", "voucher", "40.00")]),       # split
    "d" * 32: ("canceled", [("20.00", "5.00")], [("1", "boleto", "25.00")]),       # cancelled
    "e" * 32: ("delivered", [("30.00", "0.00")], []),                              # no payment
    "f" * 32: ("unavailable", [], [("1", "credit_card", "10.00")]),                # no items
    "0" * 32: ("delivered", [("10.00", "0.00")],
               [("1", "credit_card", "10.00"), ("2", "not_defined", "0.00")]),    # junk row
}


def write_raw(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()

    def w(name, fields, rows):
        with (raw / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(fields)
            writer.writerows(rows)

    w("olist_orders_dataset.csv", ORDERS,
      [[oid, f"cust{oid[:4]}", st, "2017-10-02 10:56:33", "2017-10-02 11:07:15"]
       for oid, (st, _, _) in CASES.items()])
    w("olist_order_items_dataset.csv", ITEMS,
      [[oid, p, f] for oid, (_, items, _) in CASES.items() for p, f in items])
    w("olist_order_payments_dataset.csv", PAYS,
      [[oid, seq, t, "1", v] for oid, (_, _, pays) in CASES.items() for seq, t, v in pays])
    return raw


def test_money_is_converted_to_exact_minor_units():
    assert to_minor_units("61.70") == 6170
    assert to_minor_units("0.29") == 29  # 0.29 * 100 is 28.999... as a float: must round


def test_convert_writes_recoagent_format_and_counts_what_it_skipped(tmp_path):
    out = tmp_path / "out"
    stats = convert(write_raw(tmp_path), out)
    assert stats["orders_written"] == 6 and stats["orders_skipped_no_items"] == 1
    assert stats["payments_skipped_order_has_no_items"] == 1
    assert stats["payments_skipped_zero_or_undefined"] == 1
    assert not (out / "refunds.csv").exists() and not (out / "settlements.csv").exists()
    ds = load_dataset(out)
    assert not ds.refunds_available and not ds.settlements_available
    split = ds.order_by_ref[order_ref("c" * 32)]
    assert split.amount_paise == 10_000 and split.currency == "BRL"
    assert {p.method.value for p in ds.payments_by_order_id[split.razorpay_order_id]} == {
        "card", "wallet"}


def test_matcher_on_real_shaped_data(tmp_path):
    out = tmp_path / "out"
    convert(write_raw(tmp_path), out)
    result = run_matcher(load_dataset(out))
    signals = {e.key: e.signals for e in result.exceptions}
    assert order_ref("a" * 32) in result.matched_order_refs
    assert order_ref("c" * 32) in result.matched_order_refs  # split payment is not a duplicate
    assert signals[order_ref("b" * 32)] == ["amount_differs:order=5768,paid=6170"]
    assert signals[order_ref("d" * 32)] == ["captured_payment_but_store_status_is_cancelled"]
    assert signals[order_ref("e" * 32)] == ["no_captured_payment"]
    assert all(e.currency == "BRL" for e in result.exceptions)
    assert not any("settlement" in s or "refund" in s for ss in signals.values() for s in ss)


def test_sample_is_repeatable_and_keeps_the_chosen_exceptions(tmp_path):
    full = tmp_path / "out"
    convert(write_raw(tmp_path), full)
    a = sample(full, tmp_path / "s1", n_exceptions=2, n_clean=1, n_split=1, seed=3)
    b = sample(full, tmp_path / "s2", n_exceptions=2, n_clean=1, n_split=1, seed=3)
    assert a["sample"] == b["sample"]
    assert (tmp_path / "s1" / "orders.csv").read_text() == (tmp_path / "s2" / "orders.csv").read_text()
    again = run_matcher(load_dataset(tmp_path / "s1"))
    assert len(again.exceptions) == 2 and a["full_dataset"]["matched_split_payments"] == 1


class NeedsHumanLLM:
    """Pretend model that always asks for a human (enough to exercise the review tool)."""
    model = "claude-haiku-5-5"
    total_cost_usd = live_cost_usd = 0.0
    live_calls = 0

    def create(self, *, system, tools, messages, max_tokens=4096):
        assert "currency: BRL" in messages[0]["content"]  # real data says its currency
        finding = {"category": "NEEDS_HUMAN", "confidence": 0.5, "evidence": ["no refund data"],
                   "root_cause": "cannot verify", "risk_level": "high",
                   "proposed_action": {"type": "NO_ACTION"}}
        block = {"type": "tool_use", "id": "t1", "name": "submit_finding", "input": finding}
        return LLMResponse(content=[block], stop_reason="tool_use", input_tokens=10,
                           output_tokens=5, model=self.model, cost_usd=0.0)


def test_review_export_and_report(tmp_path):
    full = tmp_path / "out"
    convert(write_raw(tmp_path), full)
    sample(full, tmp_path / "s", n_exceptions=3, n_clean=1, n_split=1, seed=1)
    summary = run_pipeline(tmp_path / "s", NeedsHumanLLM(), tmp_path / "runs", run_id="r1")
    csv_path = tmp_path / "review.csv"
    assert export(summary["run_dir"], csv_path) == 3
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    rows[0]["verdict"], rows[1]["verdict"], rows[2]["verdict"] = "right", "Wrong", "maybe"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    s = summarize(rows)
    assert s["reviewed"] == 2 and s["invalid"] == 1
    md = report(summary["run_dir"], csv_path, tmp_path / "s" / "sample_info.json",
                tmp_path / "real.md").read_text(encoding="utf-8")
    assert "Reviewed: 2 of 3" in md and "Right: 1   Wrong: 1" in md
    assert "Olist" in md and json.loads((tmp_path / "s" / "sample_info.json").read_text())
