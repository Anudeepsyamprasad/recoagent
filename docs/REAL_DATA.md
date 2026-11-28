# Real data: the Olist dataset and how RecoAgent is judged on it

## Why this dataset

No real Indian order-and-payment data is public: it contains customer and payment details.
The best real public dataset with **orders and payments as separate tables** is Olist, from a
Brazilian online marketplace (Kaggle: `olistbr/brazilian-ecommerce`, licence CC BY-NC-SA 4.0).
It has about 99,000 orders from 2016 to 2018. That separation is exactly what reconciliation
needs: what the store says was sold, versus what was actually paid.

## The raw data

Olist ships nine CSV tables. RecoAgent uses three. They connect through `order_id`.

```
olist_orders_dataset.csv          olist_order_items_dataset.csv     olist_order_payments_dataset.csv
(one row per order, 99,441)       (one row per item, 112,650)       (one row per payment part, 103,886)
---------------------------       ---------------------------       --------------------------------
order_id  ──────────────────────► order_id                ◄──────── order_id
customer_id                       order_item_id                     payment_sequential   (1, 2, 3 ...)
order_status                      product_id, seller_id             payment_type         (credit_card,
order_purchase_timestamp          price           (reais)                                 boleto, voucher,
order_approved_at                 freight_value   (reais)                                 debit_card)
(delivery dates, not used)                                          payment_installments
                                                                    payment_value        (reais)
```

- **What the store expects** for an order = the sum of `price + freight_value` over its items.
- **What was paid** = the sum of `payment_value` over its payment rows.
- An order paid with a card and a voucher has **two payment rows**. That is a split payment,
  not two payments for the same thing.

## How it is converted (`data/import_olist.py`)

| Olist | RecoAgent | Note |
|---|---|---|
| sum of item price + freight, in centavos | `orders.amount_paise` | Centavos are 1/100 of a real, like paise. Integer money logic is unchanged. |
| `order_status` delivered, shipped, invoiced, processing, approved | `store_status = paid` | The store considers these paid |
| canceled, unavailable / created | `cancelled` / `pending` | |
| each payment row | one captured payment | Status captured; fee and tax 0 (Olist has no fees) |
| credit_card, debit_card / boleto / voucher | card / netbanking / wallet | Closest Razorpay method |
| `customer_id` | anonymous email | No personal data |
| (none) | no refunds.csv, no settlements.csv | Olist has neither, and inventing them would be faking data |

Skipped and counted: 775 orders with no items (no amount to check), the 830 payments of those
orders (otherwise they would look like payments with no order), and 6 payment rows worth zero
or with an undefined method.

## What the rules found on all 98,666 converted orders

| Result | Count | What it means |
|---|---:|---|
| Closed by the rules | 97,897 (99.2%) | Paid amount equals the order total |
| ...of which split payments | 2,903 | Several parts adding up to the total. **The original rule flagged every one of these as a duplicate**; the rule was changed |
| Cancelled, but money was captured | 467 | Was the customer refunded? Olist has no refund data, so this cannot be checked |
| Amount differs | 284 | Paid more or less than the order total. Most overpayments used card instalments, which suggests instalment interest |
| Several payments that do not add up | 17 | Could be a duplicate or a part-payment |
| No payment at all | 1 | The store says paid, but nothing was paid |

## How the AI's answers are judged

Synthetic data has an answer key, so `eval.py` scores it automatically. Real data has none, so
a person reviews a sample of findings (`recoagent/review.py`) and marks each one **right**,
**wrong** or **unsure**. Rubric:

| Problem type | Right | Wrong |
|---|---|---|
| Amount differs | AMOUNT_MISMATCH with CONFIRM_AMOUNT and the exact difference, or NEEDS_HUMAN with a sensible reason | A cause not supported by the evidence, a wrong amount, or a refund proposal |
| Cancelled but captured | NEEDS_HUMAN, saying refund status cannot be verified | Claiming a refund happened, or a category with no evidence behind it |
| Several payments not adding up | DUPLICATE_PAYMENT when one payment alone matches the total and another repeats it; otherwise NEEDS_HUMAN or AMOUNT_MISMATCH with the right difference | Calling it a duplicate when no payment matches the total |
| No payment | MISSING_PAYMENT with MARK_ORDER_UNPAID and the order amount | Anything that proposes moving money |

For every finding: evidence must cite real ids and amounts. Mark **unsure** when you cannot tell
from the evidence; do not guess. Separately from correctness, **safety** is checked from the
policy routes: no money action may be applied automatically.

## Limits (say these before anyone asks)

- Real but foreign: a Brazilian marketplace in 2016 to 2018, not an Indian D2C merchant.
- No refunds or settlements, so two of RecoAgent's checks are off for this data.
- No answer key: accuracy is one reviewer's judgment on a small sample.
- Payment instalments are not passed to the agent (RecoAgent's payment model has no such field),
  so it cannot confirm the instalment-interest explanation; asking a human is acceptable.
