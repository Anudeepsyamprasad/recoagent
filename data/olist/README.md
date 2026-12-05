# Olist sample (real data)

200 orders (50 exceptions and 150 clean orders, 30 of them split payments) picked with
`python -m data.import_olist sample --seed 1` from the full conversion of the Olist dataset.

Source: Olist, Brazilian E-Commerce Public Dataset
(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), licensed CC BY-NC-SA 4.0.
This sample is a converted subset of that dataset and is shared under the same licence
(attribution, non-commercial, share-alike). Customer emails were replaced with anonymous ids.

There is no refunds.csv or settlements.csv because Olist has no such data. See
docs/REAL_DATA.md for the structure of the raw data and how results are judged.
