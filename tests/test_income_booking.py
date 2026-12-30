import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import coupon_manager
import dividend_manager
import fund_manager as fm

COLS = ["date", "transaction_type", "isin", "name", "macro_class", "quantity", "price",
        "currency", "fx_rate", "fees", "notes", "sector", "asset_sub_type"]


def tx(date, kind, isin, qty, price=10.0, name="Titolo", notes=""):
    return dict(zip(COLS, [date, kind, isin, name, "Equity", qty, price, "EUR", 1.0, 0.0, notes, "Tech", "Stock"]))


class IncomeBookingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for target, value in [
            ("fund_manager.DATA_DIR", self.dir),
            ("fund_manager.TRANSACTIONS_FILE", self.dir / "tx.csv"),
            ("fund_manager.NAV_HISTORY_FILE", self.dir / "nav.csv"),
            ("fund_manager.ISIN_MAP_FILE", self.dir / "map.json"),
            ("coupon_manager.COUPONS_FILE", self.dir / "coupons.json"),
            ("dividend_manager.CONFIG_FILE", self.dir / "dividends.json"),
            ("fund_manager._sync_to_github", lambda *a, **k: None),
        ]:
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        (self.dir / "map.json").write_text(json.dumps({"AAA": "AAA.MI", "ACC": "ACC.MI"}))
        pd.DataFrame({"date": ["2026-05-15", "2026-05-18", "2026-05-19"], "nav": [1000, 990, 995.5],
                      "benchmark": [100, 101, 102]}).to_csv(self.dir / "nav.csv", index=False)

    def write_tx(self, *rows):
        pd.DataFrame(rows, columns=COLS).to_csv(self.dir / "tx.csv", index=False)

    def run_dividends(self, amounts, currency="EUR", fx=1.0, today="2026-06-30", **kwargs):
        series = pd.Series(amounts, dtype=float)
        series.index = pd.to_datetime(series.index)
        return dividend_manager.process_due_dividends(
            today=today, fetch=lambda ticker, start: (series, currency),
            fx_to_eur=lambda ccy, day: fx, **kwargs)

    def dividends(self):
        df = fm.load_transactions()
        return df[df["transaction_type"] == "DIVIDEND"]

    def nav(self):
        return pd.read_csv(self.dir / "nav.csv")["nav"].tolist()

    def test_uses_quantity_held_before_ex_date(self):
        # Acquisto il giorno dello stacco: senza diritto. Vendita quel giorno: con diritto.
        self.write_tx(tx("2026-01-10", "BUY", "AAA", 100), tx("2026-05-18", "BUY", "AAA", 50),
                      tx("2026-05-18", "SELL", "AAA", 30))
        booked, failed = self.run_dividends({"2026-05-18": 0.5})
        self.assertEqual([(b["date"], b["amount_eur"]) for b in booked], [("2026-05-18", 50.0)])
        self.assertEqual(failed, [])

    def test_second_run_books_nothing(self):
        self.write_tx(tx("2026-01-10", "BUY", "AAA", 100))
        self.run_dividends({"2026-05-18": 0.5})
        nav = self.nav()
        self.assertEqual(self.run_dividends({"2026-05-18": 0.5})[0], [])
        self.assertEqual(len(self.dividends()), 1)
        self.assertEqual(self.nav(), nav)

    def test_manual_entry_at_payment_date_covers_one_ex_date_only(self):
        self.write_tx(tx("2026-01-10", "BUY", "AAA", 100),
                      tx("2026-04-20", "DIVIDEND", "AAA", 40, 1.0))
        booked, _ = self.run_dividends({"2026-03-20": 0.4, "2026-04-15": 0.4})
        self.assertEqual([b["date"] for b in booked], ["2026-04-15"])

    def test_quarterly_auto_rows_do_not_hide_next_dividend(self):
        self.write_tx(tx("2026-01-10", "BUY", "AAA", 100))
        self.run_dividends({"2026-03-20": 0.4}, today="2026-03-21")
        booked, _ = self.run_dividends({"2026-03-20": 0.4, "2026-04-20": 0.4})
        self.assertEqual([b["date"] for b in booked], ["2026-04-20"])

    def test_converts_currency_and_aligns_nav_history(self):
        self.write_tx(tx("2026-01-10", "BUY", "AAA", 100))
        booked, _ = self.run_dividends({"2026-05-18": 0.5}, currency="USD", fx=0.9)
        self.assertEqual(booked[0]["amount_eur"], 45.0)
        self.assertEqual(self.nav(), [1000, 1035, 1040.5])
        self.assertAlmostEqual(fm.compute_cash_from_transactions(), -1000 + 45)

    def test_skips_accumulating_future_sold_and_unknown_fx(self):
        (self.dir / "dividends.json").write_text(json.dumps({"no_dividends": {"ACC": "ad accumulazione"}}))
        self.write_tx(tx("2026-01-10", "BUY", "ACC", 100), tx("2025-01-10", "BUY", "AAA", 100),
                      tx("2025-02-10", "SELL", "AAA", 100))
        self.assertEqual(self.run_dividends({"2025-01-20": 1.0}), ([], []))
        self.assertEqual(len(self.run_dividends({"2025-01-20": 1.0, "2025-03-01": 1.0}, full=True)[0]), 1)
        self.write_tx(tx("2026-01-10", "BUY", "AAA", 100, name="Alfa"))
        self.assertEqual(self.run_dividends({"2026-07-20": 1.0}), ([], []))
        self.assertEqual(self.run_dividends({"2026-05-18": 1.0}, currency="USD", fx=0.0), ([], ["Alfa"]))

    def test_download_failure_is_reported(self):
        self.write_tx(tx("2026-01-10", "BUY", "AAA", 100, name="Alfa"))

        def fail(ticker, start):
            raise RuntimeError("Yahoo bloccato")

        self.assertEqual(dividend_manager.process_due_dividends(today="2026-06-30", fetch=fail), ([], ["Alfa"]))

    def test_coupons_follow_holding_period_of_sold_bonds(self):
        (self.dir / "coupons.json").write_text(json.dumps({"coupons": [{
            "isin": "BND", "name": "Cedola", "frequency": "annual", "payment_dates": ["06-30"],
            "amount": 850, "currency": "EUR", "first_payment": "2023-06-30"}]}))
        self.write_tx(tx("2023-11-03", "BUY", "BND", 1000), tx("2025-10-01", "SELL", "BND", 1000))
        booked = coupon_manager.process_due_coupons(today="2026-12-30")
        self.assertEqual([b["date"] for b in booked], ["2024-06-30", "2025-06-30"])
        self.assertEqual(self.nav(), [2700, 2690, 2695.5])
        self.assertEqual(coupon_manager.process_due_coupons(today="2026-12-30"), [])


class FetchDividendsTests(unittest.TestCase):
    def fetch(self, currency, rows, ticker="X"):
        idx = pd.DatetimeIndex([r[0] for r in rows], tz="Europe/London")
        hist = pd.DataFrame({"Close": [r[1] for r in rows], "Dividends": [r[2] for r in rows],
                             "Stock Splits": [r[3] for r in rows]}, index=idx)
        fake = mock.Mock(history_metadata={"currency": currency})
        fake.history.return_value = hist
        with mock.patch("yfinance.Ticker", return_value=fake):
            return dividend_manager.fetch_dividends(ticker, pd.Timestamp("2026-01-01"))

    def test_pence_and_pounds(self):
        amounts, ccy = self.fetch("GBp", [("2026-04-09", 450.0, 5.93, 0), ("2026-08-06", 450.0, 0.0415, 0)])
        self.assertEqual(ccy, "GBP")
        self.assertAlmostEqual(amounts.iloc[0], 0.0593)
        self.assertAlmostEqual(amounts.iloc[1], 0.0415)

    def test_restores_amount_before_split(self):
        amounts, _ = self.fetch("USD", [("2026-03-05", 90.0, 0.004, 0), ("2026-06-10", 120.0, 0, 10.0),
                                        ("2026-06-11", 121.0, 0.01, 0)])
        self.assertAlmostEqual(amounts.iloc[0], 0.04)
        self.assertAlmostEqual(amounts.iloc[1], 0.01)

    def test_empty_history_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.fetch("EUR", [])


if __name__ == "__main__":
    unittest.main()
