import unittest

import pandas as pd

from top_trades import compute_trades, top_trades


def row(date, kind, isin, qty, price, name="Titolo", currency="EUR", fx=1.0, fees=0.0):
    return {"date": date, "transaction_type": kind, "isin": isin, "name": name, "quantity": qty,
            "price": price, "currency": currency, "fx_rate": fx, "fees": fees}


def positions(*items):
    return pd.DataFrame([{"isin": i, "name": n, "unrealized_pnl": u} for i, n, u in items],
                        columns=["isin", "name", "unrealized_pnl"])


class TopTradesTests(unittest.TestCase):
    def test_closed_trade_adds_gain_and_dividends(self):
        t = compute_trades(pd.DataFrame([
            row("2024-01-10", "BUY", "A", 100, 10, fees=5),
            row("2024-06-01", "DIVIDEND", "A", 20, 1),
            row("2024-09-01", "SELL", "A", 100, 13, fees=5),
        ]), positions()).iloc[0]
        self.assertFalse(t["open"])
        self.assertAlmostEqual(t["result"], 310.0)  # 1.295 - 1.005 + 20
        self.assertAlmostEqual(t["result_pct"], 310 / 1005)
        self.assertEqual((str(t["start"].date()), str(t["end"].date())), ("2024-01-10", "2024-09-01"))

    def test_title_bought_again_after_closing_is_a_new_trade(self):
        t = compute_trades(pd.DataFrame([
            row("2024-01-10", "BUY", "A", 100, 10), row("2024-02-10", "SELL", "A", 100, 15),
            row("2024-03-10", "BUY", "A", 50, 20),
        ]), positions(("A", "Alfa", -40.0)))
        self.assertEqual(t["open"].tolist(), [False, True])
        self.assertEqual(t["result"].tolist(), [500.0, -40.0])

    def test_open_trade_adds_partial_sales_to_unrealized(self):
        t = compute_trades(pd.DataFrame([
            row("2024-01-10", "BUY", "A", 100, 10, name="Azioni Alfa"), row("2024-02-10", "SELL", "A", 40, 15),
        ]), positions(("A", "Alfa", 300.0))).iloc[0]
        self.assertTrue(t["open"])
        self.assertEqual((t["name"], t["result"]), ("Alfa", 500.0))

    def test_foreign_amounts_use_units_per_eur(self):
        t = compute_trades(pd.DataFrame([
            row("2024-01-10", "BUY", "A", 100, 11, currency="USD", fx=1.1),
            row("2024-02-10", "SELL", "A", 100, 15, currency="USD", fx=1.2),
        ]), positions()).iloc[0]
        self.assertAlmostEqual(t["result"], 250.0)

    def test_ranking_splits_closed_and_open_and_skips_losses(self):
        rows = []
        for n, gain in enumerate([5, 9, 1, 7, 3, 8, -2]):
            rows += [row("2024-01-01", "BUY", f"C{n}", 1, 10, name=f"C{n}"),
                     row("2024-02-01", "SELL", f"C{n}", 1, 10 + gain, name=f"C{n}")]
        rows += [row("2024-01-01", "BUY", "P", 1, 10), row("2024-01-01", "BUY", "Q", 1, 10)]
        closed, still_open = top_trades(pd.DataFrame(rows), positions(("P", "P", 4.0), ("Q", "Q", -4.0)))
        self.assertEqual(closed["name"].tolist(), ["C1", "C5", "C3", "C0", "C4"])
        self.assertEqual(still_open["name"].tolist(), ["P"])

    def test_ranking_is_by_percentage_not_by_euros(self):
        closed, _ = top_trades(pd.DataFrame([
            row("2024-01-01", "BUY", "BIG", 100, 10, name="Grande"), row("2024-02-01", "SELL", "BIG", 100, 12, name="Grande"),
            row("2024-01-01", "BUY", "SML", 1, 10, name="Piccolo"), row("2024-02-01", "SELL", "SML", 1, 18, name="Piccolo"),
        ]), positions())
        self.assertEqual(closed["name"].tolist(), ["Piccolo", "Grande"])

    def test_no_transactions(self):
        closed, still_open = top_trades(pd.DataFrame(), positions())
        self.assertTrue(closed.empty and still_open.empty)


if __name__ == "__main__":
    unittest.main()
