"""Il registro vuole unità di valuta estera per 1 EUR; Yahoo (USDEUR=X) dà l'inverso."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import fund_manager as fm


class FxConventionTests(unittest.TestCase):
    def market(self, eur_per_unit):
        patcher = mock.patch("coupon_manager._fx_to_eur", lambda ccy, day: eur_per_unit)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_register_rate_is_foreign_units_per_eur(self):
        self.market(0.9303)
        self.assertAlmostEqual(fm.register_fx_rate("USD", "2026-12-15"), 1.074922, places=6)
        self.assertEqual(fm.register_fx_rate("EUR", "2026-12-15"), 1.0)

    def test_missing_rate_is_not_replaced_by_parity(self):
        self.market(0.0)
        self.assertEqual(fm.register_fx_rate("USD", "2026-12-15"), 0.0)

    def test_inverted_and_mistyped_rates_are_flagged(self):
        self.market(1 / 1.0743)
        self.assertIn("rovesciato", fm.fx_rate_problem("USD", 0.9303, "2026-12-15"))
        self.assertEqual(fm.fx_rate_problem("USD", 1.0749, "2026-12-15"), "")
        self.market(1 / 1.1850)
        self.assertTrue(fm.fx_rate_problem("USD", 1.118219, "2026-02-17"))
        self.assertEqual(fm.fx_rate_problem("USD", 1.18219, "2026-02-17"), "")

    def test_no_check_for_eur_or_without_market_rate(self):
        self.market(0.0)
        self.assertEqual(fm.fx_rate_problem("USD", 0.93, "2026-12-15"), "")
        self.assertEqual(fm.fx_rate_problem("EUR", 1.0, "2026-12-15"), "")

    def test_sale_with_automatic_rate_credits_the_right_cash(self):
        self.market(0.9303)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("fund_manager.TRANSACTIONS_FILE", Path(tmp) / "tx.csv"):
            pd.DataFrame([{
                "date": "2026-12-15", "transaction_type": "SELL", "isin": "X", "name": "X",
                "macro_class": "Equity", "quantity": 29198, "price": 4.29, "currency": "USD",
                "fx_rate": fm.register_fx_rate("USD", "2026-12-15"), "fees": 0, "notes": "",
            }]).to_csv(Path(tmp) / "tx.csv", index=False)
            self.assertAlmostEqual(fm.compute_cash_from_transactions(), 29198 * 4.29 * 0.9303, delta=0.1)


if __name__ == "__main__":
    unittest.main()
