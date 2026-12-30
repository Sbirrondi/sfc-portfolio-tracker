import unittest

import pandas as pd

from xray_utils import add_xray_sector, build_country_exposure


class XRaySectorTests(unittest.TestCase):
    def test_assigns_broad_equity_etfs_to_multisector_bucket(self):
        positions = pd.DataFrame([
            {
                "isin": "IE00BNGJJT35",
                "name": "Xtrackers S&P 500 Equal Weight",
                "macro_class": "Equity",
                "sector": "US Large Cap",
                "industry": "Large Cap USA",
                "asset_type": "ETF",
                "current_value": 100.0,
            }
        ])

        result = add_xray_sector(positions)

        self.assertEqual(result.loc[0, "xray_sector"], "Equity - Indici multi-settore")

    def test_mid_cap_etf_is_a_multisector_index(self):
        positions = pd.DataFrame([{"isin": "IE00B4YBJ215", "name": "SPDR S&P 400 US Mid Cap", "macro_class": "Equity",
                                   "sector": "US Mid Cap", "industry": "Mid Cap USA", "asset_type": "ETF",
                                   "current_value": 100.0}])
        self.assertEqual(add_xray_sector(positions).loc[0, "xray_sector"], "Equity - Indici multi-settore")

    def test_normalizes_equity_stock_sector_names(self):
        positions = pd.DataFrame([
            {
                "isin": "IT0003549422",
                "name": "Sanlorenzo",
                "macro_class": "Equity",
                "sector": "Consumer Cyclical",
                "industry": "Lusso",
                "asset_type": "Stock",
                "current_value": 100.0,
            }
        ])

        result = add_xray_sector(positions)

        self.assertEqual(result.loc[0, "xray_sector"], "Consumer Discretionary")

    def test_yahoo_financial_services_is_financials(self):
        positions = pd.DataFrame([{"isin": "IT0000072618", "name": "Intesa Sanpaolo", "macro_class": "Equity",
                                   "sector": "Financial Services", "current_value": 100.0}])
        self.assertEqual(add_xray_sector(positions).loc[0, "xray_sector"], "Financials")

    def test_splits_fixed_income_by_issuer_type_and_region(self):
        positions = pd.DataFrame([
            {
                "isin": "IT0005433690",
                "name": "BTP 0,25% Mar 2028",
                "macro_class": "Fixed Income",
                "sector": "Government Bond",
                "industry": "Gov. Italia",
                "country": "Italy",
                "current_value": 100.0,
            },
            {
                "isin": "XS2943818059",
                "name": "Iliad Holding 5.375% 2030",
                "macro_class": "Fixed Income",
                "sector": "Corporate Bond",
                "industry": "Corporate Bond",
                "country": "France",
                "current_value": 200.0,
            },
        ])

        result = add_xray_sector(positions)

        self.assertEqual(result.loc[0, "xray_sector"], "Fixed Income - Gov. Italia")
        self.assertEqual(result.loc[1, "xray_sector"], "Fixed Income - Corporate")

    def test_splits_alternatives_into_economic_buckets(self):
        positions = pd.DataFrame([
            {
                "isin": "US37954Y8710",
                "name": "Global X Uranium ETF",
                "macro_class": "Alternative",
                "sector": "Commodities",
                "industry": "Uranio & Nucleare",
                "current_value": 100.0,
            },
            {
                "isin": "GB00BJYDH287",
                "name": "WisdomTree Bitcoin ETP",
                "macro_class": "Alternative",
                "sector": "Crypto",
                "industry": "Bitcoin",
                "current_value": 200.0,
            },
        ])

        result = add_xray_sector(positions)

        self.assertEqual(result.loc[0, "xray_sector"], "Alternative - Uranio/Nucleare")
        self.assertEqual(result.loc[1, "xray_sector"], "Alternative - Crypto")


class XRayCountryExposureTests(unittest.TestCase):
    def test_country_exposure_maps_countries_and_keeps_regions_unmapped(self):
        positions = pd.DataFrame([
            {
                "isin": "US5949181045",
                "name": "Microsoft",
                "macro_class": "Equity",
                "country": "United States",
                "current_value": 100.0,
            },
            {
                "isin": "LU0908500753",
                "name": "Amundi Stoxx Europe 600",
                "macro_class": "Equity",
                "country": "Europe",
                "current_value": 300.0,
            },
        ])

        result = build_country_exposure(positions)

        usa = result[result["country"] == "United States"].iloc[0]
        europe = result[result["country"] == "Europe"].iloc[0]
        self.assertEqual(usa["iso3"], "USA")
        self.assertTrue(usa["is_mappable"])
        self.assertTrue(pd.isna(europe["iso3"]))
        self.assertFalse(europe["is_mappable"])
        self.assertAlmostEqual(float(usa["weight"]), 25.0)


if __name__ == "__main__":
    unittest.main()
