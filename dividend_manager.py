"""
Registrazione automatica dei dividendi di azioni ed ETF.

A ogni aggiornamento prezzi scarica da Yahoo Finance gli stacchi dei titoli in
portafoglio e registra quelli mancanti come transazioni DIVIDEND, con le stesse
convenzioni delle cedole (coupon_manager.py):
  - importo LORDO in EUR, convertito al cambio della data di stacco;
  - data = data di stacco (ex-date), il giorno in cui il prezzo scende: così il
    NAV non mostra un calo temporaneo in attesa del pagamento;
  - quantità = titoli posseduti alla chiusura del giorno prima dello stacco.

Il processo è idempotente: ogni volta ricontrolla tutto il periodo di possesso,
quindi recupera da solo gli stacchi persi se Yahoo non rispondeva. Un dividendo
già a registro, anche inserito a mano alla data di pagamento, non viene
duplicato. Per annullarne uno, azzerare l'importo invece di eliminare la riga
(una riga eliminata verrebbe registrata di nuovo).

data/dividend_config.json contiene le eccezioni:
  tickers       ISIN -> ticker da usare per i dividendi al posto di isin_map.json
  no_dividends  ISIN che non distribuiscono (ETF ad accumulazione, ETC, cripto)

Uso da riga di comando (anche titoli venduti da tempo):
    python dividend_manager.py --full
"""

import json
import logging

import pandas as pd

import fund_manager as fm
from coupon_manager import _fx_to_eur, load_coupon_config

logger = logging.getLogger(__name__)

CONFIG_FILE = fm.DATA_DIR / "dividend_config.json"
AUTO_NOTE = "Dividendo automatico"

# Una riga automatica porta la data di stacco (che la fonte può correggere di
# qualche giorno); una manuale può portare la data di pagamento, settimane dopo.
_AUTO_WINDOW = (-7, 7)
_MANUAL_WINDOW = (-7, 60)

# Titoli venduti da più di questi giorni: ricontrollati solo con full=True.
_SOLD_LOOKBACK_DAYS = 120


def load_dividend_config() -> dict:
    if not CONFIG_FILE.exists():
        return {}
    with open(CONFIG_FILE) as f:
        return json.load(f)


def fetch_dividends(ticker: str, start: pd.Timestamp) -> tuple:
    """Stacchi di un ticker da `start`: (Series data -> importo per azione, valuta).

    Solleva RuntimeError se Yahoo non restituisce dati: "nessuna risposta" non
    va confuso con "nessun dividendo".
    """
    import yfinance as yf

    t = yf.Ticker(ticker)
    hist = t.history(start=start.strftime("%Y-%m-%d"), auto_adjust=False, actions=True)
    currency = (t.history_metadata or {}).get("currency")
    if hist is None or hist.empty or not currency:
        raise RuntimeError(f"nessun dato da Yahoo per {ticker}")

    hist.index = pd.DatetimeIndex(hist.index).tz_localize(None).normalize()
    amounts = hist["Dividends"].fillna(0)
    if "Capital Gains" in hist.columns:  # distribuzioni di alcuni ETF USA
        amounts = amounts + hist["Capital Gains"].fillna(0)
    amounts = amounts[amounts > 0]

    # Yahoo rettifica gli importi per gli split successivi; il registro ha le
    # quantità dell'epoca, quindi si torna all'importo originale.
    splits = hist["Stock Splits"] if "Stock Splits" in hist.columns else pd.Series(dtype=float)
    splits = splits[splits > 0]
    amounts = pd.Series(
        [amt * splits[splits.index > ex].prod() for ex, amt in amounts.items()],
        index=amounts.index, dtype=float,
    )

    if currency in ("GBp", "GBX"):
        # Londra quota in pence, ma a volte il dividendo è già in sterline.
        close = hist["Close"].reindex(amounts.index)
        in_pounds = amounts / close < 0.0005
        amounts = amounts.where(in_pounds, amounts / 100.0)
        currency = "GBP"
    return amounts, currency


def _match_existing(ex_date: pd.Timestamp, existing: list):
    """Indice della riga già a registro che corrisponde allo stacco, o None."""
    for i, (date, is_auto) in enumerate(existing):
        low, high = _AUTO_WINDOW if is_auto else _MANUAL_WINDOW
        if low <= (date - ex_date).days <= high:
            return i
    return None


def process_due_dividends(today: str = None, full: bool = False, fetch=None, fx_to_eur=None) -> tuple:
    """Registra i dividendi staccati e non ancora a registro.

    Ritorna (registrati, falliti):
      registrati  [{"date", "isin", "name", "amount_eur"}, ...]
      falliti     nomi dei titoli per cui i dati non erano disponibili
    """
    fetch = fetch or fetch_dividends
    fx_to_eur = fx_to_eur or _fx_to_eur
    today_ts = pd.Timestamp(today) if today else pd.Timestamp.now().normalize()

    tx = fm.load_transactions()
    trades = tx[tx["transaction_type"].isin(["BUY", "SELL"])]
    config = load_dividend_config()
    isin_map = fm.get_isin_map()
    overrides = config.get("tickers", {})
    skip = set(config.get("no_dividends", {})) | {e["isin"] for e in load_coupon_config()}

    new_rows, booked, failed = [], [], []
    for isin, isin_trades in trades.groupby("isin", sort=False):
        ticker = overrides.get(isin) or isin_map.get(isin)
        if not ticker or isin in skip:
            continue
        last = isin_trades.iloc[-1]
        still_held = fm.quantity_held_before(tx, isin, today_ts + pd.Timedelta(days=1)) > 0
        if not still_held and not full and (today_ts - last["date"]).days > _SOLD_LOOKBACK_DAYS:
            continue

        try:
            amounts, currency = fetch(ticker, isin_trades["date"].min())
        except Exception as e:
            logger.warning(f"Dividendi non disponibili per {isin} ({ticker}): {e}")
            failed.append(last["name"])
            continue

        rows = tx[(tx["transaction_type"] == "DIVIDEND") & (tx["isin"] == isin)]
        existing = [(r["date"], str(r["notes"]).startswith(AUTO_NOTE)) for _, r in rows.iterrows()]

        for ex_date, per_share in amounts.sort_index().items():
            qty = fm.quantity_held_before(tx, isin, ex_date)
            if ex_date > today_ts or qty <= 0:
                continue
            match = _match_existing(ex_date, existing)
            if match is not None:
                existing.pop(match)  # ogni riga a registro copre un solo stacco
                continue
            fx = fx_to_eur(currency, ex_date)
            if fx <= 0:
                failed.append(last["name"])
                continue

            amount_eur = round(qty * per_share * fx, 2)
            note = f"{AUTO_NOTE} lordo - {qty:,.0f} x {per_share:.6g} {currency}"
            if currency != "EUR":
                note += f" @ {fx:.4f}"
            date_str = ex_date.strftime("%Y-%m-%d")
            new_rows.append({
                "date": date_str,
                "transaction_type": "DIVIDEND",
                "isin": isin,
                "name": f"Dividendo {last['name']}",
                "macro_class": last["macro_class"],
                "quantity": amount_eur,
                "price": 1.0,
                "currency": "EUR",
                "fx_rate": 1.0,
                "fees": 0.0,
                "notes": note,
                "sector": last["sector"],
                "asset_sub_type": last["asset_sub_type"],
            })
            booked.append({"date": date_str, "isin": isin,
                           "name": f"Dividendo {last['name']}", "amount_eur": amount_eur})

    fm.book_income(new_rows)
    return booked, sorted(set(failed))


if __name__ == "__main__":
    import sys

    done, errors = process_due_dividends(full="--full" in sys.argv)
    for d in done:
        print(f"{d['date']}  {d['name']:<45} {d['amount_eur']:>12,.2f} EUR")
    if errors:
        print("Dati non disponibili:", ", ".join(errors))
    if done:
        fm.recalculate_all()
