"""Trade del fondo e classifica dei migliori, chiusi e aperti.

Un trade va dal primo acquisto alla vendita completa: un titolo ricomprato dopo
la chiusura apre un trade nuovo. Il risultato, in EUR, somma plusvalenze (al
costo medio), dividendi e cedole e, per i trade aperti, il guadagno latente.
"""

import pandas as pd

COLUMNS = ["isin", "name", "start", "end", "open", "invested", "result", "result_pct"]


def _num(value, default=0.0) -> float:
    return default if value is None or pd.isna(value) else float(value)


def compute_trades(transactions: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """Una riga per trade, dal registro operazioni e dai guadagni latenti delle posizioni."""
    if transactions is None or transactions.empty:
        return pd.DataFrame(columns=COLUMNS)

    tx = transactions[transactions["isin"].fillna("").astype(str).str.strip() != ""].copy()
    tx["date"] = pd.to_datetime(tx["date"])
    current = (positions.drop_duplicates("isin").set_index("isin")
               if positions is not None and not positions.empty else pd.DataFrame())

    trades = []
    for isin, rows in tx.sort_values("date", kind="stable").groupby("isin", sort=False):
        trade, quantity, cost = None, 0.0, 0.0
        for _, r in rows.iterrows():
            fx = _num(r.get("fx_rate"), 1.0) or 1.0
            amount = _num(r["quantity"]) * _num(r["price"]) / (fx if r["currency"] != "EUR" else 1.0)
            fees = _num(r.get("fees"))
            if r["transaction_type"] == "BUY":
                if quantity <= 1e-8:
                    quantity, cost = 0.0, 0.0
                    trade = {"isin": isin, "name": r["name"], "start": r["date"], "end": pd.NaT,
                             "open": True, "invested": 0.0, "result": 0.0}
                    trades.append(trade)
                quantity += _num(r["quantity"])
                cost += amount + fees
                trade["invested"] += amount + fees
            elif trade is None:
                continue
            elif r["transaction_type"] == "SELL" and quantity > 1e-8:
                sold = min(_num(r["quantity"]), quantity)
                sold_cost = cost * sold / quantity
                trade["result"] += amount * sold / _num(r["quantity"]) - fees - sold_cost
                quantity -= sold
                cost -= sold_cost
                if quantity <= 1e-8:
                    trade.update(open=False, end=r["date"])
            elif r["transaction_type"] == "DIVIDEND":
                trade["result"] += amount
        if trade is not None and trade["open"] and isin in current.index:
            trade["name"] = current.at[isin, "name"]
            trade["result"] += _num(current.at[isin, "unrealized_pnl"])

    out = pd.DataFrame(trades, columns=COLUMNS[:-1])
    out["result_pct"] = out["result"] / out["invested"].where(out["invested"] > 0)
    return out


def top_trades(transactions: pd.DataFrame, positions: pd.DataFrame, n: int = 5):
    """I migliori `n` trade chiusi e aperti in guadagno, per risultato % sul capitale investito."""
    trades = compute_trades(transactions, positions)
    winners = trades[trades["result"] > 0].sort_values("result_pct", ascending=False)
    is_open = winners["open"].astype(bool)
    return winners[~is_open].head(n), winners[is_open].head(n)
