"""
Backtest favourite buying on Kalshi (PLAN.md step 8), paper period only.

    .venv/bin/python backtest.py

Taker and Maker accounts, START_NAV each, decide every day at 00:00 New York from BACKTEST_START to BACKTEST_END and are
valued at BOUNDARY_DATE 00:00 New York. Nothing at or after the boundary is used: prints, candles, hourly candles, fee
changes, close and settlement times and results at or after it are dropped or masked before any step. Every setting is in
config.py; the model is in calibration.py.

1. Universe (each day, completed daily candle): binary settled market with a Kalshi series category, open at least
   MIN_HOURS_OPEN hours, at least MIN_OBSERVED_CONTRACTS contracts traded before the decision, bid < ask, spread at most
   MAX_ENTRY_SPREAD, 1 to 21 days to the scheduled close. Both sides: No ask = 1 - Yes bid, No bid = 1 - Yes ask.
   Taker price = side ask; Maker limit = side bid + 1c, capped at side ask - 1c. Each strategy's own price must be 85-97c.
2. Scheduled close: expected_expiration_time. It sets days to close (the 1-21 day filter, the model's days feature and the
   category-day cap). The final close_time is used only for execution: no orders or fills once trading has stopped.
3. Model (calibration.py): daily refit, q_hat and its lower bound q_lo.
4. Entry rule: trade only if q_lo > the strategy's price + fee per contract, checked unrounded and again at the planned
   size with the rounded fee.
5. Sizing: each order gets the smallest of the equal split of cash over the day's passing candidates, the event's room
   (EVENT_CAP of NAV), the category's room (CATEGORY_CAP) and the (category, settlement date) room (CATEGORY_DAY_CAP), each
   room split equally among its candidates that day; whole contracts; repeated until every order still passes the rule.
   Exposure counts open positions at cost plus fees and the orders placed that day. Buy each ticker once, hold to settlement.
6. Execution. Taker fills in full at the daily closing ask. Maker sizes at 00:00, then re-quotes every hour: the limit
   is the side bid + 1c (capped at the ask - 1c) from the last completed hourly candle (forward-filled: candles are only
   written when the market changes). It rests that hour only if the limit is in 85-97c, the spread is at most
   MAX_ENTRY_SPREAD and q_lo beats the limit plus the maker fee. It fills only on strictly later, non-block, opposing
   taker prints in that hour, up to their volume, at that hour's limit: at or better than the limit if it improves the
   bid, strictly through it if it joins the bid. The remainder is cancelled at the next decision.
7. Fees: ceil(100 * r * Q * p(1-p)) / 100 per order or fill, r from the dated schedule (data/fee_changes.parquet), else
   TAKER_FEE_RATE for takers and 0 for makers. Interest at 0% and 3.5% (INTEREST_RATES) on cash plus open cost.

Writes to results/backtest/: headline.csv, annual_returns.csv, model_fits.csv, orders.csv, pnl_by_category.csv,
signal_efficacy_bins.csv, signal_efficacy_slopes.csv and the PNG plots (300 dpi).
"""
import glob
import math
import time
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

import calibration
from config import (DATA, RESULTS, BACKTEST_START, BACKTEST_END, BOUNDARY_DATE, START_NAV, FAVOURITE_MIN, FAVOURITE_MAX,
                    MIN_DAYS_TO_CLOSE, MAX_DAYS_TO_CLOSE, MIN_HOURS_OPEN, MIN_OBSERVED_CONTRACTS, MAX_ENTRY_SPREAD,
                    EVENT_CAP, CATEGORY_CAP, CATEGORY_DAY_CAP, TAKER_FEE_RATE, MAKER_FEE_RATE, INTEREST_RATES, VAR_LEVEL,
                    ESTIMATES, CATEGORY_COLORS)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

TZ = "America/New_York"
DAY, HOUR, YEAR = 86_400, 3600, 365 * 86_400
EPS = 1e-9
BOUNDARY = int(pd.Timestamp(BOUNDARY_DATE, tz=TZ).timestamp())        # nothing at or after this is used
DECISIONS = [int(t.timestamp()) for t in pd.date_range(BACKTEST_START, BACKTEST_END, tz=TZ)]
FIRST_TRADE = DECISIONS[0]
YEARS = (BOUNDARY - FIRST_TRADE) / YEAR
OUT = RESULTS / "backtest"
COLOURS = {"Taker": "#3069b2", "Maker": "#c8553d"}
PERCENT = matplotlib.ticker.PercentFormatter(xmax=100, decimals=0)


def save(fig, name):
    """Save a figure to results/backtest/ as a 300 dpi PNG."""
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def show(title, table):
    print(f"\n{title}\n{table.to_string()}")


def epoch(col):
    return pl.col(col).str.to_datetime(time_zone="UTC", strict=False).dt.epoch("s")


def ny_midnight(day):
    """Epoch seconds of 00:00 New York on a Date expression."""
    return day.cast(pl.Datetime("us")).dt.replace_time_zone(TZ).dt.epoch("s")


# --- Data before the boundary ---

SCHEMA = {"ticker": pl.String, "created_time": pl.String, "yes_price_dollars": pl.String, "count_fp": pl.String,
          "taker_outcome_side": pl.String, "is_block_trade": pl.String}
TRADE_FILES = [f for f in sorted(glob.glob(str(DATA / "trades" / "*.parquet"))) if not f.endswith("__repair.parquet")]
COARSE_CUTOFF = pd.Timestamp(BOUNDARY + 1, unit="s").strftime("%Y-%m-%dT%H:%M:%S")


def scan_prints(**kw):
    """Prints strictly before the boundary (a coarse text filter lets Parquet statistics skip later files)."""
    return (pl.scan_parquet(TRADE_FILES, schema=SCHEMA, extra_columns="ignore", **kw)
            .filter(pl.col("created_time") < COARSE_CUTOFF)
            .with_columns((pl.col("created_time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.fZ", time_zone="UTC")
                           .dt.epoch("us") / 1e6).alias("ts"),
                          pl.col("count_fp").cast(pl.Float64).alias("contracts"),
                          pl.col("yes_price_dollars").cast(pl.Float64).alias("yes_price"),
                          (pl.col("is_block_trade").str.to_lowercase() == "true").alias("block"))
            .filter(pl.col("ts") < BOUNDARY))


def observed_volume():
    """Cumulative contracts traded per ticker, counted from the New York midnight after each trading day."""
    # Most files have no trade_id, so duplicates cannot be told from distinct identical prints. Instead require that no
    # ticker's prints in one file overlap in time with its prints in another file.
    intervals = (scan_prints(include_file_paths="file").group_by("ticker", "file")
                 .agg(pl.col("ts").min().alias("first"), pl.col("ts").max().alias("last")).collect(engine="streaming")
                 .sort("ticker", "first").with_columns(pl.col("last").shift().over("ticker").alias("previous_last")))
    assert intervals.filter(pl.col("first") <= pl.col("previous_last")).is_empty(), "overlapping trade files"
    day_of = pl.from_epoch(pl.col("ts").cast(pl.Int64), time_unit="s").dt.replace_time_zone("UTC").dt.convert_time_zone(TZ).dt.date()
    observed = (scan_prints().group_by("ticker", ny_midnight(day_of.dt.offset_by("1d")).alias("ts"))
                .agg(pl.col("contracts").sum()).collect(engine="streaming").sort("ticker", "ts")
                .with_columns(pl.col("contracts").cum_sum().over("ticker").alias("observed")))
    print(f"{len(TRADE_FILES):,} trade files (repair files skipped); {intervals['file'].n_unique():,} hold prints before the "
          f"boundary, {int(observed['contracts'].sum()):,} contracts on {observed['ticker'].n_unique():,} tickers")
    return observed


def load_candles_and_markets():
    """Daily candles before the boundary, and binary settled markets with a Kalshi category and an expected expiration
    before the boundary (scheduled_ts). Close and settlement times at or after the boundary are unknown (null), and so is
    the result of any market that settles at or after it."""
    candles = (pl.scan_parquet(DATA / "candles.parquet")
               .select("ticker", pl.col("end_period_ts").cast(pl.Int64).alias("ts"),
                       pl.col("yes_bid_close").cast(pl.Float64, strict=False).alias("bid"),
                       pl.col("yes_ask_close").cast(pl.Float64, strict=False).alias("ask"),
                       pl.col("price_close").cast(pl.Float64, strict=False).alias("last"))
               .filter(pl.col("ts") < BOUNDARY).collect())
    known = lambda c: pl.when(pl.col(c) < BOUNDARY).then(pl.col(c))
    markets = (pl.scan_parquet(DATA / "markets.parquet")
               .select("ticker", "event_ticker", "series_ticker", "market_type", "result",
                       (pl.col("can_close_early").str.to_lowercase() == "true").alias("can_close_early"),
                       epoch("open_time").alias("open_ts"), epoch("close_time").alias("close_ts"), epoch("settlement_ts").alias("settle_ts"),
                       epoch("expected_expiration_time").alias("expected_ts"))
               .join(candles.select("ticker").unique().lazy(), on="ticker", how="semi")
               .filter(pl.col("market_type") == "binary", pl.col("result").is_in(["yes", "no"]), pl.col("open_ts") < BOUNDARY)
               .with_columns(pl.when(pl.col("settle_ts") < BOUNDARY).then(pl.col("result")).alias("result"),
                             known("settle_ts").alias("settle_ts"), known("close_ts").alias("close_ts"),
                             known("expected_ts").alias("scheduled_ts"))
               .collect())
    series_category = pl.read_parquet(DATA / "series.parquet").select(pl.col("ticker").alias("series_ticker"), "category")
    markets = markets.join(series_category, on="series_ticker", how="left", validate="m:1")
    print(f"{markets['category'].is_null().sum():,} markets have no Kalshi category and "
          f"{markets['scheduled_ts'].is_null().sum():,} have no expected expiration before the boundary: left out")
    markets = markets.filter(pl.col("category").is_not_null(), pl.col("scheduled_ts").is_not_null())
    assert markets["ticker"].is_unique().all()
    print(f"{candles.height:,} daily candles; {markets.height:,} binary settled markets, "
          f"{markets['result'].is_null().sum():,} settle at or after the boundary (outcome masked)")
    return candles, markets


def build_universe(candles, markets, observed):
    """Market-days that pass the universe filters, both sides, with the Taker and Maker prices and flags:
    taker_ok (side ask 85-97c), maker_ok (maker limit 85-97c), train_ok (mid 85-97c and side ask or bid 85-97c)."""
    quotes = (candles.join(markets, on="ticker", how="inner").sort("ts")
              .join_asof(observed.select("ticker", "ts", "observed").sort("ts"), on="ts", by="ticker", strategy="backward",
                         check_sortedness=False)
              .with_columns(((pl.col("scheduled_ts") - pl.col("ts")) / DAY).alias("days_to_close"))
              .filter(pl.col("ts") >= pl.col("open_ts") + MIN_HOURS_OPEN * 3600,
                      pl.col("close_ts").is_null() | (pl.col("ts") < pl.col("close_ts")),
                      pl.col("settle_ts").is_null() | (pl.col("ts") < pl.col("settle_ts")),
                      pl.col("observed") >= MIN_OBSERVED_CONTRACTS,
                      pl.col("bid") >= 0, pl.col("ask") <= 1, pl.col("bid") < pl.col("ask"),
                      pl.col("ask") - pl.col("bid") <= MAX_ENTRY_SPREAD + EPS,
                      pl.col("days_to_close").is_between(MIN_DAYS_TO_CLOSE, MAX_DAYS_TO_CLOSE)))
    in_band = lambda c: pl.col(c).is_between(FAVOURITE_MIN - EPS, FAVOURITE_MAX + EPS)
    universe = (pl.concat([
            quotes.with_columns(pl.lit("yes").alias("side"), pl.col("ask").alias("side_ask"), pl.col("bid").alias("side_bid")),
            quotes.with_columns(pl.lit("no").alias("side"), (1 - pl.col("bid")).round(6).alias("side_ask"),
                                (1 - pl.col("ask")).round(6).alias("side_bid"))])
        .with_columns(pl.min_horizontal(pl.col("side_bid") + 0.01, pl.col("side_ask") - 0.01).round(6).alias("maker_price"))
        .with_columns((pl.col("maker_price") > pl.col("side_bid") + EPS).alias("improved"),        # spread wider than 1c
                      ((pl.col("side_ask") + pl.col("side_bid")) / 2).alias("mid"),
                      (pl.col("result") == pl.col("side")).cast(pl.Float64).alias("won"),
                      in_band("side_ask").alias("taker_ok"))
        .with_columns(in_band("maker_price").alias("maker_ok"),
                      (in_band("mid") & (in_band("side_ask") | in_band("side_bid"))).alias("train_ok"))
        .filter(pl.col("taker_ok") | pl.col("maker_ok") | pl.col("train_ok"))
        .sort("ts", "ticker"))
    assert universe.select("ticker", "ts").is_unique().all()       # one favourite side per ticker and day
    print(f"Universe: {universe.height:,} ticker-days, {universe['ticker'].n_unique():,} markets, "
          f"{universe['event_ticker'].n_unique():,} events; training rows (mid 85-97c): {universe['train_ok'].sum():,}")
    return universe


# --- Fees and the entry rule ---

def load_fee_history():
    """Dated fee changes before the boundary, per series."""
    changes = (pl.read_parquet(DATA / "fee_changes.parquet")
               .select("series_ticker", "fee_type", pl.col("fee_multiplier").cast(pl.Float64), epoch("scheduled_ts").alias("effective_ts"))
               .filter(pl.col("effective_ts") < BOUNDARY).sort("effective_ts"))
    history = defaultdict(list)
    for r in changes.iter_rows(named=True): history[r["series_ticker"]].append(r)
    print(f"Dated fee changes before the boundary: {changes.height} (otherwise taker {TAKER_FEE_RATE}, maker 0)")
    return changes, history


def fee_rates(history, series, ts):
    """(taker, maker) fee rate in force at ts: the latest dated change for the series, else TAKER_FEE_RATE and 0."""
    past = [r for r in history.get(series, []) if r["effective_ts"] <= ts]
    if not past: return TAKER_FEE_RATE, 0.0
    kind, m = past[-1]["fee_type"], past[-1]["fee_multiplier"]
    maker = MAKER_FEE_RATE if kind == "quadratic_with_maker_fees" else 2 * MAKER_FEE_RATE if kind == "quadratic_with_combo_maker_fees" else 0.0
    return TAKER_FEE_RATE * m, maker * m


def fee(q, p, r):
    """Fee of one order or fill of q contracts at price p, rounded up to the cent."""
    return math.ceil(100 * r * q * p * (1 - p) - EPS) / 100


def affordable(budget, p, r):
    """Most whole contracts whose cost plus rounded fee fits the budget."""
    q = max(0, math.floor(budget / (p + r * p * (1 - p))))
    while q and q * p + fee(q, p, r) > budget + EPS: q -= 1
    return q


def signals(predicted, history):
    """Each strategy's predicted candidates (dicts) with its price, fee rate, s_raw and the unrounded entry rule pass_raw."""
    out = {}
    for strategy, ok, price in [("Taker", "taker_ok", "side_ask"), ("Maker", "maker_ok", "maker_price")]:
        rows = predicted.filter(ok).with_columns(pl.col(price).alias("price")).to_dicts()
        for r in rows:
            r["rate"] = fee_rates(history, r["series_ticker"], r["ts"])[0 if strategy == "Taker" else 1]
            c = r["price"] + r["rate"] * r["price"] * (1 - r["price"])     # unrounded unit cost, the first screen
            r["s_raw"] = (r["q_hat"] - c) / c
            r["pass_raw"] = r["q_lo"] > c
            r["category_day"] = (r["category"], pd.Timestamp(r["scheduled_ts"], unit="s", tz="UTC").tz_convert(TZ).date())
        out[strategy] = rows
        print(f"{strategy}: {len(rows):,} predicted candidates, {np.mean([r['s_raw'] > 0 for r in rows]):.1%} with q_hat > cost, "
              f"{np.mean([r['pass_raw'] for r in rows]):.1%} with q_lo > cost before rounding")
    return out


# --- Maker: hourly re-quotes and fill evidence ---

def maker_fill_rule(print_price, limit, improved):
    """Does an opposing taker print (in our side's price) fill our maker limit? If our limit improved the bid we are
    first in the queue at that price, so a print at or better than the limit fills us; if we joined the existing bid,
    the queue ahead of us must clear, so only a print strictly through the limit counts."""
    return pl.when(improved).then(print_price <= limit + EPS).otherwise(print_price < limit - EPS)


def maker_evidence(maker_signals, markets):
    """For every possible maker order: its hourly quotes and the prints that would fill it.
    Returns {(ticker, signal ts): [(print ts, contracts, that hour's limit), ...]} and the frames for the checks."""
    orders = (pl.DataFrame([{k: r[k] for k in ["ticker", "side", "ts", "price", "improved", "q_lo", "rate"]}
                            for r in maker_signals if r["pass_raw"]])
              .join(markets.select("ticker", "close_ts"), on="ticker")
              .with_columns(ny_midnight(pl.from_epoch("ts").dt.replace_time_zone("UTC").dt.convert_time_zone(TZ).dt.date()
                                        .dt.offset_by("1d")).alias("next_decision"))
              .with_columns(pl.min_horizontal(pl.col("ts") + DAY, "next_decision", pl.col("close_ts").fill_null(BOUNDARY),
                                              pl.lit(BOUNDARY)).alias("expiry"))
              .select("ticker", "side", pl.col("ts").cast(pl.Float64).alias("signal_ts"), "price", "improved", "q_lo", "rate", "expiry")
              .sort("signal_ts"))
    # Hourly quotes. A candle's end_period_ts is the end of its hour, so the candle ending at t is complete at t.
    hourly = (pl.scan_parquet(DATA / "candles_hourly.parquet")
              .filter(pl.col("ticker").is_in(orders["ticker"].unique().implode()))
              .select("ticker", pl.col("end_period_ts").cast(pl.Int64).alias("quote_ts"),
                      pl.col("yes_bid_close").cast(pl.Float64, strict=False).alias("bid"),
                      pl.col("yes_ask_close").cast(pl.Float64, strict=False).alias("ask"))
              .filter(pl.col("quote_ts") < BOUNDARY, pl.col("bid").is_not_null(), pl.col("ask").is_not_null())
              .collect().sort("quote_ts"))
    assert hourly["quote_ts"].max() < BOUNDARY
    # One row per order and hour: the hour starting at signal + k hours, until the order expires. Its quote is the last
    # completed candle at or before the start of the hour; the order rests only if that quote passes the checks.
    hours = (orders.with_columns(pl.col("signal_ts").cast(pl.Int64).alias("s_ts"),
                                 pl.int_ranges(0, ((pl.col("expiry") - pl.col("signal_ts")) / HOUR).ceil().cast(pl.Int64)).alias("hour"))
             .explode("hour").with_columns((pl.col("s_ts") + pl.col("hour") * HOUR).alias("hour_ts")).sort("hour_ts")
             .join_asof(hourly, left_on="hour_ts", right_on="quote_ts", by="ticker", strategy="backward", check_sortedness=False)
             .with_columns(pl.when(pl.col("side") == "yes").then(pl.col("bid")).otherwise(1 - pl.col("ask")).round(6).alias("side_bid"),
                           pl.when(pl.col("side") == "yes").then(pl.col("ask")).otherwise(1 - pl.col("bid")).round(6).alias("side_ask"))
             .with_columns(pl.min_horizontal(pl.col("side_bid") + 0.01, pl.col("side_ask") - 0.01).round(6).alias("limit"))
             .with_columns((pl.col("limit") > pl.col("side_bid") + EPS).alias("improved_hour"),
                           ((pl.col("side_bid") < pl.col("side_ask")) & (pl.col("side_ask") - pl.col("side_bid") <= MAX_ENTRY_SPREAD + EPS)
                            & pl.col("limit").is_between(FAVOURITE_MIN - EPS, FAVOURITE_MAX + EPS)
                            & (pl.col("q_lo") > pl.col("limit") + pl.col("rate") * pl.col("limit") * (1 - pl.col("limit"))))
                           .fill_null(False).alias("quoted")))
    prints = (scan_prints().filter(pl.col("ticker").is_in(orders["ticker"].unique().implode()), ~pl.col("block"))
              .select("ticker", "ts", "contracts", "yes_price",
                      pl.when(pl.col("taker_outcome_side") == "yes").then(pl.lit("no")).otherwise(pl.lit("yes")).alias("side"))
              .collect(engine="streaming").sort("ts"))
    evidence = (prints.join_asof(orders.select("ticker", "side", "signal_ts", "expiry"), left_on="ts", right_on="signal_ts",
                                 by=["ticker", "side"], strategy="backward", allow_exact_matches=False, check_sortedness=False)
                .filter(pl.col("ts") <= pl.col("expiry"))
                .with_columns(pl.col("signal_ts").cast(pl.Int64).alias("s_ts"),
                              (((pl.col("ts") - pl.col("signal_ts")) / HOUR).ceil() - 1).cast(pl.Int64).alias("hour"),   # print in (start, start + 1h]
                              pl.when(pl.col("side") == "yes").then(pl.col("yes_price")).otherwise(1 - pl.col("yes_price")).alias("print_price"))
                .join(hours.select("ticker", "side", "s_ts", "hour", "limit", "improved_hour", "quoted"), on=["ticker", "side", "s_ts", "hour"])
                .filter("quoted", maker_fill_rule(pl.col("print_price"), pl.col("limit"), pl.col("improved_hour")))
                .sort("ticker", "s_ts", "ts"))
    assert (evidence["print_price"] <= evidence["limit"] + EPS).all()                # no fill above the hour's limit
    by_order = defaultdict(list)
    for tk, s_ts, ts, n, limit in evidence.select("ticker", "s_ts", "ts", "contracts", "limit").iter_rows():
        by_order[(tk, s_ts)].append((ts, n, limit))
    print(f"{orders.height:,} possible maker orders over {hours.height:,} order-hours; quoted in {hours['quoted'].mean():.1%} of "
          f"hours; {hourly.height:,} hourly candles; {len(by_order):,} orders have at least one qualifying print "
          f"({evidence['contracts'].sum():,.0f} contracts)")
    return by_order, hourly, hours, evidence


# --- Simulation ---

def size_orders(cands, free_cash, nav, event_risk, category_risk, day_risk):
    """Equal split of free cash over the passing candidates, each event within its EVENT_CAP headroom, each category
    within its CATEGORY_CAP headroom and each (category, settlement date) within its CATEGORY_DAY_CAP headroom (each room
    split equally among that day's candidates); repeat until every remaining order still has q_lo > cost at its
    whole-contract size and rounded fee."""
    live = [c for c in cands if c["pass_raw"]]
    while live:
        equal, keep = free_cash / len(live), []
        per_event, per_category = Counter(c["event_ticker"] for c in live), Counter(c["category"] for c in live)
        per_day = Counter(c["category_day"] for c in live)
        for c in live:
            event_room = max(0.0, EVENT_CAP * nav - event_risk[c["event_ticker"]]) / per_event[c["event_ticker"]]
            category_room = max(0.0, CATEGORY_CAP * nav - category_risk[c["category"]]) / per_category[c["category"]]
            day_room = max(0.0, CATEGORY_DAY_CAP * nav - day_risk[c["category_day"]]) / per_day[c["category_day"]]
            q = affordable(min(equal, event_room, category_room, day_room), c["price"], c["rate"])
            if q:
                c.update(qty=q, planned_fee=fee(q, c["price"], c["rate"]))
                cost = c["price"] + c["planned_fee"] / q
                c["s"] = (c["q_hat"] - cost) / cost
                if c["q_lo"] > cost: keep.append(c)
        if len(keep) == len(live): return keep
        live = keep
    return []


def simulate(strategy, rate, by_day, evidence, market_info, marks, categories, history):
    """One cash ledger: daily decisions, Taker fills at the ask or Maker hourly fills, settlement, interest and marks.
    Returns the daily NAV table, one row per order placed, the event share after each order and the interest earned."""
    cash, interest, fees_paid, prev = float(START_NAV), 0.0, 0.0, DECISIONS[0]
    positions, live, bought, last_mark, records, navs, caps = {}, [], set(), {}, [], [], []
    realised = defaultdict(float)                                  # settled P&L after fees, by category

    def buy(o, q, t, price):
        nonlocal cash, fees_paid
        f = fee(q, price, fee_rates(history, o["series_ticker"], t)[0 if strategy == "Taker" else 1])
        cash -= q * price + f; fees_paid += f
        o["filled"] += q; o["cost"] += q * price; o["fee"] += f; o["max_fill_price"] = max(o["max_fill_price"], price)
        positions[o["ticker"]] = o; bought.add(o["ticker"])
        return q * price + f

    for d in DECISIONS + [BOUNDARY]:
        earned = (cash + sum(p["cost"] for p in positions.values())) * rate * (d - prev) / YEAR
        cash += earned; interest += earned; prev = d
        for o in live:                                             # maker orders from the last decision; all expire by now
            for t, available, limit in evidence.get((o["ticker"], o["ts"]), []):   # fills at that hour's limit
                q = min(o["qty"] - o["filled"], math.floor(available + EPS))
                while q and q * limit + fee(q, limit, o["rate"]) > o["reserve"] + EPS: q -= 1
                if q: o["reserve"] -= buy(o, q, t, limit)
        live = []
        for tk in [tk for tk, p in positions.items() if p["settle_ts"] is not None and p["settle_ts"] <= d]:
            p = positions.pop(tk); p["payout"] = p["filled"] * float(p["result"] == p["side"]); cash += p["payout"]
            realised[p["category"]] += p["payout"] - p["cost"] - p["fee"]
        last_mark.update(marks.get(d, {}))
        mark = lambda p: p["price"] if p["ticker"] not in last_mark else last_mark[p["ticker"]] if p["side"] == "yes" else 1 - last_mark[p["ticker"]]
        nav = cash + sum(p["filled"] * mark(p) for p in positions.values())
        open_pnl = defaultdict(float)                              # open positions marked to market, after fees
        for p in positions.values(): open_pnl[p["category"]] += p["filled"] * mark(p) - p["cost"] - p["fee"]
        navs.append({"ts": d, "nav": nav, "cash": cash, "open_cost": sum(p["cost"] + p["fee"] for p in positions.values()),
                     "positions": len(positions), "interest": interest, "fees": fees_paid,
                     **{f"pnl {c}": realised[c] + open_pnl[c] for c in categories}})
        if d == BOUNDARY:
            for p in positions.values(): p["value_at_end"] = p["filled"] * mark(p)
            break
        risk, category_risk, day_risk = defaultdict(float), defaultdict(float), defaultdict(float)
        for p in positions.values():
            risk[p["event_ticker"]] += p["cost"] + p["fee"]; category_risk[p["category"]] += p["cost"] + p["fee"]
            day_risk[p["category_day"]] += p["cost"] + p["fee"]
        cands = [dict(c) for c in by_day[strategy].get(d, []) if c["ticker"] not in bought]
        for c in size_orders(cands, cash, nav, risk, category_risk, day_risk):
            o = {**c, **market_info[c["ticker"]], "strategy": strategy, "rate_interest": rate, "filled": 0, "cost": 0.0, "fee": 0.0,
                 "payout": None, "value_at_end": None, "max_fill_price": 0.0, "reserve": c["qty"] * c["price"] + c["planned_fee"],
                 "nav_at_order": nav}
            risk[o["event_ticker"]] += o["reserve"]; category_risk[o["category"]] += o["reserve"]
            caps.append(risk[o["event_ticker"]] / nav)
            day_risk[o["category_day"]] += o["reserve"]
            o["category_share"] = category_risk[o["category"]] / nav         # category exposure after this order
            o["category_day_share"] = day_risk[o["category_day"]] / nav      # (category, settlement date) exposure after this order
            records.append(o)
            if strategy == "Taker": buy(o, o["qty"], d, o["price"])
            else: live.append(o)
        navs[-1]["live_reserve"] = sum(o["reserve"] for o in live)          # cash held for live maker orders
    nav = pl.DataFrame(navs).with_columns(pl.from_epoch("ts").dt.replace_time_zone("UTC").dt.convert_time_zone(TZ).dt.date().alias("day"))
    keep = ["strategy", "rate_interest", "ticker", "event_ticker", "series_ticker", "category", "side", "ts",
            "days_to_close", "mid", "price", "improved", "q_hat", "se", "q_lo", "s_raw", "s", "qty", "planned_fee", "filled",
            "cost", "fee", "result", "settle_ts", "payout", "value_at_end", "nav_at_order", "category_share",
            "category_day_share", "max_fill_price"]
    return nav, pd.DataFrame([{k: o[k] for k in keep} for o in records]), np.array(caps), interest


# --- Results ---

def metrics(nav, orders, rate, interest):
    v = nav["nav"].to_numpy(); r = v[1:] / v[:-1] - 1
    vol = r.std(ddof=1) * math.sqrt(365)
    var = -np.quantile(r, 1 - VAR_LEVEL)
    filled = orders[orders["filled"] > 0]
    settled = filled[filled["payout"].notna()]
    return {"total return": v[-1] / START_NAV - 1, "CAGR": (v[-1] / START_NAV) ** (1 / YEARS) - 1, "ann. vol": vol,
            "excess Sharpe": (r.mean() * 365 - rate) / vol, "max drawdown": (1 - v / np.maximum.accumulate(v)).max(),
            "daily VaR 95%": var, "daily ES 95%": -r[r <= -var].mean(), "worst week": (v[7:] / v[:-7] - 1).min(),
            "hit rate": (settled["payout"] > 0).mean(),
            "turnover (x/yr)": (filled["cost"] + filled["fee"]).sum() / nav["nav"].mean() / YEARS,
            "trades": len(filled), "events": filled["event_ticker"].nunique(), "fees ($)": filled["fee"].sum(),
            "interest ($)": interest, "orders posted": len(orders), "final NAV ($)": v[-1]}


def headline_tables(runs):
    """Headline metrics next to Jordan's estimates, and the return in each calendar year."""
    headline = pd.DataFrame({f"{s} {r:.1%}": metrics(nav, o, r, i) for (s, r), (nav, o, caps, i) in runs.items()})
    headline["Jordan's estimate"] = pd.Series(ESTIMATES)
    # Year-end NAV over the previous year-end (2022 starts 1 Jul at START_NAV; 2025 ends at the boundary valuation)
    annual = pd.DataFrame({f"{s} {r:.1%}": nav.group_by(pl.col("day").dt.year().alias("year")).agg(pl.col("nav").last()).sort("year")
                           .to_pandas().set_index("year")["nav"].pipe(lambda v: v / v.shift(fill_value=START_NAV) - 1)
                           for (s, r), (nav, *_) in runs.items()})
    annual.index = [f"{y}{' (from 1 Jul)' if y == 2022 else ' (to 1 May)' if y == 2025 else ''}" for y in annual.index]
    annual.loc["CAGR"] = headline.loc["CAGR", annual.columns]
    return headline, annual


def plot_equity(runs):
    fig, ax = plt.subplots(figsize=(10, 5))
    for (s, r), (nav, *_) in runs.items():
        ax.plot(nav["day"], nav["nav"], lw=1.2, ls="-" if r == 0 else "--", color=COLOURS[s], label=f"{s}, {r:.1%} interest")
    ax.axhline(START_NAV, color="k", lw=0.6)
    ax.set(title="NAV, daily decisions 1 Jul 2022 to 30 Apr 2025 (valued 1 May 2025)", ylabel="NAV ($)")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    save(fig, "equity")


def plot_cumulative_pnl(runs, categories):
    """Total cumulative P&L as % of starting NAV, and by category (0% interest), which adds up to the total every day."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for (s, r), (nav, *_) in runs.items():
        ax.plot(nav["day"], 100 * (nav["nav"] - START_NAV) / START_NAV, lw=1.6, ls="-" if r == 0 else "--", color=COLOURS[s],
                label=f"{s}, {r:.1%} interest" + (" (trading P&L after fees)" if r == 0 else " (incl. interest)"))
    ax.axhline(0, color="k", lw=0.8); ax.yaxis.set_major_formatter(PERCENT)
    ax.set_title("Cumulative P&L, marked to market daily, 1 Jul 2022 to 1 May 2025", fontsize=13)
    ax.set_ylabel("% of starting NAV", fontsize=11); ax.tick_params(labelsize=10)
    ax.grid(axis="y", color="0.9", lw=0.8); ax.legend(fontsize=10, frameon=False)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    save(fig, "cum_pnl")

    cum = {}
    for s in ["Taker", "Maker"]:
        nav = runs[(s, 0.0)][0]
        gap = np.abs(nav.select([f"pnl {c}" for c in categories]).sum_horizontal().to_numpy() - (nav["nav"].to_numpy() - START_NAV)).max()
        assert gap < 1e-6, (s, gap)                        # categories add up to the account every day
        cum[s] = nav.select("day", *[pl.col(f"pnl {c}").alias(c) for c in categories])
    order = [c for c in categories if any((cum[s][c] != 0).any() for s in cum)]   # alphabetical, traded by either strategy
    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    for ax, s in zip(axes, ["Taker", "Maker"]):
        for c in order:
            ax.plot(cum[s]["day"], 100 * cum[s][c] / START_NAV, lw=1.6, color=CATEGORY_COLORS[c], label=c)
        ax.axhline(0, color="k", lw=0.8); ax.yaxis.set_major_formatter(PERCENT)
        ax.set_title(f"{s}, 0% interest", fontsize=12, loc="left")
        ax.set_ylabel("% of starting NAV", fontsize=11); ax.tick_params(labelsize=10)
        ax.grid(axis="y", color="0.9", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], color=CATEGORY_COLORS[c], lw=2) for c in order]
    fig.legend(handles, order, loc="lower center", ncol=5, fontsize=10, frameon=False, title="Category")
    fig.suptitle("Cumulative P&L by category as % of starting NAV, after fees, excl. interest, marked to market daily", fontsize=13)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "cum_pnl_by_category")
    final = pd.DataFrame({s: cum[s].select(order).row(-1) for s in cum}, index=order) / START_NAV
    final.loc["Total"] = final.sum()
    return final


def plot_deployment(runs):
    """Share of NAV in open positions (and, for Maker, plus live orders), 3.5% interest runs."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    deployed = {}
    for ax, s in zip(axes, ["Taker", "Maker"]):
        nav = runs[(s, 0.035)][0].with_columns(((pl.col("nav") - pl.col("cash")) / pl.col("nav")).alias("deployed"),
                                              ((pl.col("nav") - pl.col("cash") + pl.col("live_reserve").fill_null(0)) / pl.col("nav")).alias("with_orders"))
        deployed[f"{s}: open positions"] = nav["deployed"].to_numpy()
        ax.plot(nav["day"], 100 * nav["deployed"], lw=1.4, color=COLOURS[s], label="open positions (marked to market)")
        if s == "Maker":
            deployed[f"{s}: incl. live orders"] = nav["with_orders"].to_numpy()
            ax.plot(nav["day"], 100 * nav["with_orders"], lw=1.2, ls="--", color=COLOURS[s], label="open positions + live unfilled orders")
        ax.yaxis.set_major_formatter(PERCENT); ax.set_ylim(0, None)
        ax.set_title(f"{s}, 3.5% interest", fontsize=12, loc="left"); ax.set_ylabel("% of NAV deployed", fontsize=11)
        ax.grid(axis="y", color="0.9", lw=0.8); ax.legend(fontsize=10, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Share of NAV deployed, daily", fontsize=13); fig.tight_layout()
    save(fig, "deployment")
    return pd.DataFrame({k: {"mean": v.mean(), "median": np.median(v), "min": v.min(), "max": v.max()} for k, v in deployed.items()}).T


def taker_costs(runs):
    """Taker P&L split into gross at mid, the spread (ask paid minus mid) and the taker fee, 0% interest."""
    t = runs[("Taker", 0.0)][1].query("filled > 0").copy()
    t["value"] = t["payout"].fillna(t["value_at_end"])                  # payoff, or the boundary mark if still open
    t["gross"] = t["value"] - t["filled"] * t["mid"]
    t["spread"] = t["cost"] - t["filled"] * t["mid"]
    t["net"] = t["value"] - t["cost"] - t["fee"]
    assert np.allclose(t["gross"] - t["spread"] - t["fee"], t["net"]) and abs(t["net"].sum() - (runs[("Taker", 0.0)][0]["nav"][-1] - START_NAV)) < 1e-6
    t["day"] = pd.to_datetime(t["settle_ts"].fillna(BOUNDARY), unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    cum = 100 * t.groupby("day")[["gross", "spread", "fee", "net"]].sum().cumsum() / START_NAV

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    after_spread = cum["gross"] - cum["spread"]
    top.plot(cum.index, cum["gross"], color="#1baf7a", lw=1.6, label="Gross at mid")
    top.plot(cum.index, after_spread, color="#eda100", lw=1.6, label="After spread")
    top.plot(cum.index, cum["net"], color=COLOURS["Taker"], lw=1.8, label="After spread and fees (net)")
    top.fill_between(cum.index, after_spread, cum["gross"], color="#eda100", alpha=0.15, label="Spread cost")
    top.fill_between(cum.index, cum["net"], after_spread, color="#e34948", alpha=0.15, label="Fee cost")
    top.axhline(0, color="k", lw=0.8); top.yaxis.set_major_formatter(PERCENT)
    top.set_title("Taker, 0% interest: cumulative P&L at mid, after the spread and after fees", fontsize=12, loc="left")
    top.set_ylabel("% of starting NAV"); top.legend(fontsize=9, frameon=False, ncol=2)
    bottom.plot(cum.index, cum["spread"], color="#eda100", lw=1.6, label="Spread paid")
    bottom.plot(cum.index, cum["fee"], color="#e34948", lw=1.6, label="Taker fees")
    bottom.yaxis.set_major_formatter(PERCENT); bottom.set_ylabel("% of starting NAV"); bottom.set_title("Cumulative costs", fontsize=12, loc="left")
    bottom.legend(fontsize=9, frameon=False)
    for ax in (top, bottom): ax.grid(axis="y", color="0.9", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); save(fig, "taker_cost_breakdown")

    costs = pd.DataFrame({"$": t[["gross", "spread", "fee", "net"]].sum()}).rename(index={"fee": "taker fee"})
    costs["% of starting NAV"] = costs["$"] / START_NAV
    costs["% of gross"] = costs["$"] / costs.loc["gross", "$"]
    costs["per $ staked"] = costs["$"] / (t["cost"] + t["fee"]).sum()
    print(f"Median spread paid (ask minus mid) {100 * (t['price'] - t['mid']).median():.1f}c a contract; "
          f"median fee {100 * (t['fee'] / t['filled']).median():.2f}c a contract")
    return costs, t.groupby(t["day"].dt.year)[["gross", "spread", "fee", "net"]].sum().round(0)


def pnl_by_category(orders_all, markets):
    filled = orders_all[orders_all["filled"] > 0].assign(
        value=lambda x: x["payout"].fillna(x["value_at_end"]), pnl=lambda x: x["value"] - x["cost"] - x["fee"],
        run=lambda x: x["strategy"] + " " + (100 * x["rate_interest"]).map("{:.1f}%".format))
    by_category = (filled.groupby(["run", "category"])
                   .agg(trades=("ticker", "size"), events=("event_ticker", "nunique"), staked=("cost", "sum"), fees=("fee", "sum"), pnl=("pnl", "sum"))
                   .assign(return_on_stake=lambda x: x["pnl"] / (x["staked"] + x["fees"])).reset_index())
    traded = markets.filter(pl.col("ticker").is_in(list(filled["ticker"].unique())))
    print(f"Markets that can close early: {traded['can_close_early'].mean():.1%} of traded markets, "
          f"{markets['can_close_early'].mean():.1%} of all markets with candles")
    return filled, by_category


def clustered_mean(r, w, g):
    m = np.sum(w * r) / np.sum(w); e = pd.Series(w * (r - m) / np.sum(w)).groupby(np.asarray(g)).sum()
    return m, np.sqrt(len(e) / (len(e) - 1) * np.sum(e ** 2))


def clustered_slope(s, r, w, g):
    X = np.c_[np.ones(len(s)), s]; W = w / w.mean()
    bread = np.linalg.inv(X.T @ (X * W[:, None])); beta = bread @ (X.T @ (W * r))
    u = pd.DataFrame(X * (W * (r - X @ beta))[:, None]).groupby(np.asarray(g)).sum().to_numpy()
    G, n = len(u), len(s)
    return beta, np.sqrt(np.diag(G / (G - 1) * (n - 1) / (n - 2) * bread @ (u.T @ u) @ bread))


def signal_efficacy(filled, sigs):
    """Realised return against s by decile, for filled orders (0% run, stake-weighted) and all predicted candidates
    (equal weight), with 95% CIs clustered by event, and the clustered slope of realised return on s."""
    samples = {}
    for s in ["Taker", "Maker"]:
        f = filled[(filled["strategy"] == s) & (filled["rate_interest"] == 0) & filled["payout"].notna()]
        samples[("Filled orders (stake-weighted)", s)] = pd.DataFrame({"signal": f["s"], "weight": f["cost"] + f["fee"],
            "ret": (f["payout"] - f["cost"] - f["fee"]) / (f["cost"] + f["fee"]), "event": f["event_ticker"]})
        c = pd.DataFrame(sigs[s]); c = c[c["won"].notna()]
        cost = c["price"] + c["rate"] * c["price"] * (1 - c["price"])
        samples[("All predicted candidates (equal weight)", s)] = pd.DataFrame({"signal": c["s_raw"], "weight": 1.0,
            "ret": (c["won"] - cost) / cost, "event": c["event_ticker"]})
    bins, slopes = [], []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for (panel, s), d in samples.items():
        ax = axes[0 if panel.startswith("Filled") else 1]
        d = d.assign(bin=pd.qcut(d["signal"].rank(method="first"), 10, labels=False))
        t = pd.DataFrame([{"sample": panel, "strategy": s, "bin": b, "n": len(x), "events": x["event"].nunique(),
                           "signal_mean": np.average(x["signal"], weights=x["weight"]),
                           **dict(zip(["realised", "se"], clustered_mean(x["ret"].to_numpy(), x["weight"].to_numpy(), x["event"])))}
                          for b, x in d.groupby("bin")])
        beta, se = clustered_slope(d["signal"].to_numpy(), d["ret"].to_numpy(), d["weight"].to_numpy(), d["event"])
        bins.append(t); slopes.append({"sample": panel, "strategy": s, "observations": len(d), "events": d["event"].nunique(),
                                       "intercept": beta[0], "slope": beta[1], "slope_se": se[1], "slope_t": beta[1] / se[1]})
        ax.errorbar(100 * t["signal_mean"], 100 * t["realised"], yerr=196 * t["se"], fmt="o-", capsize=3,
                    color=COLOURS[s], label=f"{s}: slope {beta[1]:.2f} (SE {se[1]:.2f})")
    for ax, title in zip(axes, ["Filled orders (stake-weighted)", "All predicted candidates (equal weight)"]):
        lo, hi = ax.get_xlim(); ax.plot([lo, hi], [lo, hi], "--", color="grey", lw=1, label="realised = predicted")
        ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set(title=title, xlabel="Entry signal s, % (decile mean)", ylabel="Realised return on stake, %"); ax.legend(fontsize=9)
    fig.suptitle("Signal efficacy, settled before 1 May 2025 (95% CI clustered by event)"); fig.tight_layout()
    save(fig, "signal_efficacy")
    return pd.concat(bins), pd.DataFrame(slopes)


def validate(runs, candles, markets, universe, train_ts, fits, predicted, fee_changes, hourly, hours, evidence):
    """Checks that nothing at or after the boundary is used, that the rules held and that the accounts add up."""
    assert scan_prints().select(pl.col("ts").max()).collect().item() < BOUNDARY
    assert candles["ts"].max() < BOUNDARY and evidence["ts"].max() < BOUNDARY
    assert hourly["quote_ts"].max() < BOUNDARY and hours["hour_ts"].max() < BOUNDARY             # no hourly quote at or after the boundary
    assert (evidence["print_price"] <= evidence["limit"] + EPS).all() and evidence["quoted"].all()   # fills only at or under a live hour's limit
    assert fee_changes.is_empty() or fee_changes["effective_ts"].max() < BOUNDARY
    assert (markets["settle_ts"].drop_nulls() < BOUNDARY).all() and (markets["close_ts"].drop_nulls() < BOUNDARY).all()
    assert markets["scheduled_ts"].is_not_null().all() and (markets["scheduled_ts"] < BOUNDARY).all()
    assert markets.filter(pl.col("settle_ts").is_null())["result"].null_count() == markets["settle_ts"].null_count()   # unknown outcomes masked
    assert universe["ts"].max() < BOUNDARY and train_ts.max() < BOUNDARY and predicted["ts"].max() < BOUNDARY
    assert (fits["max_obs_ts"] < fits["ts"]).all() and (fits["max_settle_ts"] < fits["ts"]).all()   # training settled before prediction
    m = predicted.filter("maker_ok")                                       # maker limit: bid + 1c, or the bid on a 1c spread
    assert ((m["maker_price"] - (m["side_bid"] + 0.01)).abs() < 1e-6).filter(m["improved"]).all()
    assert ((m["maker_price"] - m["side_bid"]).abs() < 1e-6).filter(~m["improved"]).all()
    assert ((m["side_ask"] - m["side_bid"] > 0.01 + EPS) == m["improved"]).all()
    assert (m["maker_price"] <= m["side_ask"] - 0.01 + EPS).all() and m["maker_price"].is_between(FAVOURITE_MIN - EPS, FAVOURITE_MAX + EPS).all()
    checks = []
    for (s, r), (nav, o, caps, interest) in runs.items():
        f = o[o["filled"] > 0]
        gross = (f["payout"].fillna(f["value_at_end"]) - f["cost"]).sum()
        identity = nav["nav"][-1] - START_NAV - (gross - f["fee"].sum() + interest)
        assert abs(identity) < 1e-6, identity                              # NAV - capital = gross P&L - fees + interest
        assert caps.max() <= EVENT_CAP + 1e-9
        assert o["category_share"].max() <= CATEGORY_CAP + 1e-9
        assert o["category_day_share"].max() <= CATEGORY_DAY_CAP + 1e-9
        assert o.groupby("ticker")["filled"].apply(lambda x: (x > 0).sum()).max() == 1   # each ticker bought once
        assert (o["ts"] >= FIRST_TRADE).all() and (o["ts"] < BOUNDARY).all() and (o["filled"] <= o["qty"]).all()
        assert (o["q_lo"] < o["q_hat"]).all() and (o["q_lo"] > o["price"] + o["planned_fee"] / o["qty"]).all()   # entry rule held
        assert f["payout"].isna().eq(f["settle_ts"].isna()).all()          # payouts only for settlements before the boundary
        assert (f["max_fill_price"] <= FAVOURITE_MAX + EPS).all() and (f["cost"] / f["filled"] <= f["max_fill_price"] + EPS).all()
        checks.append({"run": f"{s} {r:.1%}", "NAV identity error ($)": identity, "max event share": caps.max(),
                       "max category share": o["category_share"].max(), "max category-day share": o["category_day_share"].max(),
                       "filled orders": len(f), "open at boundary": int(f["payout"].isna().sum())})
    return pd.DataFrame(checks)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    observed = observed_volume()
    candles, markets = load_candles_and_markets()
    universe = build_universe(candles, markets, observed)
    categories = sorted(universe["category"].unique().to_list())
    assert set(categories) <= set(CATEGORY_COLORS), set(categories) - set(CATEGORY_COLORS)

    fits, predicted, train_ts = calibration.daily_fits(universe, categories, DECISIONS)
    print(f"{fits.height:,} daily fits on {len(DECISIONS):,} decision days; {predicted.height:,} ticker-days get a prediction")
    fits.write_csv(OUT / "model_fits.csv")
    show("Coefficient stability (daily fits)", calibration.coefficient_stability(fits, categories, TZ, save).round(4))

    fee_changes, history = load_fee_history()
    sigs = signals(predicted, history)
    evidence, hourly, hours, evidence_rows = maker_evidence(sigs["Maker"], markets)

    market_info = {r["ticker"]: r for r in markets.select("ticker", "event_ticker", "series_ticker", "category", "result",
                                                          "settle_ts").iter_rows(named=True)}
    held = {r["ticker"] for rows in sigs.values() for r in rows}
    marks = defaultdict(dict)          # decision ts -> {ticker: Yes mark (last price, else mid)}
    for tk, ts, bid, ask, last in candles.filter(pl.col("ticker").is_in(list(held))).select("ticker", "ts", "bid", "ask", "last").iter_rows():
        mark = last if last is not None and 0 <= last <= 1 else (bid + ask) / 2 if None not in (bid, ask) and bid < ask else None
        if mark is not None: marks[ts][tk] = mark
    by_day = {s: defaultdict(list) for s in sigs}
    for s, rows in sigs.items():
        for r in sorted(rows, key=lambda r: (r["event_ticker"], r["ticker"])): by_day[s][r["ts"]].append(r)

    runs = {}
    for strategy in ["Taker", "Maker"]:
        for rate in INTEREST_RATES:
            runs[(strategy, rate)] = simulate(strategy, rate, by_day, evidence, market_info, marks, categories, history)
            print(f"{strategy} at {rate:.1%}: final NAV ${runs[(strategy, rate)][0]['nav'][-1]:,.0f}")

    headline, annual = headline_tables(runs)
    headline.to_csv(OUT / "headline.csv"); annual.to_csv(OUT / "annual_returns.csv")
    show("Headline (walk-forward, 1 Jul 2022 to 30 Apr 2025, valued 1 May 2025)", headline)
    show("Return by calendar year", annual)
    plot_equity(runs)
    show("Final cumulative P&L by category, % of starting NAV (0% interest)", plot_cumulative_pnl(runs, categories))
    show("Share of NAV deployed (3.5% interest)", plot_deployment(runs))
    costs, by_year = taker_costs(runs)
    show("Taker costs (0% interest)", costs); show("Taker costs by settlement year ($)", by_year)

    orders_all = pd.concat([o for _, o, _, _ in runs.values()], ignore_index=True)
    orders_all.to_csv(OUT / "orders.csv", index=False)
    filled, by_category = pnl_by_category(orders_all, markets)
    by_category.to_csv(OUT / "pnl_by_category.csv", index=False)
    show("P&L by category after fees, before interest ($)", by_category.pivot(index="category", columns="run", values="pnl").round(0))
    bins, slopes = signal_efficacy(filled, sigs)
    bins.to_csv(OUT / "signal_efficacy_bins.csv", index=False); slopes.to_csv(OUT / "signal_efficacy_slopes.csv", index=False)
    show("Signal efficacy slopes", slopes.round(3))

    show("Checks", validate(runs, candles, markets, universe, train_ts, fits, predicted, fee_changes, hourly, hours, evidence_rows))
    print(f"\nAll checks passed. Runtime {(time.time() - t0) / 60:.1f} min. Outputs in {OUT}/")


if __name__ == "__main__":
    main()
