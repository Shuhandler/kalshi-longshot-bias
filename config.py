"""
Settings shared by sample.py, replicate.py, calibration.py and backtest.py.

Every constant is defined once here. download_data.py keeps its own download settings at its top.
"""
import datetime as dt
from pathlib import Path

# --- Paths ---
DATA = Path("data")
RESULTS = Path("results")

# --- Sample dates ---
PAPER_START = dt.datetime(2021, 1, 1, tzinfo=dt.timezone.utc)   # Kalshi launched July 2021; nothing earlier exists
PAPER_END = dt.datetime(2025, 5, 1, tzinfo=dt.timezone.utc)     # paper sample ends April 2025
OOS_END = dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)      # out of sample: May 2025 to 31 Oct 2026
PERIODS = {"paper": (PAPER_START, PAPER_END), "oos": (PAPER_END, OOS_END)}

# --- What to include (data/markets.parquet holds everything; these choose what goes into the sample) ---
INCLUDE_SPORTS = True           # the Sports category (in the paper's sample from January 2025)
INCLUDE_HOURLY_SERIES = True    # daily markets inside series Kalshi tags hourly or 15-minute (crypto, indices);
                                # the paper keeps them because it filters on time open, not on series

# --- Paper sample filters (Bürgi, Deng and Whelan, section 3.1) ---
MIN_VOLUME_DOLLARS = 1_000  # Kalshi reports volume in contracts, each with $1 notional
MAX_FINAL_SPREAD = 0.20
MIN_HOURS_OPEN = 24
SNAPSHOT_DAYS = 10          # prices at the last trade and 1 to 10 days before it

# --- Fees ---
# Kalshi fee schedule (PDF, trading fees "effective July 7, 2026"; read 2026-11-14, see REVIEW.md M1):
#   taker = round up(M x 0.07   x C x P x (1 - P)), M = the series' fee multiplier (usually 1)
#   maker = round up(M x 0.0175 x C x P x (1 - P)), only on series with fee type quadratic_with_maker_fees
# The paper (section 3.3) prices the round-up to the cent on an order of 100 contracts; we keep that convention.
# Kalshi now rounds to $0.000001 per fill with a per-order accumulator, so this slightly overstates small fees.
# backtest.py rounds up to the cent on each actual order or fill, with the rate from the dated schedule (else 0.07 / 0).
TAKER_FEE_RATE = 0.07
MAKER_FEE_RATE = 0.0175
FEE_ORDER_SIZE = 100
MAKER_FEES_START = dt.datetime(2025, 5, 1, tzinfo=dt.timezone.utc)   # paper: makers paid nothing before May 2025
PAPER_FLAT_FEES = True      # paper period: the paper's flat 0.07 taker fee, no maker fee, no multipliers

# --- Interest (Kalshi APY page, read 2026-11-14): 3.50% on cash and open positions marked at last price (backtest.py: on
#     cash plus open cost),
#     "variable and can change at any time"; no rate history is published. Report results at both bounds. ---
INTEREST_RATES = (0.0, 0.035)

# --- Favourite band (replicate.py's favourites table and the backtest's price band, inclusive) ---
FAVOURITE_MIN, FAVOURITE_MAX = 0.85, 0.97

# --- Table 2 price ranges. Symmetric around 50c: "41c-50c" holds 41-49c and "50c-59c" holds 50-59c,
#     which is how the paper's counts add up. ---
PRICE_RANGES = ["1c-10c", "11c-20c", "21c-30c", "31c-40c", "41c-50c",
                "50c-59c", "60c-69c", "70c-79c", "80c-89c", "90c-99c"]

# --- Paper categories (Table 8). Kalshi's Elections counts as Politics; the rest is Other. ---
PAPER_CATEGORY = {"Financials": "Financials", "Climate and Weather": "Climate & Weather", "Crypto": "Crypto",
                  "Politics": "Politics", "Elections": "Politics", "Entertainment": "Entertainment",
                  "Economics": "Economics", "Sports": "Sports"}
# Sports gets its own group here. The paper's "Other" almost certainly included sports (from January 2025), so
# Table 8 also reports "Other incl. Sports" against the paper's Other.
NUMERICAL_STRIKES = ["greater", "greater_or_equal", "less", "less_or_equal", "between"]

# --- The paper's published numbers, for comparison (January 2026 version) ---
PAPER = {
    "counts": {"events": 12_403, "Yes contracts": 46_282, "Yes prices": 156_986, "Yes and No prices": 313_972},
    "table_1": [19_338, 12_861, 1_723, 1_083, 1_311, 1_288, 1_461, 159, 150, 154, 6_754],
    "table_2": [106_209, 20_395, 12_558, 10_049, 7_199, 8_351, 10_049, 12_558, 20_395, 106_209],
    "average_returns": {"all contracts, pre-fee": -0.20, "Takers, post-fee": -0.3146,
                        "Makers": -0.0964, "Makers at 50c and over": 0.026},
    "table_4_psi": {"All": 0.034, "Single": 0.045, "Non-exclusive": 0.036, "Exclusive numerical": 0.014,
                    "Exclusive other": 0.020, "All exclusive": 0.017},
    "table_4_constant": -1.736,
    "table_5_psi": [0.036, 0.017, 0.041, 0.036, 0.032, 0.029, 0.021, 0.037, 0.035, 0.040, 0.038],
    "table_3_mean_volume": [1_199, 1_735, 2_455, 3_593, 5_454, 8_481, 13_387, 21_286, 35_960, 526_245],
    "table_6_psi": [0.045, 0.039, 0.032, 0.036, 0.032],
    "table_7_psi": [0.036, 0.033, 0.038, 0.034, 0.043],
    "table_8_psi": {"Financials": 0.032, "Climate & Weather": 0.031, "Crypto": 0.058, "Politics": 0.022,
                    "Entertainment": 0.020, "Economics": 0.034, "Other": 0.053},
    "table_9_psi": {2021: 0.041, 2022: 0.023, 2023: 0.036, 2024: 0.048, 2025: 0.021},
    "table_10_maker_share": [43.5, 46.7, 48.9, 47.8, 49.5, 50.4, 52.2, 51.1, 53.3, 56.5],
}

# --- Backtest (backtest.py, PLAN step 8; the final rules of backtest_v2.ipynb, Jordan 2026-12-02). Paper period only. ---
BACKTEST_START = dt.date(2022, 7, 1)     # first daily decision (00:00 New York); 12 months of history exist from July 2021
BACKTEST_END = dt.date(2025, 4, 30)      # last daily decision
BOUNDARY_DATE = "2025-05-01"             # valuation at 00:00 New York; nothing at or after it is used
START_NAV = 100_000                      # dollars per account (Taker and Maker)
MIN_DAYS_TO_CLOSE, MAX_DAYS_TO_CLOSE = 1, 21   # days to the scheduled close (expected_expiration_time)
MIN_OBSERVED_CONTRACTS = 1_000           # contracts traded in the market before the decision (from data/trades)
MAX_ENTRY_SPREAD = 0.20                  # bid-ask spread on the decision's candle (and on each hourly maker quote)
EVENT_CAP = 0.03                         # share of NAV per event (open cost and fees, plus orders placed that day)
CATEGORY_CAP = 0.20                      # share of NAV per Kalshi category: limits correlated exposure
CATEGORY_DAY_CAP = 0.04                  # share of NAV per (category, settlement date): same-day bets like CPI release days
VAR_LEVEL = 0.95                         # daily historical VaR and expected shortfall
ESTIMATES = {"excess Sharpe": 1.0, "max drawdown": 0.20, "daily VaR 95%": 0.005, "daily ES 95%": 0.01,
             "worst week": -0.07, "hit rate": 0.91, "turnover (x/yr)": 3.0}   # Jordan's pre-backtest estimates

# --- Calibration model (calibration.py, PLAN step 9). Refitted every day; the procedure is fixed, the coefficients are not. ---
TRAIN_DAYS = 365                         # rolling window: rows observed in the previous 365 days and settled before the decision
MIN_CATEGORY_EVENTS = 25                 # a category is fitted (and traded) that day only with this many events in its window
RIDGE = 10.0                             # penalty λ/2·Σ(slope − 1)² + λ/2·(10·b_days)²; about 23 rows of "price is right" at 90c
ENTRY_Z = 1.96                           # trade only if sigmoid(η − ENTRY_Z·se) beats the all-in cost per contract

# --- Plots: one fixed colour per Kalshi category (tab10 for the categories the model fits, lighter tab20 shades for the rest) ---
CATEGORY_COLORS = {"Climate and Weather": "#17becf", "Crypto": "#8c564b", "Economics": "#1f77b4", "Elections": "#9467bd",
                   "Entertainment": "#ff7f0e", "Financials": "#2ca02c", "Health": "#e377c2", "Politics": "#d62728",
                   "Science and Technology": "#bcbd22", "Sports": "#7f7f7f", "Commodities": "#c49c94", "Companies": "#98df8a",
                   "Mentions": "#c5b0d5", "Transportation": "#ffbb78", "World": "#aec7e8"}
