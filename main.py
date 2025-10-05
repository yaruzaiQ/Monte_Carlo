# Monte Carlo European Call with real data (yfinance)
# One file. Run:  pip install yfinance numpy

import numpy as np
import yfinance as yf
from math import log, sqrt, exp, erf

# === User inputs ===
TICKER = "AAPL"  # underlying
T = 0.5  # years to maturity
N = 100_000  # simulations
K = None  # strike; if None -> 5% OTM

# === Data ===
hist = yf.download(TICKER, period="2y", interval="1d", auto_adjust=True, progress=False)
close = hist["Close"].dropna()
if close.empty:
    raise SystemExit("No price data.")
S0 = float(close.iloc[-1])
if K is None:
    K = round(S0 * 1.05, 2)

# Realized vol from daily log-returns (annualized, 252d)
logret = np.log(close).diff().dropna().to_numpy()
sigma = float(logret.std(ddof=1) * sqrt(252))

# Risk-free from ^IRX (13-week T-bill). Fallback 3% if unavailable.
try:
    irx = (
        yf.download("^IRX", period="10d", interval="1d", progress=False)["Close"]
        .dropna()
        .iloc[-1]
    )
    r = float(irx) / 100.0
except Exception:
    r = 0.03

# Dividend yield q from trailing 365d dividends / S0
try:
    divs = yf.Ticker(TICKER).dividends
    q = (
        float(
            divs[divs.index >= (divs.index.max() - np.timedelta64(365, "D"))].sum() / S0
        )
        if len(divs)
        else 0.0
    )
except Exception:
    q = 0.0

# === Monte Carlo (risk-neutral GBM with dividend yield q) ===
Z = np.random.standard_normal(N)
drift = (r - q - 0.5 * sigma**2) * T
diff = sigma * sqrt(T) * Z
ST = S0 * np.exp(drift + diff)
payoff = np.maximum(ST - K, 0.0)
price_mc = exp(-r * T) * payoff.mean()


# === Black–Scholes closed form (for verification) ===
def Nd(x):  # standard normal CDF via erf
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


if sigma > 0 and T > 0:
    d1 = (log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    price_bs = S0 * exp(-q * T) * Nd(d1) - K * exp(-r * T) * Nd(d2)
else:
    price_bs = max(S0 - K, 0.0) * exp(-r * T)

# === Output ===
print(f"Ticker: {TICKER}")
print(f"S0: {S0:.4f}  K: {K:.2f}  T: {T}y  N: {N}")
print(f"Realized sigma: {sigma:.4f}  r: {r:.4f}  q: {q:.4f}")
print(f"Monte Carlo price: {price_mc:.4f}")
print(f"Black–Scholes price: {price_bs:.4f}")
