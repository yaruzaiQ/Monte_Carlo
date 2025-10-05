Monte Carlo Option Pricing with Real Data

Overview
This project estimates the price of a European call option using a Monte Carlo simulation and compares it to the Black-Scholes formula.
All inputs are fetched from Yahoo Finance (price, volatility, interest rate, dividend yield).
Runs in one Python file with only numpy and yfinance.

How it works

1. Fetch historical data for a stock (e.g. AAPL).
2. Estimate volatility from daily log returns.
3. Simulate many possible future prices under the risk-neutral model
   S_T = S0 * exp((r - q - 0.5*sigma^2)*T + sigma*sqrt(T)*Z)
4. Compute the payoff max(S_T - K, 0).
5. Discount and average to get the Monte Carlo price.
6. Compare to the Black-Scholes price.

Example Output
Ticker: AAPL
S0: 227.11  K: 238.47  T: 0.5y  N: 100000
Realized sigma: 0.1913  r: 0.0432  q: 0.0050
Monte Carlo price: 8.7214
Black-Scholes price: 8.6998

Run
pip install yfinance numpy
python montecarlo_option.py

