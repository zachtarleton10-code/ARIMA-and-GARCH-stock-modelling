import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA

# --- Data Loading Functions ---

def get_stock_data(ticker, start="2020-01-01", end="2025-01-01", interval="1d"):
    data = yf.download(ticker, start=start, end=end, interval=interval)
    if data.empty:
        print(f"No data found for {ticker}.")
        return None, None
    return data.index.to_pydatetime(), data["Adj Close"].values

def read_stock_csv_pandas(filename):
    try:
        df = pd.read_csv(filename, parse_dates=['Date'])
    except FileNotFoundError:
        print(f"File '{filename}' not found.")
        return None, None, None

    df = df.dropna(subset=['Close'])
    return df['Date'].to_numpy(), df['Close'].to_numpy(), None

# --- Preprocessing ---

def compute_returns(prices):
    return np.diff(np.log(prices))

def fit_arima_garch_and_plot_returns(dates, prices, arima_order=(5,0,0), forecast_steps=50, ticker="Stock"):
    if dates is None or prices is None:
        print("No data to model.")
        return
    
    # Compute log returns
    returns = np.diff(np.log(prices))
    
    # Fit ARIMA on returns
    arima_model = ARIMA(returns, order=arima_order)
    arima_fit = arima_model.fit()
    residuals = arima_fit.resid
    
    # Scale residuals for GARCH to improve convergence
    scale_factor = 100
    scaled_residuals = residuals * scale_factor
    
    # Fit GARCH(1,1) on scaled residuals
    garch_model = arch_model(scaled_residuals, vol='Garch', p=1, q=1)
    garch_fit = garch_model.fit(disp='off')
    
    # ARIMA mean forecast
    arima_forecast = arima_fit.forecast(steps=forecast_steps)
    
    # GARCH volatility forecast (scale back)
    garch_forecast = garch_fit.forecast(horizon=forecast_steps)
    sigma_forecast = np.sqrt(garch_forecast.variance.values[-1,:]) / scale_factor
    
    # Simulate future returns with ARIMA mean + GARCH volatility
    np.random.seed(42)  # reproducible
    simulated_returns = arima_forecast + sigma_forecast * np.random.normal(size=forecast_steps)
    
    # Convert simulated returns to price path
    last_price = prices[-1]
    simulated_prices = [last_price * np.exp(simulated_returns[0])]
    for r in simulated_returns[1:]:
        simulated_prices.append(simulated_prices[-1] * np.exp(r))
    simulated_prices = np.array(simulated_prices)
    
    # Forecast dates
    forecast_dates = pd.date_range(start=dates[-1], periods=forecast_steps + 1, freq='D')[1:]
    
    # Plot prices and returns
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Prices
    axs[0].plot(dates, prices, label="Actual Prices", color="blue")
    axs[0].plot(forecast_dates, simulated_prices, label="ARIMA+GARCH Forecast", color="orange", linestyle="--")
    axs[0].set_title(f"{ticker} Stock Price and Forecast")
    axs[0].set_ylabel("Price (USD)")
    axs[0].grid(True, linestyle="--", alpha=0.6)
    axs[0].legend()
    
    # Returns
    axs[1].plot(dates[1:], returns, label="Actual Returns", color="red")
    axs[1].plot(forecast_dates, simulated_returns, label="Forecast Returns", color="green", linestyle="--")
    axs[1].set_title(f"{ticker} Log Returns and Forecast")
    axs[1].set_xlabel("Date")
    axs[1].set_ylabel("Returns")
    axs[1].grid(True, linestyle="--", alpha=0.6)
    axs[1].legend()
    
    plt.tight_layout()
    plt.show()
    
    return arima_fit, garch_fit, simulated_prices, simulated_returns

def rolling_arima_garch_forecast(returns, arima_order=(1,0,1), garch_order=(1,1), 
                                 train_size=0.8, scale_factor=100):
    """
    Perform rolling 1-step-ahead ARIMA+GARCH forecasts.
    
    returns: np.array of log returns
    arima_order: ARIMA(p,d,q)
    garch_order: (p,q) for GARCH
    train_size: fraction of data used for training
    scale_factor: factor to rescale returns for GARCH stability
    """
    n = len(returns)
    split = int(train_size * n)
    
    train, test = returns[:split], returns[split:]
    forecasts, actuals, vol_forecasts = [], [], []
    
    for i in range(len(test)):
        # expanding window: use all data up to point i
        history = np.concatenate([train, test[:i]])
        
        # --- Fit ARIMA on training history ---
        arima_model = ARIMA(history, order=arima_order)
        arima_fit = arima_model.fit()
        
        # one-step mean forecast
        arima_forecast = arima_fit.forecast(steps=1)[0]
        
        # --- Fit GARCH on ARIMA residuals ---
        residuals = arima_fit.resid * scale_factor
        garch_model = arch_model(residuals, vol="Garch", p=garch_order[0], q=garch_order[1])
        garch_fit = garch_model.fit(disp="off")
        
        # one-step volatility forecast
        garch_forecast = garch_fit.forecast(horizon=1)
        sigma_forecast = np.sqrt(garch_forecast.variance.values[-1,0]) / scale_factor
        
        # Save forecasts
        forecasts.append(arima_forecast)
        vol_forecasts.append(sigma_forecast)
        actuals.append(test[i])
    
    forecasts = np.array(forecasts)
    vol_forecasts = np.array(vol_forecasts)
    actuals = np.array(actuals)
    
    # --- Evaluation ---
    mse = np.mean((forecasts - actuals)**2)
    mae = np.mean(np.abs(forecasts - actuals))
    
    print(f"Rolling forecast MSE: {mse:.6f}")
    print(f"Rolling forecast MAE: {mae:.6f}")
    
    # --- Plot ---
    plt.figure(figsize=(12,6))
    plt.plot(actuals, label="Actual Returns", color="blue")
    plt.plot(forecasts, label="Predicted Mean (ARIMA)", color="orange")
    plt.fill_between(range(len(vol_forecasts)), 
                     forecasts - 2*vol_forecasts, 
                     forecasts + 2*vol_forecasts, 
                     color="orange", alpha=0.2, label="±2σ GARCH Volatility Band")
    plt.title("Rolling ARIMA+GARCH 1-step Forecasts")
    plt.xlabel("Time (test set)")
    plt.ylabel("Log Returns")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()
    
    return forecasts, actuals, vol_forecasts

# --- Main ---

if __name__ == "__main__":
    # Read CSV
    dates, prices, _ = read_stock_csv_pandas("data2.csv")
    if dates is None or prices is None:
        exit()
    
    # Ensure dates and prices are sorted
    sorted_indices = np.argsort(dates)
    dates = dates[sorted_indices]
    prices = prices[sorted_indices]
    
    # Compute returns and print mean/std
    returns = np.diff(np.log(prices))
    
    # Fit ARIMA+GARCH and plot forecasts
    arima_fit, garch_fit, simulated_prices, forecast_cum_returns = fit_arima_garch_and_plot_returns(
        dates, prices, arima_order=(5,0,0), forecast_steps=50, ticker="CSV Stock"
    )

    rolling_arima_garch_forecast(returns, arima_order=(5,0,0), garch_order=(1,1))