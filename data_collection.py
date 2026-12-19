
import yfinance as yf
import pandas as pd

# Select stock
ticker = "AAPL"

print(f"Downloading {ticker} stock data...")

# Download 5 years of historical data
stock = yf.download(ticker, period="5y")

# Display the data
print(stock.head())

# Save data to CSV
stock.to_csv("AAPL.csv")

print("Stock data downloaded successfully!")
