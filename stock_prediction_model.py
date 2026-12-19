import yfinance as yf
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight

# Stocks we want the model to learn from
tickers = [
    "AAPL", "MSFT", "NVDA", "AMZN",
    "GOOGL", "META", "TSLA"
]

prediction_days = 5

# Download additional market data
market_data = {
    "SP500": "^GSPC",
    "NASDAQ": "^IXIC",
    "VIX": "^VIX"
}

market_features = pd.DataFrame()

for name, symbol in market_data.items():

    market = yf.download(
        symbol,
        period="10y",
        auto_adjust=True,
        progress=False
    )

    if isinstance(market.columns, pd.MultiIndex):
        market.columns = market.columns.get_level_values(0)

    market_features[name + "_Change"] = (
        market["Close"].pct_change()
    )

    market_features[name + "_Momentum"] = (
        market["Close"].pct_change(5)
    )

    market_features[name + "_Volatility"] = (
        market["Close"].pct_change().rolling(10).std()
    )

# Store the data from each company
all_stocks = []

for ticker in tickers:

    print(f"Downloading data for {ticker}...")

    stock = yf.download(
        ticker,
        period="10y",
        auto_adjust=True,
        progress=False
    )

    if stock.empty:
        print(f"No data found for {ticker}")
        continue

    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = stock.columns.get_level_values(0)

    stock = stock[
        ["Open", "High", "Low", "Close", "Volume"]
    ].copy()

    # Calculate daily price changes
    stock["Daily_Change"] = stock["Close"].pct_change()

    stock["Previous_Day_Change"] = (
        stock["Daily_Change"].shift(1)
    )

    stock["Previous_2_Day_Change"] = (
        stock["Daily_Change"].shift(2)
    )

    stock["Previous_3_Day_Change"] = (
        stock["Daily_Change"].shift(3)
    )

    # Calculate moving averages
    for days in [5, 10, 20, 50]:

        stock[f"Moving_Average_{days}"] = (
            stock["Close"] /
            stock["Close"].rolling(days).mean()
        )

    # Calculate RSI
    change = stock["Close"].diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    average_gain = gain.rolling(14).mean()
    average_loss = loss.rolling(14).mean()

    rs = average_gain / average_loss

    stock["RSI"] = 100 - (100 / (1 + rs))

    # Calculate MACD
    ema_12 = stock["Close"].ewm(
        span=12, adjust=False
    ).mean()

    ema_26 = stock["Close"].ewm(
        span=26, adjust=False
    ).mean()

    stock["MACD"] = (
        ema_12 - ema_26
    ) / stock["Close"]

    stock["MACD_Signal"] = stock["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    # Calculate volatility and momentum
    stock["Volatility"] = (
        stock["Daily_Change"].rolling(10).std()
    )

    stock["Volume_Change"] = (
        stock["Volume"].pct_change()
    )

    stock["Momentum_5"] = (
        stock["Close"].pct_change(5)
    )

    stock["Momentum_10"] = (
        stock["Close"].pct_change(10)
    )

    stock["Daily_Range"] = (
        stock["High"] - stock["Low"]
    ) / stock["Close"]

    # Add the additional market information
    stock = stock.join(market_features)

    # Predict future stock movement
    stock["Next_Close"] = (
        stock["Close"].shift(-prediction_days)
    )

    stock["Target_Date"] = (
        stock.index.to_series().shift(-prediction_days)
    )

    stock = stock.dropna(subset=["Next_Close"])

    stock["Target"] = (
        stock["Next_Close"] > stock["Close"]
    ).astype(int)

    stock["Ticker"] = ticker

    # Remove missing or invalid data
    stock = stock.replace([np.inf, -np.inf], np.nan)
    stock = stock.dropna()

    all_stocks.append(stock)

# Combine all company data
data = pd.concat(all_stocks).sort_index()

# Select information the models will learn from
features = [
    "Daily_Change",
    "Previous_Day_Change",
    "Previous_2_Day_Change",
    "Previous_3_Day_Change",
    "Moving_Average_5",
    "Moving_Average_10",
    "Moving_Average_20",
    "Moving_Average_50",
    "RSI",
    "MACD",
    "MACD_Signal",
    "Volatility",
    "Volume_Change",
    "Momentum_5",
    "Momentum_10",
    "Daily_Range",
    "SP500_Change",
    "SP500_Momentum",
    "SP500_Volatility",
    "NASDAQ_Change",
    "NASDAQ_Momentum",
    "NASDAQ_Volatility",
    "VIX_Change",
    "VIX_Momentum",
    "VIX_Volatility"
]

# Split all companies using the same dates
dates = data.index.unique().sort_values()

split_index = int(len(dates) * 0.8)
split_date = dates[split_index]

train = data[
    (data.index < split_date) &
    (data["Target_Date"] < split_date)
]

test = data[data.index >= split_date]

X_train = train[features]
y_train = train["Target"]

X_test = test[features]
y_test = test["Target"]

# Create the machine learning models
models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        random_state=42,
        eval_metric="logloss"
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=3,
        random_state=42
    ),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )
}

# Compare models using dates instead of individual rows
train_dates = train.index.unique().sort_values()

time_split = TimeSeriesSplit(
    n_splits=5,
    gap=prediction_days
)

best_model = None
best_model_name = ""
best_accuracy = -1

print("\nComparing Machine Learning Models:\n")

for name, model in models.items():

    scores = []

    for train_index, validation_index in time_split.split(
        train_dates
    ):

        validation_start = train_dates[validation_index[0]]

        training_data = train[
            train.index.isin(train_dates[train_index]) &
            (train["Target_Date"] < validation_start)
        ]

        validation_data = train[
            train.index.isin(train_dates[validation_index])
        ]

        current_model = clone(model)

        # Balance the training data
        weights = compute_sample_weight(
            class_weight="balanced",
            y=training_data["Target"]
        )

        if name == "Random Forest":
            current_model.fit(
                training_data[features],
                training_data["Target"]
            )

        elif name == "Logistic Regression":
            current_model.fit(
                training_data[features],
                training_data["Target"],
                logisticregression__sample_weight=weights
            )

        else:
            current_model.fit(
                training_data[features],
                training_data["Target"],
                sample_weight=weights
            )

        predictions = current_model.predict(
            validation_data[features]
        )

        scores.append(
            balanced_accuracy_score(
                validation_data["Target"],
                predictions
            )
        )

    accuracy = np.mean(scores)

    print(f"{name}: {accuracy:.2%}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name


# Balance the final training data
weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

if best_model_name == "Random Forest":
    best_model.fit(X_train, y_train)

elif best_model_name == "Logistic Regression":
    best_model.fit(
        X_train,
        y_train,
        logisticregression__sample_weight=weights
    )

else:
    best_model.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

# Test the model
predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(
    y_test, predictions
)

# Compare against a simple prediction
majority_class = y_train.mode().iloc[0]
baseline = (y_test == majority_class).mean()

print("\nFinal Results:")
print(f"Companies: {data['Ticker'].nunique()}")
print(f"Prediction Days: {prediction_days}")
print(f"Training Samples: {len(X_train)}")
print(f"Testing Samples: {len(X_test)}")
print(f"Best Model: {best_model_name}")
print(f"Balanced Validation Accuracy: {best_accuracy:.2%}")
print(f"Testing Accuracy: {test_accuracy:.2%}")
print(f"Baseline Accuracy: {baseline:.2%}")
print(f"Balanced Testing Accuracy: {balanced_accuracy:.2%}")

print("\nPrediction Report:")
print(classification_report(y_test, predictions))

# Check performance for each company
test = test.copy()
test["Prediction"] = predictions

print("\nIndividual Stock Accuracy:")

for ticker in test["Ticker"].unique():

    results = test[test["Ticker"] == ticker]

    accuracy = accuracy_score(
        results["Target"],
        results["Prediction"]
    )

    print(f"{ticker}: {accuracy:.2%}")

# Save the best performing model
joblib.dump(best_model, "stock_prediction_model.joblib")

print("\nModel trained and saved successfully!")
  