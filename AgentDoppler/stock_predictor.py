# ==========================================================
# STOCK AGENT DOPPLER
# Part 1 - Data Collection & Feature Engineering
# ==========================================================

import requests
import yfinance as yf
import pandas as pd
import numpy as np
#import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from collections import deque
import random

from datetime import datetime, timedelta


print("Welcome to stock Agent Doppler\n")
#TICKER = str(input("What Ticker Symbol you want to predict: ")).upper()

WINDOW_SIZE = 30

FORECAST_DAYS = 7

INITIAL_CASH = 100000
EPOCHS = 10
EPISODES = 5
def analyze_stock(ticker):
    print(f"Analyzing {ticker}")
    
    TICKER =ticker.upper()


    WINDOW_SIZE = 30
    FORECAST_DAYS = 7
    INITIAL_CASH = 100000
    import stock_predictor as _self
    EPOCHS = _self.EPOCHS
    import stock_predictor as _self
    episodes = _self.EPISODES   

    stock = yf.Ticker(TICKER)

    info = stock.info
    # ==========================================================
    # COMPANY INFORMATION
    # ==========================================================

    print("\nCompany Information")
    print("-------------------")

    print(f"Company: {info.get('longName')}")
    print(f"Sector: {info.get('sector')}")
    print(f"Industry: {info.get('industry')}")
    print(f"Market Cap: {info.get('marketCap')}")
    print(f"Employees: {info.get('fullTimeEmployees')}")

    #-------
    print("\nDownloading Historical Data...")

    df = stock.history(
        period="5y",
        interval="1d"
    )
    
    if df.empty:

        print(
            f"\nTicker '{TICKER}' not found."
        )

        #quit()

    df = df.reset_index()

    df = df[[
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]]

    print(
        f"\nHistorical Records: "
        f"{len(df)}"
    )
    #---
    live_price = stock.history(
        period="1d",
        interval="1m"
    )

    current_price = live_price[
        "Close"
    ].iloc[-1]

    print(
        f"\nLive Price: "
        f"${current_price:.2f}"
    )


    print(
        "\nCalculating Indicators..."
    )

    df["SMA10"] = (
        df["Close"]
        .rolling(10)
        .mean()
    )

    df["SMA50"] = (
        df["Close"]
        .rolling(50)
        .mean()
    )

    df["EMA20"] = (
        df["Close"]
        .ewm(span=20)
        .mean()
    )

    df["Daily_Return"] = (
        df["Close"]
        .pct_change()
    )
    #historical_prices = df["Close"].tail(90).tolist()
    # ==========================================================
    # RSI
    # ==========================================================

    delta = df["Close"].diff()

    gain = delta.where(
        delta > 0,
        0
    )

    loss = -delta.where(
        delta < 0,
        0
    )

    avg_gain = (
        gain
        .rolling(14)
        .mean()
    )

    avg_loss = (
        loss
        .rolling(14)
        .mean()
    )

    rs = (
        avg_gain /
        avg_loss
    )

    df["RSI"] = (
        100 -
        (
            100 /
            (1 + rs)
        )
    )

    # ==========================================================
    # CLEAN DATA
    # ==========================================================

    df.dropna(
        inplace=True
    )

    # ==========================================================
    # FEATURES
    # ==========================================================

    features = [

        "Close",

        "Volume",

        "SMA10",

        "SMA50",

        "EMA20",

        "RSI",

        "Daily_Return"
    ]

    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(
        df[features]
    )

    # ==========================================================
    # BUILD SEQUENCES
    # ==========================================================

    X = []
    y = []

    for i in range(
        WINDOW_SIZE,
        len(scaled_data)
        - FORECAST_DAYS
    ):

        X.append(

            scaled_data[
                i-WINDOW_SIZE:i
            ]
        )

        y.append(

            scaled_data[
                i+FORECAST_DAYS
            ][0]
        )

    X = np.array(X)

    y = np.array(y)

    print(
        f"\nTraining Samples: {len(X)}"
    )

    # ==========================================================
    # TRAIN TEST SPLIT
    # ==========================================================

    split_index = int(
        len(X) * 0.8
    )

    X_train = X[:split_index]

    X_test = X[split_index:]

    y_train = y[:split_index]

    y_test = y[split_index:]

    print(
        f"\nTraining Size: {len(X_train)}"
    )

    print(
        f"Testing Size: {len(X_test)}"
    )

    # ==========================================================
    # DEVICE
    # ==========================================================

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )

    print(
        f"\nUsing Device: {device}"
    )

    #----------------------------------------------1
    # ==========================================================
    # PART 2
    # LSTM FORECASTING ENGINE
    # ==========================================================

    class StockLSTM(nn.Module):

        def __init__(self):

            super().__init__()

            self.lstm = nn.LSTM(
                input_size=len(features),
                hidden_size=128,
                num_layers=2,
                batch_first=True,
                dropout=0.2
            )

            self.fc1 = nn.Linear(
                128,
                64
            )

            self.fc2 = nn.Linear(
                64,
                1
            )

            self.relu = nn.ReLU()

        def forward(self, x):

            out, _ = self.lstm(x)

            out = out[:, -1, :]

            out = self.relu(
                self.fc1(out)
            )

            out = self.fc2(out)

            return out

    # ==========================================================
    # CONVERT TO TENSORS
    # ==========================================================

    X_train_tensor = torch.FloatTensor(
        X_train
    ).to(device)

    X_test_tensor = torch.FloatTensor(
        X_test
    ).to(device)

    y_train_tensor = torch.FloatTensor(
        y_train
    ).view(-1, 1).to(device)

    y_test_tensor = torch.FloatTensor(
        y_test
    ).view(-1, 1).to(device)

    # ==========================================================
    # CREATE MODEL
    # ==========================================================

    model = StockLSTM().to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    loss_function = nn.MSELoss()

    #EPOCHS = 25
    #EPOCHS = 50
    print("\n======================================")
    print("TRAINING LSTM MODEL")
    print("======================================")

    # ==========================================================
    # TRAINING LOOP
    # ==========================================================

    for epoch in range(EPOCHS):

        model.train()

        predictions = model(
            X_train_tensor
        )

        loss = loss_function(
            predictions,
            y_train_tensor
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        if epoch % 5 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {loss.item():.6f}"
            )

    # ==========================================================
    # SAVE MODEL
    # ==========================================================

    torch.save(
        model.state_dict(),
        f"{TICKER}_lstm_model.pth"
    )

    print(
        f"\nModel Saved: "
        f"{TICKER}_lstm_model.pth"
    )

    # ==========================================================
    # TEST PREDICTIONS
    # ==========================================================

    model.eval()

    with torch.no_grad():

        test_predictions = model(
            X_test_tensor
        )

    test_predictions = (
        test_predictions
        .cpu()
        .numpy()
    )

    y_test_actual = (
        y_test_tensor
        .cpu()
        .numpy()
    )

    # ==========================================================
    # CONVERT BACK TO REAL PRICES
    # ==========================================================

    predicted_prices = []

    actual_prices = []

    for pred, actual in zip(
        test_predictions,
        y_test_actual
    ):

        pred_dummy = np.zeros(
            (1, len(features))
        )

        actual_dummy = np.zeros(
            (1, len(features))
        )

        pred_dummy[0, 0] = pred[0]

        actual_dummy[0, 0] = actual[0]

        pred_price = scaler.inverse_transform(
            pred_dummy
        )[0, 0]

        actual_price = scaler.inverse_transform(
            actual_dummy
        )[0, 0]

        predicted_prices.append(
            pred_price
        )

        actual_prices.append(
            actual_price
        )

    predicted_prices = np.array(
        predicted_prices
    )

    actual_prices = np.array(
        actual_prices
    )

    # ==========================================================
    # MODEL METRICS
    # ==========================================================

    rmse = np.sqrt(

        mean_squared_error(
            actual_prices,
            predicted_prices
        )
    )

    mape = np.mean(

        np.abs(

            (
                actual_prices
                -
                predicted_prices
            )

            /
            actual_prices

        )

    ) * 100

    # ==========================================================
    # DIRECTIONAL ACCURACY
    # ==========================================================

    correct_direction = 0

    for i in range(
        1,
        len(actual_prices)
    ):

        actual_direction = (

            actual_prices[i]
            >
            actual_prices[i - 1]

        )

        predicted_direction = (

            predicted_prices[i]
            >
            predicted_prices[i - 1]

        )

        if actual_direction == predicted_direction:

            correct_direction += 1

    directional_accuracy = (

        correct_direction
        /
        (
            len(actual_prices) - 1
        )

    ) * 100

    # ==========================================================
    # CONFIDENCE SCORE
    # ==========================================================

    confidence = (

        directional_accuracy * 0.70

        +

        max(
            0,
            100 - mape
        ) * 0.30

    )

    confidence = min(
        max(confidence, 0),
        100
    )

    # ==========================================================
    # FUTURE FORECAST
    # ==========================================================

    latest_window = X[-1]

    latest_window = torch.FloatTensor(
        latest_window
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        future_prediction = model(
            latest_window
        )

    future_prediction = (
        future_prediction
        .cpu()
        .item()
    )

    dummy = np.zeros(
        (1, len(features))
    )

    dummy[0, 0] = future_prediction

    predicted_price = scaler.inverse_transform(
        dummy
    )[0, 0]

    # ==========================================================
    # CURRENT PRICE
    # ==========================================================
    """
    current_price = (
        df["Close"]
        .iloc[-1]
    )"""
    current_price = live_price[
        "Close"
    ].iloc[-1]
    # ==========================================================
    # FORECAST DATE
    # ==========================================================

    forecast_date = (

        datetime.now()

        +

        timedelta(
            days=FORECAST_DAYS
        )

    )

    # ==========================================================
    # EXPECTED RETURN
    # ==========================================================

    price_change = (

        (
            predicted_price
            -
            current_price
        )

        /
        current_price

    ) * 100

    # ==========================================================
    # RECOMMENDATION
    # ==========================================================

    if price_change > 5:

        recommendation = "STRONG BUY"

    elif price_change > 2:

        recommendation = "BUY"

    elif price_change < -5:

        recommendation = "STRONG SELL"

    elif price_change < -2:

        recommendation = "SELL"

    else:

        recommendation = "HOLD"

    # ==========================================================
    # FORECAST REPORT
    # ==========================================================

    print("\n======================================")
    print("MODEL PERFORMANCE")
    print("======================================")

    print(
        f"RMSE: ${rmse:.2f}"
    )

    print(
        f"MAPE: {mape:.2f}%"
    )

    print(
        f"Directional Accuracy: "
        f"{directional_accuracy:.2f}%"
    )

    print(
        f"Confidence Score: "
        f"{confidence:.2f}%"
    )

    print("\n======================================")
    print("AI FORECAST")
    print("======================================")

    print(
        f"Current Price: "
        f"${current_price:.2f}"
    )

    print(
        f"Predicted Price: "
        f"${predicted_price:.2f}"
    )

    print(
        f"Forecast Date: "
        f"{forecast_date.strftime('%Y-%m-%d')}"
    )

    print(
        f"Expected Gain: "
        f"{price_change:.2f}%"
    )

    print(
        f"Recommendation: "
        f"{recommendation}"
    )

    print(
        f"Confidence: "
        f"{confidence:.2f}%"
    )

    # ==========================================================
    # FORECAST CHART
    # ==========================================================

    plt.figure(
        figsize=(14, 7)
    )

    plt.plot(
        actual_prices,
        label="Actual Prices"
    )

    plt.plot(
        predicted_prices,
        label="Predicted Prices"
    )

    plt.title(
        f"{TICKER} Prediction Accuracy"
    )

    plt.xlabel(
        "Test Samples"
    )

    plt.ylabel(
        "Price"
    )

    plt.legend()

    plt.grid(True)

    #plt.show()

    #--------------------------------------------2
    # ==========================================================
    # PART 3
    # DEEP Q NETWORK TRADING AGENT
    # ==========================================================

    print("\n======================================")
    print("INITIALIZING DQN TRADING AGENT")
    print("======================================")

    # ==========================================================
    # REPLAY MEMORY
    # ==========================================================

    class ReplayMemory:

        def __init__(self, capacity):

            self.capacity = capacity

            self.memory = []

        def push(self, experience):

            self.memory.append(experience)

            if len(self.memory) > self.capacity:

                del self.memory[0]

        def sample(self, batch_size):

            return random.sample(
                self.memory,
                batch_size
            )

        def __len__(self):

            return len(self.memory)

    # ==========================================================
    # DQN NETWORK
    # ==========================================================

    class DQN(nn.Module):

        def __init__(
            self,
            state_size,
            action_size
        ):

            super().__init__()

            self.fc1 = nn.Linear(
                state_size,
                128
            )

            self.fc2 = nn.Linear(
                128,
                128
            )

            self.fc3 = nn.Linear(
                128,
                action_size
            )

        def forward(self, x):

            x = torch.relu(
                self.fc1(x)
            )

            x = torch.relu(
                self.fc2(x)
            )

            x = self.fc3(x)

            return x

    # ==========================================================
    # DQN AGENT
    # ==========================================================

    class TradingAgent:

        def __init__(self):

            self.state_size = 7

            self.action_size = 3

            self.gamma = 0.99

            self.epsilon = 1.0

            self.epsilon_min = 0.01

            self.epsilon_decay = 0.995

            self.batch_size = 64

            self.memory = ReplayMemory(
                10000
            )

            self.device = device

            self.model = DQN(
                self.state_size,
                self.action_size
            ).to(device)

            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=0.001
            )

            self.loss_function = nn.MSELoss()

        def act(self, state):

            if np.random.rand() <= self.epsilon:

                return random.randrange(
                    self.action_size
                )

            state = torch.FloatTensor(
                state
            ).unsqueeze(0).to(device)

            q_values = self.model(
                state
            )

            return torch.argmax(
                q_values
            ).item()

        def remember(
            self,
            state,
            action,
            reward,
            next_state,
            done
        ):

            self.memory.push(
                (
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )
            )

        def replay(self):

            if len(
                self.memory
            ) < self.batch_size:

                return

            minibatch = self.memory.sample(
                self.batch_size
            )

            for (
                state,
                action,
                reward,
                next_state,
                done
            ) in minibatch:

                state = torch.FloatTensor(
                    state
                ).unsqueeze(0).to(device)

                next_state = torch.FloatTensor(
                    next_state
                ).unsqueeze(0).to(device)

                target = reward

                if not done:

                    target += (

                        self.gamma

                        *

                        torch.max(
                            self.model(
                                next_state
                            )
                        ).item()

                    )

                target_f = self.model(
                    state
                )

                target_f[0][action] = target

                prediction = self.model(
                    state
                )

                loss = self.loss_function(
                    prediction,
                    target_f.detach()
                )

                self.optimizer.zero_grad()

                loss.backward()

                self.optimizer.step()

            if self.epsilon > self.epsilon_min:

                self.epsilon *= (
                    self.epsilon_decay
                )

    # ==========================================================
    # CREATE AGENT
    # ==========================================================

    agent = TradingAgent()

    # ==========================================================
    # PORTFOLIO VARIABLES
    # ==========================================================

    cash = INITIAL_CASH

    shares = 0

    portfolio_values = []

    trade_log = []

    # ==========================================================
    # BACKTEST DATA
    # ==========================================================

    backtest_df = df.copy()

    backtest_df = backtest_df.reset_index(
        drop=True
    )

    # ==========================================================
    # TRAIN DQN
    # ==========================================================

    print("\n======================================")
    print("TRAINING DQN TRADER")
    print("======================================")

    #episodes = 20
    #episodes = 15

    for episode in range(episodes):

        cash = INITIAL_CASH

        shares = 0

        portfolio_value = cash

        for i in range(
            50,
            len(backtest_df)-1
        ):

            current_price = (
                backtest_df.loc[
                    i,
                    "Close"
                ]
            )

            sma10 = (
                backtest_df.loc[
                    i,
                    "SMA10"
                ]
            )

            sma50 = (
                backtest_df.loc[
                    i,
                    "SMA50"
                ]
            )

            rsi = (
                backtest_df.loc[
                    i,
                    "RSI"
                ]
            )

            predicted_future_price = (
                current_price *
                (
                    1
                    +
                    (
                        price_change
                        / 100
                    )
                )
            )

            state = [

                current_price,

                predicted_future_price,

                sma10,

                sma50,

                rsi,

                cash,

                shares

            ]

            action = agent.act(
                state
            )

            # BUY

            if action == 1:

                if cash >= current_price:

                    shares += 1

                    cash -= current_price

                    trade_log.append(

                        (
                            "BUY",
                            current_price
                        )

                    )

            # SELL

            elif action == 2:

                if shares > 0:

                    shares -= 1

                    cash += current_price

                    trade_log.append(

                        (
                            "SELL",
                            current_price
                        )

                    )

            next_price = (
                backtest_df.loc[
                    i+1,
                    "Close"
                ]
            )

            next_portfolio = (

                cash

                +

                shares
                *
                next_price

            )

            reward = (

                next_portfolio

                -

                portfolio_value

            )

            portfolio_value = (
                next_portfolio
            )

            next_state = [

                next_price,

                predicted_future_price,

                sma10,

                sma50,

                rsi,

                cash,

                shares

            ]

            done = (

                i
                ==
                len(backtest_df)-2

            )

            agent.remember(

                state,

                action,

                reward,

                next_state,

                done

            )

            agent.replay()

        print(
            f"Episode "
            f"{episode+1}/{episodes} "
            f"Completed"
        )

    # ==========================================================
    # FINAL BACKTEST
    # ==========================================================

    print("\n======================================")
    print("RUNNING FINAL BACKTEST")
    print("======================================")

    cash = INITIAL_CASH

    shares = 0

    portfolio_values = []

    for i in range(
        50,
        len(backtest_df)
    ):

        current_price = (
            backtest_df.loc[
                i,
                "Close"
            ]
        )

        state = [

            current_price,

            predicted_price,

            backtest_df.loc[i,"SMA10"],

            backtest_df.loc[i,"SMA50"],

            backtest_df.loc[i,"RSI"],

            cash,

            shares

        ]

        action = agent.act(
            state
        )

        if action == 1:

            if cash >= current_price:

                shares += 1

                cash -= current_price

        elif action == 2:

            if shares > 0:

                shares -= 1

                cash += current_price

        portfolio_value = (

            cash

            +

            shares
            *
            current_price

        )

        portfolio_values.append(
            portfolio_value
        )

    # ==========================================================
    # PERFORMANCE METRICS
    # ==========================================================

    final_portfolio_value = (
        portfolio_values[-1]
    )

    total_return = (

        (
            final_portfolio_value
            -
            INITIAL_CASH
        )

        /

        INITIAL_CASH

    ) * 100

    # ==========================================================
    # SAVE DQN MODEL
    # ==========================================================

    torch.save(

        agent.model.state_dict(),

        f"{TICKER}_dqn_model.pth"

    )

    # ==========================================================
    # RESULTS
    # ==========================================================

    print("\n======================================")
    print("BACKTEST RESULTS")
    print("======================================")

    print(
        f"Initial Capital: "
        f"${INITIAL_CASH:,.2f}"
    )

    print(
        f"Final Portfolio: "
        f"${final_portfolio_value:,.2f}"
    )

    print(
        f"Return: "
        f"{total_return:.2f}%"
    )

    print(
        f"Trades Executed: "
        f"{len(trade_log)}"
    )

    print(
        f"DQN Model Saved: "
        f"{TICKER}_dqn_model.pth"
    )

    # ==========================================================
    # PORTFOLIO CHART
    # ==========================================================

    plt.figure(
        figsize=(14,7)
    )

    plt.plot(
        portfolio_values
    )

    plt.title(
        f"{TICKER} Portfolio Growth"
    )

    plt.xlabel(
        "Trading Days"
    )

    plt.ylabel(
        "Portfolio Value ($)"
    )

    plt.grid(True)

    #plt.show()
    chart_prices = df["Close"].tail(90).tolist()


    return {
        "ticker": ticker,
        "company": info.get("longName"),
        "current_price": float(current_price),
        "predicted_price": float(predicted_price),
        "confidence": float(confidence),
        "recommendation": recommendation,
        "chart_prices": chart_prices,
        "open":info.get("open"),
        "high52":info.get("fiftyTwoWeekHigh"),
        "low52":info.get("fiftyTwoWeekLow"),
        "volume":info.get("volume"),
        "market_cap":info.get("marketCap"),
        "pe_ratio":info.get("trailingPE"),
        "dividend":info.get("dividendYield"),
        "beta":info.get("beta"),
        #"chart_prices":historical_prices,
        #"rmse": float(rmse),
        #"mape": float(mape),
        #"directional_accuracy": float(directional_accuracy)
    }

#analyze_stock('AAPL')