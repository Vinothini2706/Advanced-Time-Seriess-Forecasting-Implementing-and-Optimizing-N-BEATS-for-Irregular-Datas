import math
import random
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor


# -------------------------------------------------------
# 1. Synthetic irregular time series generator
# -------------------------------------------------------
def generate_synthetic_series(
    n_points: int = 6000,
    freq: str = "H",
    seed: int = 42,
    missing_ratio: float = 0.1,
) -> pd.DataFrame:
    """
    Generate a synthetic time series with:
    - multiple seasonalities (daily & weekly)
    - trend and level shift
    - noise
    - irregular sampling via random missing timestamps
    """
    np.random.seed(seed)
    random.seed(seed)

    start = pd.Timestamp("2020-01-01")
    full_index = pd.date_range(start=start, periods=n_points, freq=freq)
    t = np.arange(n_points)

    # Daily (period 24) and weekly (24*7) seasonalities
    daily = 5 * np.sin(2 * np.pi * t / 24)
    weekly = 3 * np.sin(2 * np.pi * t / (24 * 7))

    # Slow linear trend
    trend = 0.002 * t

    # Level shift at 2/3 of series
    shift_point = int(n_points * 2 / 3)
    level_shift = np.zeros(n_points)
    level_shift[shift_point:] = 10

    # Gaussian noise
    noise = np.random.normal(0, 1.5, size=n_points)

    values = 20 + daily + weekly + trend + level_shift + noise
    df = pd.DataFrame({"timestamp": full_index, "value": values})
    df.set_index("timestamp", inplace=True)

    # Make series irregular: remove random timestamps
    n_missing = int(missing_ratio * n_points)
    missing_idx = np.random.choice(np.arange(n_points), size=n_missing, replace=False)
    df_irregular = df.drop(df.index[missing_idx]).sort_index()

    # Reindex back to regular grid and interpolate
    df_full = df_irregular.reindex(full_index)
    df_full["value"] = df_full["value"].interpolate().ffill().bfill()

    df_full.reset_index(inplace=True)
    df_full.rename(columns={"index": "timestamp"}, inplace=True)
    return df_full


# -------------------------------------------------------
# 2. Interpretable N-BEATS (trend + seasonality stacks)
# -------------------------------------------------------
class WindowDataset(Dataset):
    """
    Turn a 1D array into (input_window -> forecast_window) pairs.
    """

    def __init__(self, series: np.ndarray, input_length: int, forecast_length: int):
        self.series = series.astype(np.float32)
        self.input_length = input_length
        self.forecast_length = forecast_length
        self.max_idx = len(series) - input_length - forecast_length

    def __len__(self):
        return max(self.max_idx, 0)

    def __getitem__(self, idx):
        x = self.series[idx : idx + self.input_length]
        y = self.series[idx + self.input_length : idx + self.input_length + self.forecast_length]
        return x, y


class TrendBlock(nn.Module):
    """
    Trend block with polynomial basis (interpretable component).
    """

    def __init__(
        self,
        input_length: int,
        forecast_length: int,
        degree: int = 3,
        hidden_dim: int = 256,
        n_layers: int = 4,
    ):
        super().__init__()
        self.input_length = input_length
        self.forecast_length = forecast_length
        self.degree = degree
        theta_size = degree + 1

        layers = []
        in_features = input_length
        for _ in range(n_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.ReLU())
            in_features = hidden_dim
        self.fc = nn.Sequential(*layers)
        self.theta_layer = nn.Linear(hidden_dim, 2 * theta_size)

        # Precompute polynomial bases for backcast and forecast
        backcast_grid = torch.linspace(-1, 0, input_length)
        forecast_grid = torch.linspace(0, 1, forecast_length)

        backcast_basis = [backcast_grid ** i for i in range(degree + 1)]
        forecast_basis = [forecast_grid ** i for i in range(degree + 1)]

        self.register_buffer("backcast_basis", torch.stack(backcast_basis))  # (theta_size, input_length)
        self.register_buffer("forecast_basis", torch.stack(forecast_basis))  # (theta_size, forecast_length)

    def forward(self, x):
        h = self.fc(x)
        theta = self.theta_layer(h)
        theta_b, theta_f = torch.split(theta, theta.size(-1) // 2, dim=-1)  # (B, theta_size)

        # (B, L) = (B, theta_size) @ (theta_size, L)
        backcast = torch.matmul(theta_b, self.backcast_basis)
        forecast = torch.matmul(theta_f, self.forecast_basis)
        return backcast, forecast


class SeasonalityBlock(nn.Module):
    """
    Seasonality block with harmonic (Fourier) basis.
    """

    def __init__(
        self,
        input_length: int,
        forecast_length: int,
        n_harmonics: int = 5,
        hidden_dim: int = 256,
        n_layers: int = 4,
    ):
        super().__init__()
        self.input_length = input_length
        self.forecast_length = forecast_length
        self.n_harmonics = n_harmonics
        theta_size = 4 * n_harmonics  # sin & cos for backcast & forecast

        layers = []
        in_features = input_length
        for _ in range(n_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.ReLU())
            in_features = hidden_dim
        self.fc = nn.Sequential(*layers)
        self.theta_layer = nn.Linear(hidden_dim, theta_size)

        # Grids
        backcast_grid = torch.linspace(-math.pi, 0, input_length)
        forecast_grid = torch.linspace(0, math.pi, forecast_length)

        # Build harmonic bases
        backcast_basis = []
        forecast_basis = []
        for k in range(1, n_harmonics + 1):
            backcast_basis.append(torch.cos(k * backcast_grid))
            backcast_basis.append(torch.sin(k * backcast_grid))
            forecast_basis.append(torch.cos(k * forecast_grid))
            forecast_basis.append(torch.sin(k * forecast_grid))

        self.register_buffer("backcast_basis", torch.stack(backcast_basis))   # (2*n_harmonics, input_length)
        self.register_buffer("forecast_basis", torch.stack(forecast_basis))   # (2*n_harmonics, forecast_length)

    def forward(self, x):
        h = self.fc(x)
        theta = self.theta_layer(h)
        # Split into backcast and forecast coefficients
        theta_b, theta_f = torch.split(theta, theta.size(-1) // 2, dim=-1)

        backcast = torch.matmul(theta_b, self.backcast_basis)
        forecast = torch.matmul(theta_f, self.forecast_basis)
        return backcast, forecast


class NBeatsInterpretable(nn.Module):
    """
    Interpretable N-BEATS with separate trend and seasonality stacks.
    """

    def __init__(
        self,
        input_length: int,
        forecast_length: int,
        n_trend_blocks: int = 2,
        n_season_blocks: int = 2,
        hidden_dim: int = 256,
        n_layers: int = 4,
        trend_degree: int = 3,
        n_harmonics: int = 5,
    ):
        super().__init__()
        self.trend_blocks = nn.ModuleList(
            [
                TrendBlock(
                    input_length=input_length,
                    forecast_length=forecast_length,
                    degree=trend_degree,
                    hidden_dim=hidden_dim,
                    n_layers=n_layers,
                )
                for _ in range(n_trend_blocks)
            ]
        )

        self.season_blocks = nn.ModuleList(
            [
                SeasonalityBlock(
                    input_length=input_length,
                    forecast_length=forecast_length,
                    n_harmonics=n_harmonics,
                    hidden_dim=hidden_dim,
                    n_layers=n_layers,
                )
                for _ in range(n_season_blocks)
            ]
        )

    def forward(self, x, return_components: bool = False):
        residual = x
        trend_forecast = 0
        season_forecast = 0

        # Trend stack
        for block in self.trend_blocks:
            backcast, forecast = block(residual)
            residual = residual - backcast
            trend_forecast = trend_forecast + forecast

        # Seasonality stack
        for block in self.season_blocks:
            backcast, forecast = block(residual)
            residual = residual - backcast
            season_forecast = season_forecast + forecast

        total_forecast = trend_forecast + season_forecast

        if return_components:
            return total_forecast, trend_forecast, season_forecast
        return total_forecast


# -------------------------------------------------------
# 3. Metrics
# -------------------------------------------------------
@dataclass
class Metrics:
    mae: float
    rmse: float
    mape: float
    mase: float


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, seasonal_period: int = 1) -> Metrics:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))

    eps = 1e-6
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100

    if seasonal_period <= 0 or seasonal_period >= len(y_true):
        seasonal_period = 1
    naive_forecast = y_true[:-seasonal_period]
    naive_actual = y_true[seasonal_period:]
    naive_mae = mean_absolute_error(naive_actual, naive_forecast)
    mase = mae / (naive_mae + eps)

    return Metrics(mae=mae, rmse=rmse, mape=mape, mase=mase)


# -------------------------------------------------------
# 4. N-BEATS training + Optuna hyperparameter tuning
# -------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total = 0.0
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def eval_epoch(model, loader, criterion):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)
            total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def run_nbeats_training(
    train_series,
    val_series,
    input_length,
    forecast_length,
    n_trend_blocks,
    n_season_blocks,
    hidden_dim,
    n_layers,
    lr,
    weight_decay,
    batch_size=64,
    epochs=20,
):
    """
    Train N-BEATS on train_series and validate on val_series.
    """
    train_ds = WindowDataset(train_series, input_length, forecast_length)
    val_ds = WindowDataset(val_series, input_length, forecast_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = NBeatsInterpretable(
        input_length=input_length,
        forecast_length=forecast_length,
        n_trend_blocks=n_trend_blocks,
        n_season_blocks=n_season_blocks,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss = eval_epoch(model, val_loader, criterion)
        print(f"Epoch {epoch+1}/{epochs} - train {train_loss:.4f}, val {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val


def tune_nbeats_with_optuna(train_series, val_series, input_length, forecast_length, n_trials=15):
    """
    Hyperparameter optimization: number of stacks, block size, learning rate, etc.
    """

    def objective(trial):
        n_trend_blocks = trial.suggest_int("n_trend_blocks", 1, 3)
        n_season_blocks = trial.suggest_int("n_season_blocks", 1, 3)
        hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256, 512])
        n_layers = trial.suggest_int("n_layers", 2, 4)
        lr = trial.suggest_loguniform("lr", 1e-4, 1e-2)
        weight_decay = trial.suggest_loguniform("weight_decay", 1e-6, 1e-2)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

        _, val_loss = run_nbeats_training(
            train_series=train_series,
            val_series=val_series,
            input_length=input_length,
            forecast_length=forecast_length,
            n_trend_blocks=n_trend_blocks,
            n_season_blocks=n_season_blocks,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=15,
        )
        # Optuna minimizes validation RMSE
        return math.sqrt(val_loss)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    print("Best N-BEATS parameters:", study.best_params)
    print("Best validation RMSE:", study.best_value)
    return study.best_params


def train_final_nbeats(
    full_train_series,
    input_length,
    forecast_length,
    best_params,
    epochs=25,
):
    """
    Final training on train+validation only.
    Test set is not used here.
    """
    dataset = WindowDataset(full_train_series, input_length, forecast_length)
    loader = DataLoader(dataset, batch_size=best_params["batch_size"], shuffle=True)

    model = NBeatsInterpretable(
        input_length=input_length,
        forecast_length=forecast_length,
        n_trend_blocks=best_params["n_trend_blocks"],
        n_season_blocks=best_params["n_season_blocks"],
        hidden_dim=best_params["hidden_dim"],
        n_layers=best_params["n_layers"],
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=best_params["lr"],
        weight_decay=best_params["weight_decay"],
    )
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        loss = train_epoch(model, loader, optimizer, criterion)
        print(f"[FINAL TRAIN] Epoch {epoch+1}/{epochs} - loss {loss:.4f}")

    return model


def forecast_with_nbeats(model, series, input_length, forecast_length):
    """
    One-step-ahead rolling forecasts over the provided series.
    """
    model.eval()
    series = series.astype(np.float32)
    preds = []
    with torch.no_grad():
        for i in range(len(series) - input_length - forecast_length + 1):
            x = series[i : i + input_length]
            x = torch.from_numpy(x).unsqueeze(0).to(DEVICE)
            out = model(x).cpu().numpy().ravel()
            preds.append(out[-1])  # last step of horizon
    return np.array(preds)


# -------------------------------------------------------
# 5. Benchmarks: SARIMA and XGBoost (no leakage)
# -------------------------------------------------------
def run_sarima(train_values, test_len, seasonal_period=24):
    order = (1, 1, 1)
    seasonal_order = (1, 1, 1, seasonal_period)
    model = SARIMAX(
        train_values,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)
    forecast = res.forecast(steps=test_len)
    return np.asarray(forecast)


def build_lagged_arrays_train(series: pd.Series, max_lag: int):
    """
    Build lagged features for the TRAIN set only.
    """
    values = series.values
    X, y = [], []
    for i in range(max_lag, len(values)):
        X.append(values[i - max_lag : i])
        y.append(values[i])
    return np.array(X), np.array(y)


def build_lagged_arrays_test(train_series: pd.Series, test_series: pd.Series, max_lag: int):
    """
    Build lagged features for TEST using only past true observations
    (rolling forward, no concatenation train+test).
    """
    history = list(train_series.values)
    X_test, y_test = [], []

    for val in test_series.values:
        if len(history) < max_lag:
            break
        X_test.append(history[-max_lag:])
        y_test.append(val)
        # use true value to update history (1-step-ahead)
        history.append(val)

    return np.array(X_test), np.array(y_test)


def run_xgboost(train_series: pd.Series, test_series: pd.Series, max_lag: int = 48):
    """
    XGBoost baseline on pure lagged features (no leakage).
    """
    X_train, y_train = build_lagged_arrays_train(train_series, max_lag=max_lag)
    X_test, y_test = build_lagged_arrays_test(train_series, test_series, max_lag=max_lag)

    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return y_test, preds


# -------------------------------------------------------
# 6. Full pipeline
# -------------------------------------------------------
def main():
    # 1) Data generation
    df = generate_synthetic_series()
    df.set_index("timestamp", inplace=True)
    values = df["value"].values.reshape(-1, 1)

    n = len(values)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)

    train_values = values[:train_end]
    val_values = values[train_end:val_end]
    test_values = values[val_end:]

    # Scale using TRAIN only (no leakage)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_values).ravel()
    val_scaled = scaler.transform(val_values).ravel()
    test_scaled = scaler.transform(test_values).ravel()

    # Look-back and forecast horizons
    input_length = 48       # look-back length
    forecast_length = 24    # forecast horizon

    # 2) Hyperparameter optimization on train / validation
    best_params = tune_nbeats_with_optuna(
        train_series=train_scaled,
        val_series=val_scaled,
        input_length=input_length,
        forecast_length=forecast_length,
        n_trials=10,
    )

    # 3) Final N-BEATS training on train+validation (no test)
    full_train_scaled = np.concatenate([train_scaled, val_scaled])
    model = train_final_nbeats(
        full_train_series=full_train_scaled,
        input_length=input_length,
        forecast_length=forecast_length,
        best_params=best_params,
        epochs=25,
    )

    # 4) N-BEATS forecasts on TEST (scaled -> original)
    concatenated = np.concatenate([full_train_scaled, test_scaled])
    nbeats_pred_scaled = forecast_with_nbeats(
        model=model,
        series=concatenated,
        input_length=input_length,
        forecast_length=forecast_length,
    )
    # Align predictions with test set length
    nbeats_pred_scaled = nbeats_pred_scaled[-len(test_scaled):]
    nbeats_pred = scaler.inverse_transform(nbeats_pred_scaled.reshape(-1, 1)).ravel()
    y_test = test_values.ravel()

    nbeats_metrics = compute_metrics(y_test, nbeats_pred, seasonal_period=24)
    print("\nN-BEATS Metrics:", nbeats_metrics)

    # 5) SARIMA benchmark
    sarima_pred = run_sarima(train_values.ravel(), test_len=len(test_values), seasonal_period=24)
    sarima_metrics = compute_metrics(y_test, sarima_pred, seasonal_period=24)
    print("\nSARIMA Metrics:", sarima_metrics)

    # 6) XGBoost benchmark (lagged features, no leakage)
    train_index = df.index[:train_end]
    test_index = df.index[val_end:]
    y_train_series = pd.Series(train_values.ravel(), index=train_index)
    y_test_series = pd.Series(test_values.ravel(), index=test_index)

    xgb_y_true, xgb_pred = run_xgboost(y_train_series, y_test_series, max_lag=48)
    xgb_metrics = compute_metrics(xgb_y_true, xgb_pred, seasonal_period=24)
    print("\nXGBoost Metrics:", xgb_metrics)

    # 7) Comparison plot (test period only)
    plt.figure(figsize=(12, 5))
    plt.plot(df.index[val_end:], y_test, label="Actual")
    plt.plot(df.index[val_end:val_end + len(nbeats_pred)], nbeats_pred, label="N-BEATS")
    plt.plot(df.index[val_end:val_end + len(sarima_pred)], sarima_pred, label="SARIMA")
    plt.legend()
    plt.title("Test Set Forecasts: N-BEATS vs SARIMA")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
