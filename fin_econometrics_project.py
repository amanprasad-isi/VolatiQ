
"""
Financial Econometrics & ML Project (Single-File Edition)
========================================================

Niche Theme: **Two-Asset Portfolio Risk Lab** with a small universe (5 assets) to study
volatility, dependence, and predictability — aligned with the module objectives provided.

How to run (basic):
-------------------
$ python fin_econometrics_project.py
    -> Runs end-to-end on synthetic daily prices for 5 assets (approx 4 years of data).
    -> Creates an "outputs/" folder with charts, CSVs, and a summary JSON.

Optional: Use your own prices CSV
---------------------------------
Your CSV should have a Date column (YYYY-MM-DD or similar) and one column per asset with *prices*.
$ python fin_econometrics_project.py --csv my_prices.csv

Main deliverables (saved under ./outputs):
------------------------------------------
- Summary report (summary.json) with metrics from OLS, tests, VAR/cointegration, GARCH, etc.
- Diagnostic charts: QQ plots, ACF/PACF, ARMA residual checks, rolling vol, copula scatter, etc.
- CSVs: returns.csv, factors.csv, garch_vol.csv
- Model artifacts: simple ML results for next-day return prediction

Dependencies:
-------------
- numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib
(These are commonly available in data-science Python stacks.)
No seaborn is used. No internet access required.

Author: ChatGPT (GPT‑5 Thinking)
License: MIT (for educational use)
"""
import argparse
import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass, asdict
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats, optimize
from scipy.stats import t as student_t

# statsmodels (econometrics)
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.robust.robust_linear_model import RLM
from statsmodels.tsa.stattools import adfuller, acf, pacf, grangercausalitytests, coint
from statsmodels.tsa.api import VAR, ARIMA

# sklearn (ML/FA/PCA)
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV, LinearRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import TimeSeriesSplit, cross_val_score


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------

def ensure_outputs_dir(path="outputs"):
    os.makedirs(path, exist_ok=True)
    return path

def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()


# --------------------------------------------------------------------------------------
# Data generation / ingestion
# --------------------------------------------------------------------------------------

def generate_synthetic_prices(n_days=1000, n_assets=5, seed=42) -> pd.DataFrame:
    """
    Generate synthetic *prices* for a small universe of assets with stochastic volatility
    and mild cross-correlation. This yields realistic-looking log-returns.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    # latent common market factor
    market_vol = 0.012
    market_shocks = rng.standard_normal(n_days) * market_vol

    # idiosyncratic vols and loadings
    loadings = rng.uniform(0.3, 0.9, size=n_assets)
    idio_vol = rng.uniform(0.006, 0.02, size=n_assets)

    # stochastic vol via GARCH-like recursion for market
    omega, alpha, beta = 1e-6, 0.08, 0.9
    h = np.zeros(n_days)
    eps = rng.standard_normal(n_days)
    for t in range(1, n_days):
        h[t] = omega + alpha * (eps[t-1]**2) + beta * h[t-1]
    market_shocks = eps * np.sqrt(h + 1e-6)

    rets = []
    for j in range(n_assets):
        # asset return = loading*market + idio + small AR(1)
        ar = 0.1
        e = rng.standard_normal(n_days) * idio_vol[j]
        r = np.zeros(n_days)
        for t in range(1, n_days):
            r[t] = ar * r[t-1] + loadings[j] * market_shocks[t] + e[t]
        rets.append(r)

    rets = np.column_stack(rets)
    # start prices around 100 and cumulate
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    cols = [f"A{i+1}" for i in range(n_assets)]
    df = pd.DataFrame(prices, index=dates, columns=cols)
    return df

def load_prices(csv_path: Optional[str]) -> pd.DataFrame:
    if csv_path is None:
        return generate_synthetic_prices()
    df = pd.read_csv(csv_path)
    # basic cleaning
    date_col = None
    for c in df.columns:
        if "date" in c.lower():
            date_col = c
            break
    if date_col is None:
        raise ValueError("CSV must include a Date column.")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    # keep only numeric columns (prices)
    df = df.select_dtypes(include=[np.number]).dropna(how="all", axis=1)
    if df.shape[1] < 2:
        raise ValueError("Please include at least 2 price columns (assets).")
    return df


# --------------------------------------------------------------------------------------
# Core computations
# --------------------------------------------------------------------------------------

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().dropna()

def normality_tests(series: pd.Series, outdir: str, name: str) -> Dict:
    """
    Run normality diagnostics: skew/kurt, Jarque-Bera, QQ plot.
    """
    s = series.dropna()
    sk = stats.skew(s)
    ku = stats.kurtosis(s, fisher=True)
    jb = stats.jarque_bera(s)

    # QQ plot
    fig = plt.figure()
    ax = fig.add_subplot(111)
    sm.qqplot(s, line="s", ax=ax)
    ax.set_title(f"QQ plot: {name}")
    savefig(os.path.join(outdir, f"qq_{name}.png"))

    return {
        "skew": float(sk),
        "kurtosis_fisher": float(ku),
        "jarque_bera_stat": float(jb.statistic),
        "jarque_bera_p": float(jb.pvalue),
        "n_obs": int(s.shape[0])
    }

def ols_capm(y: pd.Series, market: pd.Series) -> Dict:
    """
    CAPM-style regression: y_t = alpha + beta * market_t + e_t
    Also computes robust (HC3) standard errors, and weighted least squares
    with weights inverse to rolling volatility.
    """
    df = pd.DataFrame({"y": y, "mkt": market}).dropna()
    X = sm.add_constant(df["mkt"])
    model = OLS(df["y"], X).fit(cov_type="HC3")

    # WLS using inverse variance weights from rolling window
    vol = df["y"].rolling(30).std().fillna(df["y"].std())
    wls = WLS(df["y"], X, weights=1.0/(vol**2)).fit()

    # Robust regression (Huber) to reduce outlier impact
    rlm = RLM(df["y"], X, M=sm.robust.norms.HuberT()).fit()

    return {
        "ols_beta": float(model.params["mkt"]),
        "ols_alpha": float(model.params["const"]),
        "ols_beta_se_hc3": float(model.bse["mkt"]),
        "ols_r2": float(model.rsquared),
        "wls_beta": float(wls.params["mkt"]),
        "wls_alpha": float(wls.params["const"]),
        "rlm_beta": float(rlm.params["mkt"]),
        "rlm_alpha": float(rlm.params["const"]),
    }

def pca_factors(R: pd.DataFrame, n_components=3) -> Tuple[pd.DataFrame, Dict]:
    scaler = StandardScaler()
    Z = scaler.fit_transform(R.fillna(0.0))
    pca = PCA(n_components=n_components, random_state=0)
    F = pca.fit_transform(Z)
    factors = pd.DataFrame(F, index=R.index, columns=[f"PC{i+1}" for i in range(F.shape[1])])
    info = {
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "singular_values": pca.singular_values_.tolist()
    }
    return factors, info

def dependence_metrics(x: pd.Series, y: pd.Series) -> Dict:
    df = pd.concat([x, y], axis=1).dropna()
    pear = stats.pearsonr(df.iloc[:,0], df.iloc[:,1])
    spear = stats.spearmanr(df.iloc[:,0], df.iloc[:,1])
    kend = stats.kendalltau(df.iloc[:,0], df.iloc[:,1])
    return {"pearson_r": float(pear.statistic), "pearson_p": float(pear.pvalue),
            "spearman_r": float(spear.correlation), "spearman_p": float(spear.pvalue),
            "kendall_tau": float(kend.statistic), "kendall_p": float(kend.pvalue)}

def gaussian_copula_fit_sample(x: pd.Series, y: pd.Series, outdir: str, name: str, n_sim=5000) -> Dict:
    """
    Fit a Gaussian copula via normal-score transform (probability integral transform on ranks).
    Sample from the copula and save a scatter image of simulated vs empirical.
    """
    df = pd.concat([x, y], axis=1).dropna()
    U = df.rank(pct=True)  # pseudo-observations in (0,1]
    Z = stats.norm.ppf(U.clip(1e-6, 1-1e-6))
    R = np.corrcoef(Z.T)
    # simulate
    sim = np.random.multivariate_normal(mean=[0,0], cov=R, size=n_sim)
    sim_u = stats.norm.cdf(sim)
    # quick tail dependence proxy
    emp_tau = stats.kendalltau(df.iloc[:,0], df.iloc[:,1]).statistic
    # plot
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(U.iloc[:,0], U.iloc[:,1], s=4, alpha=0.3)
    ax.set_title(f"Empirical copula (ranks): {name}")
    savefig(os.path.join(outdir, f"copula_emp_{name}.png"))
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(sim_u[:,0], sim_u[:,1], s=4, alpha=0.3)
    ax.set_title(f"Gaussian copula samples: {name}")
    savefig(os.path.join(outdir, f"copula_sim_{name}.png"))
    return {"R_gaussian": R.tolist(), "kendall_tau_empirical": float(emp_tau)}

def arma_and_diagnostics(series: pd.Series, outdir: str, name: str) -> Dict:
    """
    Fit ARIMA(1,0,1) to returns (simple ARMA). Save ACF/PACF and residual diagnostics.
    """
    s = series.dropna()
    model = ARIMA(s, order=(1,0,1)).fit()
    resid = model.resid

    # ACF/PACF plots
    lag = min(40, len(s)//4)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.stem(range(1, lag+1), acf(s, nlags=lag, fft=True)[1:])
    ax.set_title(f"ACF: {name}")
    savefig(os.path.join(outdir, f"acf_{name}.png"))

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.stem(range(1, lag+1), pacf(s, nlags=lag, method="yw")[1:])
    ax.set_title(f"PACF: {name}")
    savefig(os.path.join(outdir, f"pacf_{name}.png"))

    # Ljung-Box Q-test on residuals
    lb = sm.stats.acorr_ljungbox(resid, lags=[10], return_df=True)
    lb_p = float(lb["lb_pvalue"].iloc[0])

    return {"arima_params": model.params.to_dict(), "ljung_box_p_10": lb_p}

# ----------------------------
# Simple GARCH(1,1) via MLE
# ----------------------------
def garch11_mle(returns: pd.Series) -> Tuple[np.ndarray, pd.Series]:
    """
    Estimate a GARCH(1,1) model for zero-mean returns using MLE under normality.
    r_t = sigma_t * z_t,  z_t ~ N(0,1)
    sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2
    """
    r = returns.dropna().values
    r = r - r.mean()  # demean

    def neg_ll(params):
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or (alpha + beta >= 0.999):
            return 1e10
        T = len(r)
        h = np.empty(T)
        h[0] = np.var(r)
        for t in range(1, T):
            h[t] = omega + alpha * (r[t-1]**2) + beta * h[t-1]
        ll = -0.5 * (np.log(2*np.pi) + np.log(h) + (r**2)/h).sum()
        return -ll

    x0 = np.array([1e-6, 0.05, 0.9])
    bounds = [(1e-12, None), (1e-6, 0.999), (1e-6, 0.999)]
    res = optimize.minimize(neg_ll, x0, bounds=bounds, method="L-BFGS-B")
    omega, alpha, beta = res.x
    # compute conditional variance series
    T = len(r)
    h = np.empty(T)
    h[0] = np.var(r)
    for t in range(1, T):
        h[t] = omega + alpha * (r[t-1]**2) + beta * h[t-1]
    return res.x, pd.Series(np.sqrt(h), index=returns.dropna().index)

def unit_root_and_cointegration(prices: pd.DataFrame) -> Dict:
    out = {}
    for c in prices.columns[:3]:  # keep it brief
        adf = adfuller(np.log(prices[c]).dropna())
        out[f"ADF_log_price_{c}"] = {"stat": float(adf[0]), "pvalue": float(adf[1])}

    # Cointegration (Engle-Granger) between first two assets
    a, b = prices.columns[:2]
    score, pvalue, _ = coint(np.log(prices[a]).dropna(), np.log(prices[b]).dropna())
    out["cointegration_a_b"] = {"assets": [a, b], "coint_stat": float(score), "pvalue": float(pvalue)}
    return out

def var_and_granger(R: pd.DataFrame) -> Dict:
    model = VAR(R.dropna())
    # choose small lag via AIC
    sel = model.select_order(maxlags=5)
    lag = int(sel.selected_orders.get("aic", 1) or 1)
    fit = model.fit(lag)
    # Granger causality for first pair
    cols = R.columns[:2]
    gc = grangercausalitytests(R[list(cols)].dropna(), maxlag=lag, verbose=False)
    # collect p-values at selected lag
    pvals = {k: float(v[0]["ssr_ftest"][1]) for k, v in gc.items()}
    return {"var_lag": lag, "var_aic": float(fit.aic), "granger_pvalues": pvals}

def factor_analysis_scores(R: pd.DataFrame, n_factors=2) -> Dict:
    fa = FactorAnalysis(n_components=n_factors, random_state=0)
    Z = StandardScaler().fit_transform(R.fillna(0.0))
    scores = fa.fit_transform(Z)
    return {"fa_components_shape": list(fa.components_.shape),
            "fa_noise_variance": fa.noise_variance_.tolist()}

def simple_network_metrics(R: pd.DataFrame, outdir: str, thresh: float = 0.3) -> Dict:
    C = R.corr().values
    names = list(R.columns)
    # adjacency
    A = (np.abs(C) >= thresh).astype(int) - np.eye(len(names), dtype=int)
    degree = A.sum(axis=0).tolist()
    # heatmap of correlation (no color specification per instructions)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    cax = ax.imshow(C, interpolation="nearest")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_title("Correlation heatmap")
    fig.colorbar(cax)
    savefig(os.path.join(outdir, "corr_heatmap.png"))
    return {"nodes": names, "degree": degree, "threshold": thresh}

def monte_carlo_var(port_rets: pd.Series, outdir: str, alpha=0.95, n_sims=20000) -> Dict:
    """
    Fit a Student-t to portfolio returns and simulate 1-day VaR.
    """
    x = port_rets.dropna().values
    params = student_t.fit(x)
    df, loc, scale = params
    sims = student_t.rvs(df, loc=loc, scale=scale, size=n_sims, random_state=0)
    var = -np.quantile(sims, 1 - alpha)
    es = -sims[sims <= -var].mean()
    # histogram
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.hist(sims, bins=60, density=True, alpha=0.6)
    ax.axvline(-var, linestyle="--")
    ax.set_title(f"Simulated 1-day returns (t-fit). VaR@{alpha:.0%} ~ {var:.4f}")
    savefig(os.path.join(outdir, "mc_var.png"))
    return {"t_df": float(df), "t_loc": float(loc), "t_scale": float(scale),
            "VaR_1d": float(var), "ES_1d": float(es)}

def ml_next_day_prediction(R: pd.DataFrame, target_col: str) -> Dict:
    """
    Supervised ML to predict next-day return using lags and PCA features.
    """
    df = R.copy()
    # features: lags 1..5 for all assets
    X = pd.concat({f"{c}_lag{k}": df[c].shift(k) for c in df.columns for k in range(1,6)}, axis=1)
    y = df[target_col].shift(-1)  # predict next day
    data = pd.concat([X, y], axis=1).dropna()
    X, y = data.drop(columns=[target_col]), data[target_col]

    # add PCA of features to mitigate multicollinearity
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=min(10, Xs.shape[1]))
    Xp = pca.fit_transform(Xs)
    # Ridge & Lasso with time-series split
    tscv = TimeSeriesSplit(n_splits=5)
    ridge = RidgeCV(alphas=np.logspace(-4,2,20), cv=tscv).fit(Xp, y)
    lasso = LassoCV(alphas=np.logspace(-4,2,20), cv=tscv, random_state=0, max_iter=5000).fit(Xp, y)
    # quick R^2 via cross-val on linear regression baseline
    base = LinearRegression()
    r2_cv = cross_val_score(base, Xp, y, cv=tscv, scoring="r2").mean()
    return {"ridge_alpha": float(ridge.alpha_), "ridge_R2": float(ridge.score(Xp, y)),
            "lasso_alpha": float(lasso.alpha_), "lasso_R2": float(lasso.score(Xp, y)),
            "linreg_cv_R2_mean": float(r2_cv)}

def kmeans_unsupervised(R: pd.DataFrame, n_clusters=3) -> Dict:
    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=0)
    labels = km.fit_predict(StandardScaler().fit_transform(R.fillna(0.0)))
    counts = pd.Series(labels).value_counts().to_dict()
    return {"clusters": int(n_clusters), "counts": {int(k): int(v) for k,v in counts.items()}}


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------

@dataclass
class RunConfig:
    csv: Optional[str] = None
    outdir: str = "outputs"

def run_pipeline(cfg: RunConfig) -> Dict:
    outdir = ensure_outputs_dir(cfg.outdir)

    # 1) Data
    prices = load_prices(cfg.csv)
    R = compute_returns(prices)
    R.to_csv(os.path.join(outdir, "returns.csv"))

    # define "market" as equal-weighted average
    market = R.mean(axis=1)
    # pick a focal asset for demonstrations
    target = R.columns[0]

    # 2) Normality diagnostics
    norm_info = normality_tests(R[target], outdir, name=target)

    # 3) OLS / WLS / Robust (CAPM-style)
    ols_info = ols_capm(R[target], market)

    # 4) PCA factors
    pca_df, pca_info = pca_factors(R, n_components=3)
    pca_df.to_csv(os.path.join(outdir, "factors_pca.csv"))

    # 5) Dependence & Copula between first two assets
    dep_info = dependence_metrics(R.iloc[:,0], R.iloc[:,1])
    cop_info = gaussian_copula_fit_sample(R.iloc[:,0], R.iloc[:,1], outdir, "A1_A2")

    # 6) ARMA & diagnostics on target asset
    arma_info = arma_and_diagnostics(R[target], outdir, target)

    # 7) GARCH(1,1) MLE
    gpar, gsig = garch11_mle(R[target])
    gsig.to_frame("sigma_t").to_csv(os.path.join(outdir, "garch_vol.csv"))
    garch_info = {"omega": float(gpar[0]), "alpha": float(gpar[1]), "beta": float(gpar[2])}

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(gsig.index, gsig.values)
    ax.set_title(f"GARCH(1,1) conditional volatility: {target}")
    savefig(os.path.join(outdir, "garch_sigma.png"))

    # 8) Unit root & cointegration
    ur_ci = unit_root_and_cointegration(prices)

    # 9) VAR & Granger causality
    var_gc = var_and_granger(R[R.columns[:3]])

    # 10) Factor analysis (OLS assumptions aid)
    fa_info = factor_analysis_scores(R, n_factors=2)

    # 11) Simple correlation "network"
    net = simple_network_metrics(R, outdir, thresh=0.3)

    # 12) Monte Carlo VaR of equal-weight portfolio
    port = R.mean(axis=1)
    var_info = monte_carlo_var(port, outdir)

    # 13) ML: next-day prediction for target asset
    ml_info = ml_next_day_prediction(R, target_col=target)

    # 14) Unsupervised clustering of days
    km_info = kmeans_unsupervised(R, n_clusters=3)

    # Save consolidated summary
    summary = {
        "data": {"n_obs": int(R.shape[0]), "n_assets": int(R.shape[1]), "assets": list(R.columns)},
        "normality": norm_info,
        "capm_regressions": ols_info,
        "pca": pca_info,
        "dependence": dep_info,
        "copula": cop_info,
        "arma": arma_info,
        "garch11": garch_info,
        "unit_root_cointegration": ur_ci,
        "var_granger": var_gc,
        "factor_analysis": fa_info,
        "network": net,
        "monte_carlo_var": var_info,
        "ml_next_day": ml_info,
        "kmeans": km_info,
        "artifacts": {
            "returns_csv": "returns.csv",
            "pca_factors_csv": "factors_pca.csv",
            "garch_vol_csv": "garch_vol.csv",
            "plots": [
                "qq_{t}.png".format(t=R.columns[0]),
                "acf_{t}.png".format(t=R.columns[0]),
                "pacf_{t}.png".format(t=R.columns[0]),
                "garch_sigma.png",
                "corr_heatmap.png",
                "copula_emp_A1_A2.png",
                "copula_sim_A1_A2.png",
                "mc_var.png",
            ]
        }
    }
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Financial Econometrics & ML Project")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV of prices with Date column.")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output directory.")
    args = parser.parse_args()
    cfg = RunConfig(csv=args.csv, outdir=args.outdir)
    summary = run_pipeline(cfg)
    print("Run complete. Key results:")
    print(json.dumps({
        "assets": summary["data"]["assets"],
        "OLS_beta": summary["capm_regressions"]["ols_beta"],
        "GARCH_alpha_beta": [summary["garch11"]["alpha"], summary["garch11"]["beta"]],
        "VaR_1d": summary["monte_carlo_var"]["VaR_1d"],
        "VAR_lag": summary["var_granger"]["var_lag"],
        "ADF_first_asset_p": summary["unit_root_cointegration"]["ADF_log_price_"+summary["data"]["assets"][0]]["pvalue"]
    }, indent=2))

if __name__ == "__main__":
    main()
