import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt

# 1. INPUT DATA

assets = ["Asset A", "Asset B", "Asset C", "Asset D", "Asset E"]

# Expected annual returns
expected_returns = np.array([
    0.08,  # Asset A
    0.12,  # Asset B
    0.10,  # Asset C
    0.15,  # Asset D
    0.07  # Asset E
])

# Annual covariance matrix
covariance_matrix = np.array([
    [0.0400, 0.0060, 0.0100, 0.0040, 0.0020],
    [0.0060, 0.0900, 0.0150, 0.0100, 0.0030],
    [0.0100, 0.0150, 0.0625, 0.0080, 0.0040],
    [0.0040, 0.0100, 0.0080, 0.1225, 0.0050],
    [0.0020, 0.0030, 0.0040, 0.0050, 0.0225]
])

# Risk-free rate for Sharpe Ratio calculation
risk_free_rate = 0.02

# 2. BASIC VALIDATION

n_assets = len(expected_returns)

assert covariance_matrix.shape == (n_assets, n_assets)
assert np.allclose(
    covariance_matrix,
    covariance_matrix.T
), "Covariance matrix must be symmetric."

assert np.all(
    np.linalg.eigvalsh(covariance_matrix) >= -1e-10
), "Covariance matrix must be positive semidefinite."

# 3. MARKOWITZ OPTIMIZATION SETUP (BUILT ONCE)

# Portfolio weights variable
weights = cp.Variable(n_assets)

# Risk aversion parameter (defined once, updated in loops)
gamma = cp.Parameter(nonneg=True)

# Portfolio metrics inside CVXPY
portfolio_return_cvx = expected_returns @ weights
portfolio_variance_cvx = cp.quad_form(weights, covariance_matrix)

# Traditional Markowitz objective: Maximize(Return - Risk_Aversion * Variance)
objective = cp.Maximize(portfolio_return_cvx - gamma * portfolio_variance_cvx)

# Constraints: Fully invested (budget = 1) and Long-only (weights >= 0)
constraints = [
    cp.sum(weights) == 1,
    weights >= 0
]

# Construct the problem once
problem = cp.Problem(objective, constraints)

# 4. SOLVE THE MAIN PORTFOLIO

# Set risk aversion for our primary output
gamma.value = 2.0
problem.solve()
optimal_weights = weights.value

# 5. DISPLAY SOLVER STATUS

print("=" * 60)
print("MARKOWITZ MEAN-VARIANCE OPTIMIZATION")
print("=" * 60)

print(f"\nSolver status: {problem.status}")

if problem.status not in ["optimal", "optimal_inaccurate"]:
    raise RuntimeError(
        f"Optimization failed. Status: {problem.status}"
    )

# 6. PORTFOLIO METRICS

portfolio_return = expected_returns @ optimal_weights
portfolio_variance = optimal_weights @ covariance_matrix @ optimal_weights
portfolio_risk = np.sqrt(portfolio_variance)

# Updated Sharpe Ratio including risk-free rate
sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_risk

# 7. DISPLAY OPTIMAL ALLOCATION

print("\nOptimal Portfolio Allocation")
print("-" * 60)

for asset, weight in zip(assets, optimal_weights):
    print(f"{asset:<15}: {weight:.4f} ({weight * 100:.2f}%)")

print("-" * 60)

print(f"Total allocation : {np.sum(optimal_weights):.6f}")
print(f"Expected return  : {portfolio_return:.4f} ({portfolio_return * 100:.2f}%)")
print(f"Portfolio risk   : {portfolio_risk:.4f} ({portfolio_risk * 100:.2f}%)")
print(f"Portfolio var    : {portfolio_variance:.6f}")
print(f"Sharpe ratio     : {sharpe_ratio:.4f} (assumes {risk_free_rate * 100:.1f}% Risk-Free Rate)")

# 8. FAST RISK-RETURN TRADE-OFF ANALYSIS (EFFICIENT FRONTIER)

# Generate 30 points of risk aversion
gamma_values = np.linspace(0.0, 10.0, 30)

portfolio_returns = []
portfolio_risks = []
portfolio_weights = []

for g in gamma_values:
    # We only update the parameter, no need to rebuild the problem
    gamma.value = g
    problem.solve()

    if problem.status in ["optimal", "optimal_inaccurate"]:
        w = weights.value

        # Calculate resulting return and risk
        ret = expected_returns @ w
        var = w @ covariance_matrix @ w
        risk = np.sqrt(var)

        portfolio_returns.append(ret)
        portfolio_risks.append(risk)
        portfolio_weights.append(w)

# 9. DISPLAY RISK-RETURN TABLE

print("\nRisk-Return Trade-off")
print("=" * 40)

# Made the column widths shorter (15, 10, and 10)
print(f"{'Risk Aversion':<15} {'Return':<10} {'Risk':<10}")
print("-" * 40)

for g, ret, risk in zip(gamma_values, portfolio_returns, portfolio_risks):
    print(f"{g:<15.2f} {ret * 100:>6.2f}%    {risk * 100:>6.2f}%")

# 10. PLOT EFFICIENT RISK-RETURN TRADE-OFF

plt.figure(figsize=(10, 6))

plt.plot(
    np.array(portfolio_risks) * 100,
    np.array(portfolio_returns) * 100,
    marker="o",
    linestyle="-",
    color="b"
)

plt.xlabel("Portfolio Risk (Volatility %)")
plt.ylabel("Expected Portfolio Return (%)")
plt.title("Markowitz Efficient Frontier")
plt.grid(True)
plt.tight_layout()
plt.show()

# 11. PLOT OPTIMAL ALLOCATION

plt.figure(figsize=(10, 6))

plt.bar(
    assets,
    optimal_weights * 100,
    color="skyblue",
    edgecolor="black"
)

plt.xlabel("Assets")
plt.ylabel("Portfolio Weight (%)")
plt.title(f"Optimal Portfolio Allocation (Risk Aversion = 2.0)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()