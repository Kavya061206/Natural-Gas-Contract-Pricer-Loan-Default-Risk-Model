# 🔥 Natural Gas Contract Pricer & Loan Default Risk Model

> A quantitative finance toolkit for pricing natural gas storage contracts and predicting loan default probabilities using classical machine learning and dynamic programming — built entirely in pure Python with no external dependencies.

---

## 📌 Project Overview

This project was developed as a three-part quantitative analysis pipeline:

1. **Natural Gas Price Analysis** — Explore historical monthly price data, identify seasonal trends, and visualize patterns such as the winter premium and spring trough.
2. **Gas Storage Contract Pricer** — Model all cash flows of a natural gas storage contract (injection costs, withdrawal revenue, storage fees) and compute net contract value for any set of trade dates.
3. **Loan Default Risk Model & FICO Rating Map** — Train multiple ML models to predict borrower probability of default (PD), compute expected loss on a loan, and map FICO scores to credit ratings using dynamic programming-based quantization.

---

## 📁 Repository Structure

```
├── nat_gas_analysis.py          # Part 1: Historical price analysis & seasonal trends
├── gas_contract_pricer.py       # Part 2: Storage contract pricing model
├── loan_default_model.py        # Part 3a: PD model & expected loss calculator
├── dynamic_pgm&log_fun.py       # Part 3b: FICO quantization via DP (MSE & Log-Likelihood)
├── Nat_Gas.csv                  # Monthly natural gas price data (Oct 2020 – Sep 2024)
├── Task_3_and_4_Loan_Data.csv   # Borrower loan dataset (10,000 records)
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- No external libraries required — uses only the Python standard library (`csv`, `math`, `random`, `collections`, `datetime`)

### Installation

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

No `pip install` needed.

---

## ▶️ Usage

### Part 1 — Natural Gas Price Analysis

```bash
python nat_gas_analysis.py "Nat_Gas.csv"
```

Outputs seasonal averages, year-over-year changes, month-on-month movements, and key trend findings.

---

### Part 2 — Gas Storage Contract Pricer

```bash
python gas_contract_pricer.py "Nat_Gas.csv"
```

Runs 5 built-in test cases covering single-leg trades, multi-leg contracts, explicit pricing, losing trades, and capacity constraint scenarios.

To use the pricer in your own code:

```python
from gas_contract_pricer import load_price_curve, price_contract
from datetime import datetime

curve = load_price_curve("Nat_Gas.csv")

result = price_contract(
    injection_dates   = [datetime(2021, 5, 31)],
    withdrawal_dates  = [datetime(2021, 12, 31)],
    injection_prices  = None,          # interpolated from curve
    withdrawal_prices = None,
    injection_rate    = 500_000,       # MMBtu
    withdrawal_rate   = 500_000,
    max_volume        = 1_000_000,
    storage_cost_rate = 0.005,         # $/MMBtu/day
    price_curve       = curve,
)

print(f"Net Contract Value: ${result['value']:,.2f}")
```

**Input parameters:**

| Parameter | Description |
|-----------|-------------|
| `injection_dates` | Dates on which gas is purchased and injected |
| `withdrawal_dates` | Dates on which gas is sold and withdrawn |
| `injection_prices` | Buy price per MMBtu (or `None` to interpolate) |
| `withdrawal_prices` | Sell price per MMBtu (or `None` to interpolate) |
| `injection_rate` | MMBtu that can be injected per day |
| `withdrawal_rate` | MMBtu that can be withdrawn per day |
| `max_volume` | Maximum storage capacity in MMBtu |
| `storage_cost_rate` | Cost per MMBtu per day while gas is held |

---

### Part 3a — Loan Default Model & Expected Loss

```bash
python loan_default_model.py "Task_3_and_4_Loan_Data.csv"
```

Trains and compares three models, then outputs expected loss for sample borrowers.

To call the expected loss function directly:

```python
from loan_default_model import load_data, train_test_split, RandomForest, expected_loss

X, y = load_data("Task_3_and_4_Loan_Data.csv")
Xtr, ytr, _, _ = train_test_split(X, y)

model = RandomForest(n_trees=15, max_depth=6)
model.fit(Xtr, ytr)

result = expected_loss(
    credit_lines_outstanding = 2,
    loan_amt_outstanding     = 8000.0,
    total_debt_outstanding   = 15000.0,
    income                   = 55000.0,
    years_employed           = 3,
    fico_score               = 620,
    model                    = model,
    recovery_rate            = 0.10,
)

print(f"PD: {result['pd']:.2%}")
print(f"Expected Loss: ${result['expected_loss']:,.2f}")
```

**Expected Loss Formula:**

```
EL = PD × LGD × EAD
   = PD × (1 - Recovery Rate) × Loan Amount Outstanding
```

---

### Part 3b — FICO Score Quantization & Rating Map

```bash
python "dynamic_pgm&log_fun.py" "Task_3_and_4_Loan_Data.csv" 5
```

The second argument sets the number of rating buckets (default: 5).

**Sample output — Log-Likelihood optimal boundaries:**

| Rating | FICO Range | Default Rate | Risk Level |
|--------|-----------|-------------|------------|
| 1 | 697 – 850 | 4.65% | Lowest risk |
| 2 | 641 – 696 | 10.51% | Low risk |
| 3 | 581 – 640 | 20.45% | Medium risk |
| 4 | 521 – 580 | 38.10% | High risk |
| 5 | 408 – 520 | 66.11% | Highest risk |

---

## 🧠 Methods & Techniques

### Natural Gas Pricing
- **Linear interpolation** of monthly price curve to price any calendar date
- **Cash flow simulation** across a chronological event timeline
- Storage cost accrual calculated daily between events
- Hard constraints on injection rate and maximum storage volume

### Machine Learning (Loan Default)
- **Logistic Regression** — gradient descent with L2 regularisation; features standardised with a custom `StandardScaler`
- **Decision Tree** — CART algorithm with Gini impurity splitting; configurable depth and minimum samples
- **Random Forest** — bootstrap aggregation of decision trees with random feature subsets; reduces overfitting

### Dynamic Programming (FICO Quantization)
Two optimization objectives are solved with DP:

- **MSE minimization** — minimizes `Σ(score - bucket_mean)²` across all buckets
- **Log-Likelihood maximization** — maximizes `Σ [ k·ln(p) + (n-k)·ln(1-p) ]` where `p = defaults/total` per bucket

The DP state is `dp[i][b]` = best cost to partition the first `i` unique FICO values into `b` buckets. Boundaries are recovered by traceback. Complexity: **O(N² × B)** vs brute-force O(N^B).

---

## 📊 Key Findings

- Natural gas prices follow a consistent **W-shaped seasonal pattern** — winter peaks (Nov–Jan) and spring troughs (May)
- A clear **upward structural trend** of ~$0.50/year is visible across the 2020–2024 dataset
- The **Random Forest** model achieves the best AUC on held-out test data
- The **log-likelihood** quantization produces more credit-meaningful FICO buckets than MSE, with default rates that roughly double at each rating step

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

## 🙋 Author

Made as part of a quantitative finance internship project.  
Feel free to open an issue or pull request for suggestions and improvements.
