# ── 1. Data loader & price interpolator ─────────────────────────────────────
from typing import Union
from datetime import datetime,date, timedelta
import csv
import os
import sys
def load_price_curve(filepath: str) -> list[tuple[datetime, float]]:
    """Load CSV and return sorted list of (date, price) tuples."""
    curve = []
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            d = datetime.strptime(row["Dates"].strip(), "%m/%d/%y").date()
            p = float(row["Prices"])
            curve.append((d, p))
    curve.sort(key=lambda x: x[0])
    return curve


def interpolate_price(curve: list[tuple[date, float]],
                      target: Union[date, str]) -> float:
    """
    Return the linearly interpolated price for any target date.
    Dates before the curve start or after the curve end are
    extrapolated flat from the nearest endpoint.
    """
    if isinstance(target, str):
        target = datetime.strptime(target, "%Y-%m-%d").date()

    dates  = [c[0] for c in curve]
    prices = [c[1] for c in curve]

    if target <= dates[0]:
        return prices[0]
    if target >= dates[-1]:
        return prices[-1]

    for i in range(len(dates) - 1):
        if dates[i] <= target <= dates[i + 1]:
            t = (target - dates[i]).days / (dates[i + 1] - dates[i]).days
            return prices[i] + t * (prices[i + 1] - prices[i])

    raise ValueError(f"Date {target} not bracketed in curve.")


# ── 2. Core pricing function ─────────────────────────────────────────────────

def price_storage_contract(
    injection_dates:    list[Union[date, str]],
    withdrawal_dates:   list[Union[date, str]],
    injection_prices:   list[float],
    withdrawal_prices:  list[float],
    injection_rate:     float,
    withdrawal_rate:    float,
    max_storage:        float,
    daily_storage_cost: float,
    verbose:            bool = True,
) -> float:
    """
    Price a natural gas storage contract.

    Parameters
    ----------
    injection_dates    : List of dates on which gas is injected.
    withdrawal_dates   : List of dates on which gas is withdrawn.
    injection_prices   : Market price (per MMBtu) on each injection date.
    withdrawal_prices  : Market price (per MMBtu) on each withdrawal date.
    injection_rate     : Volume injected per injection event (MMBtu).
    withdrawal_rate    : Volume withdrawn per withdrawal event (MMBtu).
    max_storage        : Maximum volume the facility can hold (MMBtu).
    daily_storage_cost : Cost per MMBtu per day while gas is in storage ($).
    verbose            : Print detailed cash-flow breakdown.

    Returns
    -------
    float : Net contract value ($). Positive = profitable.
    """

    # ── Normalise dates ──────────────────────────────────────────────────────
    def to_date(d):
        return datetime.strptime(d, "%Y-%m-%d").date() if isinstance(d, str) else d

    inj_dates  = [to_date(d) for d in injection_dates]
    with_dates = [to_date(d) for d in withdrawal_dates]

    if len(inj_dates) != len(injection_prices):
        raise ValueError("injection_dates and injection_prices must be the same length.")
    if len(with_dates) != len(withdrawal_prices):
        raise ValueError("withdrawal_dates and withdrawal_prices must be the same length.")

    # ── Validate volumes ─────────────────────────────────────────────────────
    total_injected   = injection_rate  * len(inj_dates)
    total_withdrawn  = withdrawal_rate * len(with_dates)

    if total_injected > max_storage:
        raise ValueError(
            f"Total injected volume ({total_injected:,.0f} MMBtu) exceeds "
            f"max storage ({max_storage:,.0f} MMBtu)."
        )
    if total_withdrawn > total_injected:
        raise ValueError(
            f"Total withdrawn ({total_withdrawn:,.0f} MMBtu) exceeds "
            f"total injected ({total_injected:,.0f} MMBtu)."
        )

    # ── Build event timeline ─────────────────────────────────────────────────
    # Each event: (date, type, volume, price)
    events = []
    for d, p in zip(inj_dates, injection_prices):
        events.append((d, "inject",   injection_rate,  p))
    for d, p in zip(with_dates, withdrawal_prices):
        events.append((d, "withdraw", withdrawal_rate, p))
    events.sort(key=lambda e: e[0])

    # ── Simulate storage and compute cash flows ──────────────────────────────
    storage_balance   = 0.0      # current volume in storage (MMBtu)
    purchase_cost     = 0.0      # total spent buying gas
    sales_revenue     = 0.0      # total received selling gas
    storage_cost_total = 0.0     # total storage fees paid

    prev_date  = None
    cashflows  = []              # records for verbose output

    for event_date, etype, volume, price in events:

        # Accrue storage cost since last event
        if prev_date is not None and storage_balance > 0:
            days_held = (event_date - prev_date).days
            cost      = storage_balance * daily_storage_cost * days_held
            storage_cost_total += cost
            cashflows.append({
                "date":   event_date,
                "type":   "storage fee",
                "volume": storage_balance,
                "days":   days_held,
                "price":  daily_storage_cost,
                "flow":   -cost,
            })

        if etype == "inject":
            if storage_balance + volume > max_storage:
                raise ValueError(
                    f"Injection on {event_date} would exceed max storage capacity."
                )
            cost           = volume * price
            purchase_cost += cost
            storage_balance += volume
            cashflows.append({
                "date":   event_date,
                "type":   "injection (buy)",
                "volume": volume,
                "days":   None,
                "price":  price,
                "flow":   -cost,
            })

        elif etype == "withdraw":
            if volume > storage_balance:
                raise ValueError(
                    f"Withdrawal of {volume:,.0f} MMBtu on {event_date} exceeds "
                    f"available storage ({storage_balance:,.0f} MMBtu)."
                )
            revenue         = volume * price
            sales_revenue  += revenue
            storage_balance -= volume
            cashflows.append({
                "date":   event_date,
                "type":   "withdrawal (sell)",
                "volume": volume,
                "days":   None,
                "price":  price,
                "flow":   +revenue,
            })

        prev_date = event_date

    # ── Final storage balance check ──────────────────────────────────────────
    # Any gas left in storage at contract end has no value modelled here.
    # A real desk would handle residual volume separately.

    net_value = sales_revenue - purchase_cost - storage_cost_total

    # ── Verbose output ───────────────────────────────────────────────────────
    if verbose:
        print("\n" + "═" * 65)
        print("  GAS STORAGE CONTRACT — PRICING BREAKDOWN")
        print("═" * 65)

        print(f"\n  {'Date':<13} {'Event':<22} {'Volume':>10} {'Price':>9} {'Cash Flow':>12}")
        print(f"  {'-'*13} {'-'*22} {'-'*10} {'-'*9} {'-'*12}")

        for cf in cashflows:
            vol_str  = f"{cf['volume']:>10,.0f}"
            if cf["type"] == "storage fee":
                price_str = f"  {cf['price']:.4f}/d"
                extra     = f" × {cf['days']}d"
            else:
                price_str = f"  ${cf['price']:>7.2f}"
                extra     = ""
            flow_str = f"{'':>2}{'$':>1}{cf['flow']:>10,.2f}"
            print(f"  {str(cf['date']):<13} {cf['type']+extra:<22} {vol_str} {price_str} {flow_str}")

        print(f"\n  {'─'*65}")
        print(f"  {'Sales revenue':<35} ${sales_revenue:>12,.2f}")
        print(f"  {'Purchase cost':<35} ${-purchase_cost:>12,.2f}")
        print(f"  {'Total storage fees':<35} ${-storage_cost_total:>12,.2f}")
        print(f"  {'─'*65}")
        verdict = "PROFIT" if net_value >= 0 else "LOSS"
        print(f"  {'Net contract value  [' + verdict + ']':<35} ${net_value:>12,.2f}")
        print("═" * 65 + "\n")

    return net_value


# ── 3. Helper: auto-price from the CSV curve ─────────────────────────────────

def price_contract_from_curve(
    curve:              list[tuple[date, float]],
    injection_dates:    list[Union[date, str]],
    withdrawal_dates:   list[Union[date, str]],
    injection_rate:     float,
    withdrawal_rate:    float,
    max_storage:        float,
    daily_storage_cost: float,
    verbose:            bool = True,
) -> float:
    """
    Convenience wrapper: looks up (or interpolates) prices from the
    historical CSV curve rather than requiring the user to supply them.
    """
    inj_prices  = [interpolate_price(curve, d) for d in injection_dates]
    with_prices = [interpolate_price(curve, d) for d in withdrawal_dates]
    return price_storage_contract(
        injection_dates    = injection_dates,
        withdrawal_dates   = withdrawal_dates,
        injection_prices   = inj_prices,
        withdrawal_prices  = with_prices,
        injection_rate     = injection_rate,
        withdrawal_rate    = withdrawal_rate,
        max_storage        = max_storage,
        daily_storage_cost = daily_storage_cost,
        verbose            = verbose,
    )


# ── 4. Test cases ────────────────────────────────────────────────────────────

def run_tests(curve):

    SEP = "\n" + "━" * 65

    # ── Test 1: Single inject / single withdraw (classic summer→winter) ──────
    print(SEP)
    print("  TEST 1 — Single injection (May 2021, cheap) → Single withdrawal (Dec 2021, expensive)")
    print("━" * 65)
    price_contract_from_curve(
        curve              = curve,
        injection_dates    = ["2021-05-31"],
        withdrawal_dates   = ["2021-12-31"],
        injection_rate     = 10_000,        # 10,000 MMBtu per event
        withdrawal_rate    = 10_000,
        max_storage        = 50_000,        # max 50,000 MMBtu
        daily_storage_cost = 0.02,          # $0.02 / MMBtu / day
    )

    # ── Test 2: Multi-leg — three injections, three withdrawals ─────────────
    print(SEP)
    print("  TEST 2 — Multiple injections (spring) → Multiple withdrawals (winter)")
    print("━" * 65)
    price_contract_from_curve(
        curve              = curve,
        injection_dates    = ["2022-04-30", "2022-05-31", "2022-06-30"],
        withdrawal_dates   = ["2022-11-30", "2022-12-31", "2023-01-31"],
        injection_rate     = 8_000,
        withdrawal_rate    = 8_000,
        max_storage        = 50_000,
        daily_storage_cost = 0.015,
    )

    # ── Test 3: Storage cost wipes out the spread ────────────────────────────
    print(SEP)
    print("  TEST 3 — High storage cost erodes profit")
    print("━" * 65)
    price_contract_from_curve(
        curve              = curve,
        injection_dates    = ["2023-05-31"],
        withdrawal_dates   = ["2023-12-31"],
        injection_rate     = 10_000,
        withdrawal_rate    = 10_000,
        max_storage        = 50_000,
        daily_storage_cost = 0.10,          # very high: $0.10/MMBtu/day
    )

    # ── Test 4: Manually supplied prices (desk override) ────────────────────
    print(SEP)
    print("  TEST 4 — Manually supplied prices (desk quote override)")
    print("━" * 65)
    price_storage_contract(
        injection_dates    = ["2024-03-31", "2024-04-30"],
        withdrawal_dates   = ["2024-08-31", "2024-09-30"],
        injection_prices   = [11.50, 11.00],   # desk-quoted buy prices
        withdrawal_prices  = [12.80, 12.60],   # desk-quoted sell prices
        injection_rate     = 15_000,
        withdrawal_rate    = 15_000,
        max_storage        = 50_000,
        daily_storage_cost = 0.02,
    )

    # ── Test 5: Capacity breach guard ────────────────────────────────────────
    print(SEP)
    print("  TEST 5 — Capacity breach (expect error)")
    print("━" * 65)
    try:
        price_contract_from_curve(
            curve              = curve,
            injection_dates    = ["2021-04-30", "2021-05-31", "2021-06-30"],
            withdrawal_dates   = ["2021-11-30"],
            injection_rate     = 20_000,       # 60,000 total > 50,000 cap
            withdrawal_rate    = 20_000,
            max_storage        = 50_000,
            daily_storage_cost = 0.02,
        )
    except ValueError as e:
        print(f"  [Caught expected error] {e}\n")


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Nat_Gas.csv"
    if not os.path.exists(filepath):
        print(f"[Error] CSV not found: {filepath}")
        sys.exit(1)

    curve = load_price_curve(filepath)
    print(f"\n  Loaded price curve: {len(curve)} monthly points "
          f"({curve[0][0]} → {curve[-1][0]})")

    run_tests(curve)
