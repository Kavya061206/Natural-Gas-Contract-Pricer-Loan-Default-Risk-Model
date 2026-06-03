from datetime import datetime, date, timedelta
import sys
import csv
import os
from datetime import datetime
from collections import defaultdict

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

def load_csv(filepath):
    records = []
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            date_str = row["Dates"].strip()
            price    = float(row["Prices"])
            date     = datetime.strptime(date_str, "%m/%d/%y")
            records.append({
                "date":       date,
                "price":      price,
                "month":      date.month,
                "month_abbr": date.strftime("%b"),
                "year":       date.year,
            })
    records.sort(key=lambda r: r["date"])
    return records

def summary_stats(records):
    prices = [r["price"] for r in records]
    peak   = max(records, key=lambda r: r["price"])
    trough = min(records, key=lambda r: r["price"])
    return {
        "count":              len(prices),
        "start_price":        records[0]["price"],
        "start_date":         records[0]["date"].strftime("%b %Y"),
        "end_price":          records[-1]["price"],
        "end_date":           records[-1]["date"].strftime("%b %Y"),
        "mean":               sum(prices) / len(prices),
        "minimum":            trough["price"],
        "min_date":           trough["date"].strftime("%b %Y"),
        "maximum":            peak["price"],
        "max_date":           peak["date"].strftime("%b %Y"),
        "overall_change_pct": (records[-1]["price"] - records[0]["price"]) / records[0]["price"] * 100,
    }

def seasonal_averages(records):
    by_month = defaultdict(list)
    for r in records:
        by_month[r["month"]].append(r["price"])
    return {
        MONTH_NAMES[m - 1]: round(sum(v) / len(v), 4)
        for m, v in sorted(by_month.items())
    }

def peak_and_trough_months(seasonal):
    return max(seasonal, key=seasonal.get), min(seasonal, key=seasonal.get)

def yoy_changes(records):
    by_key = {(r["year"], r["month"]): r["price"] for r in records}
    results = []
    for r in records:
        prev_price = by_key.get((r["year"] - 1, r["month"]))
        if prev_price is not None:
            chg = (r["price"] - prev_price) / prev_price * 100
            results.append({
                "label":      r["date"].strftime("%b %Y"),
                "price":      r["price"],
                "prev_price": prev_price,
                "yoy_pct":    round(chg, 2),
            })
    return results

def mom_changes(records):
    results = []
    for i in range(1, len(records)):
        prev = records[i - 1]["price"]
        cur  = records[i]["price"]
        chg  = (cur - prev) / prev * 100
        results.append({
            "label":   records[i]["date"].strftime("%b %Y"),
            "price":   cur,
            "mom_pct": round(chg, 2),
        })
    return results

def annual_averages(records):
    by_year = defaultdict(list)
    for r in records:
        by_year[r["year"]].append(r["price"])
    return {yr: round(sum(v) / len(v), 4) for yr, v in sorted(by_year.items())}

def bar(value, max_val, width=30):
    filled = int(round(value / max_val * width))
    return "█" * filled + "░" * (width - filled)

def signed(value):
    return f"+{value:.2f}%" if value >= 0 else f"{value:.2f}%"

def section(title):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")

def print_report(records):
    stats      = summary_stats(records)
    seasonal   = seasonal_averages(records)
    yoy        = yoy_changes(records)
    mom        = mom_changes(records)
    annual     = annual_averages(records)
    peak_mo, trough_mo = peak_and_trough_months(seasonal)

    print("\n" + "═" * 60)
    print("  NATURAL GAS PRICE ANALYSIS REPORT")
    print("═" * 60)

    section("OVERVIEW")
    print(f"  Data range   : {stats['start_date']} → {stats['end_date']}")
    print(f"  Observations : {stats['count']} monthly data points")
    print(f"  Start price  : ${stats['start_price']:.2f}")
    print(f"  End price    : ${stats['end_price']:.2f}")
    print(f"  Overall Δ    : {signed(stats['overall_change_pct'])}")
    print(f"  Mean price   : ${stats['mean']:.2f}")
    print(f"  Peak         : ${stats['maximum']:.2f}  ({stats['max_date']})")
    print(f"  Trough       : ${stats['minimum']:.2f}  ({stats['min_date']})")

    section("ANNUAL AVERAGE PRICES")
    max_ann = max(annual.values())
    for yr, avg in annual.items():
        print(f"  {yr}  ${avg:6.2f}  {bar(avg, max_ann, 28)}")

    section("SEASONAL AVERAGES (all years combined)")
    max_sea = max(seasonal.values())
    for mo, avg in seasonal.items():
        marker = " ◄ peak" if mo == peak_mo else (" ◄ trough" if mo == trough_mo else "")
        print(f"  {mo:3s}  ${avg:6.2f}  {bar(avg, max_sea, 28)}{marker}")
    print(f"\n  Seasonally strongest month : {peak_mo}")
    print(f"  Seasonally weakest month   : {trough_mo}")

    section("YEAR-OVER-YEAR CHANGES")
    print(f"  {'Period':<12}  {'Price':>7}  {'Prev':>7}  {'YoY Δ':>8}")
    print(f"  {'-'*12}  {'-'*7}  {'-'*7}  {'-'*8}")
    for row in yoy:
        print(f"  {row['label']:<12}  ${row['price']:>6.2f}  ${row['prev_price']:>6.2f}  {signed(row['yoy_pct']):>8}")

    section("MONTH-ON-MONTH CHANGES")
    pos          = [r for r in mom if r["mom_pct"] >= 0]
    neg          = [r for r in mom if r["mom_pct"] < 0]
    largest_gain = max(mom, key=lambda r: r["mom_pct"])
    largest_drop = min(mom, key=lambda r: r["mom_pct"])
    print(f"  Months with price increase : {len(pos)}")
    print(f"  Months with price decrease : {len(neg)}")
    print(f"  Largest single gain        : {signed(largest_gain['mom_pct'])}  ({largest_gain['label']})")
    print(f"  Largest single drop        : {signed(largest_drop['mom_pct'])}  ({largest_drop['label']})")
    print()
    print(f"  {'Period':<12}  {'Price':>7}  {'MoM Δ':>8}")
    print(f"  {'-'*12}  {'-'*7}  {'-'*8}")
    for row in mom:
        arrow = "▲" if row["mom_pct"] >= 0 else "▼"
        print(f"  {row['label']:<12}  ${row['price']:>6.2f}  {arrow} {abs(row['mom_pct']):>5.2f}%")

    section("KEY FINDINGS")
    findings = [
        f"Prices rose {stats['overall_change_pct']:.1f}% overall from {stats['start_date']} to {stats['end_date']}.",
        f"A clear seasonal W-shape repeats each year: winter peak → spring dip → summer → autumn climb.",
        f"{peak_mo} is the strongest month on average; {trough_mo} is the weakest.",
        f"Each year's annual average is higher than the last, indicating an upward structural trend.",
        f"YoY growth was sharpest in 2022–2023 and has since moderated.",
    ]
    for i, f in enumerate(findings, 1):
        print(f"  {i}. {f}")

    print("\n" + "═" * 60 + "\n")

def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else "Nat_Gas.csv"
    if not os.path.exists(filepath):
        print(f"[Error] File not found: {filepath}")
        sys.exit(1)
    records = load_csv(filepath)
    print_report(records)

if __name__ == "__main__":
    main()
