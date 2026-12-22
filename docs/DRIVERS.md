# Multi-driver forecast (v2)

```bash
gcsi review --input bill.csv --drivers usage.csv --drivers customers.csv --policy policy.toml
gcsi review --input bill.csv --drivers metrics.csv --use users,daily_revenue
```

## The rule

Spend is forecast from the business drivers behind it. A day that leaves the forecast range is flagged. The incident then
carries how much of the change the drivers explain. A rise that follows its drivers is demand. A rise they do not explain, or a
cost that stays up after its drivers fall, is an incident. Set `flag_drops = true` in the policy to flag falls in spend as well.

## Driver files

One CSV per source, with a `date` column, one numeric column per driver, and any of `entity`, `product`, `provider`, `category`
to say which cost lines it belongs to. With none of those, it applies to every line. Several rows per day are added up, which is
right for counts and amounts and wrong for rates. ID columns are left out. At most six drivers; `--use` picks them by name.

## How it works

- Least squares on the last twelve weeks: trend, weekday and one weight per driver. Weights cannot be negative.
- Past data only. A missing driver value is carried forward for up to seven days. After that the day is not scored.
- Explained share: the drivers' percentage changes, weighted by what each has contributed to that line, over the change in spend.
  With one driver this is the v1 calculation. A move in the opposite direction never counts as explained.
- With a FOCUS export, the provider's metered quantity is left out once business drivers are given, because it restates the bill.
- The report states the typical forecast miss with and without the drivers, and warns when they do not help.

## Test on labeled synthetic data

`python scripts/compare_drivers.py`: 90 datasets (three noise levels, 30 seeds), 1,170 labeled events. The window length was
chosen on seeds 1 to 8; the results below are from seeds 100 to 129. "Unexplained" means flagged and called an incident.

| Event | Events | Right answer | Usage only (v1): unexplained | Multi-driver: unexplained |
|---|---|---|---|---|
| Idle resource, runaway job | 180 | incident | 177 | 179 |
| Cost stays up after demand falls | 270 | incident | 97 | 210 |
| Spend falls with no driver move | 90 | incident | 0 (not looked for) | 87 |
| Customer growth | 180 | demand | 153 (wrong) | 46 (wrong) |
| Usage growth | 180 | demand | 0 | 24 (wrong) |
| Demand falls and spend follows | 270 | demand | 4 (wrong) | 25 (wrong) |

Flags on rises with no event behind them: 211 with usage only, 35 with several drivers. Looking for falls adds 81 more.

**What it does worse.** Usage-led growth is sometimes called unexplained (24 of 180), where the usage-only method was never wrong.
The more drivers there are, the harder it is to tell which one matters, above all in noisy data.

**What this does not show.** The data was built from drivers, so it favors a method that reads them. It checks that the rule
works as stated. It is not evidence of performance on real spend. Weights are associations in past data, not proof of cause.
The model reasoner has not been tested with driver evidence.

## v1 and the paper

This is a separate module and is used only with `--drivers` or `flag_drops`. The v1 detector, the paper's experiment and its
stored results are unchanged.
