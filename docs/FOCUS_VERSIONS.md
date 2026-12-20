# FOCUS versions (v2)

v2 adds a version-aware loader, `gcsi.focus.load_focus_files`, selected on the command line with `--format focus_any`.
The v1 loader (`--format focus`, and the `auto` choice) is unchanged, so every v1 result stays reproducible.

## What it reads

- One file, several files, a directory or a glob. CSV, gzip CSV and Parquet (Parquet needs `pip install pyarrow`).
- Files from different FOCUS versions in one load. Columns are matched per file, without regard to case, spaces or underscores.
- Provider is taken from `ServiceProviderName` (the name in the FOCUS 1.4 column table) or `ProviderName` (1.0 and 1.1 files).
  Provider *values* can differ between versions (for example "AWS" and "Amazon Web Services"); pass `provider_map` to join them.

## What it does not guess

- **Version.** The loader reports the lowest version consistent with the columns. Markers: 1.2 `BillingAccountType`;
  1.3 the `Allocated*` columns and `ContractApplied`; 1.4 `CommitmentProgramEligibilityDetails`, `PaymentCurrencyBilledCost`,
  `PaymentCurrencyInvoiceDetailId`. A file with none is reported as "1.0-1.1", which is a lower bound, not a finding.
- **Currency.** If the files hold more than one `BillingCurrency` the load stops. Pass `currency="USD"` (or another) to choose.
- **Split cost allocation (1.3 and later).** Costs are summed as given. The loader reports that allocation columns are present
  and does not interpret them.
- **Overlap.** Files whose date ranges overlap are flagged, since a month exported twice would count twice.
- **Charges.** As in v1, only `ChargeCategory = Usage` is kept by default, so purchases, taxes, credits and adjustments do not
  appear as anomalies. Pass `include_charges=()` to keep every row.

## Cost measure

`cost="effective"` (default; falls back to `BilledCost`, then `ContractedCost`), `"billed"`, `"contracted"` or `"list"`.

## Load report

`load_focus_files` returns `(panel, report)`. `report.to_text()` lists, per file, the version lower bound, rows read and kept,
the cost and provider columns used, the date range, the number of `ChargeClass = Correction` rows and the number of negative
cost rows. Keep this with any result that rests on the data.

## Status of testing

- FOCUS 1.0: tested on the public FinOps Foundation sample files (1,000, 10,000 and 100,000 rows). The output is identical to
  the v1 loader on all three.
- FOCUS 1.2 to 1.4: tested on files built to the column names in the FOCUS 1.4 column table. No public FOCUS 1.4 export was
  available to test against, so behavior on a real 1.4 export is unverified.
