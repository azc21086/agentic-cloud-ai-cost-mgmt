# Approval sheet and decision log (v2)

```bash
gcsi review --input bill.csv                                   # also writes results/review/approvals.csv
gcsi record --sheet results/review/approvals.csv               # adds the marks to decision_log.csv, prints a scorecard
gcsi review --input next_bill.csv --log decision_log.csv       # decided cases are not asked again
```

Open `approvals.csv` in a spreadsheet and fill in only the last five columns:

| Column | Fill in |
|---|---|
| `reviewer` | a name (required) |
| `verdict` | `approve` or `reject` the proposed action (required) |
| `real_problem` | `yes`, `no` or `unsure`: was this a real problem? |
| `actual_cause` | `idle_resource`, `runaway_job`, `transfer_spike`, `price_change`, `demand`, `new_workload`, `one_off`, `data_error`, `other` |
| `note` | anything |

Rows left empty are skipped and can be filled in later. Automatic cases are listed too. Mark a few, since that is the only way to
learn whether they were right.

**What protects the record.** If any row is wrong, nothing is recorded and the message lists each row to fix. A sheet with marks in
it is never overwritten: the next review writes `approvals_2.csv`. The log is append only, so a changed mark is added and the
earlier one stays. Recording the same sheet twice adds nothing. Names are typed, not verified, so this is a working record and not
a signed approval.

**When a decided case comes back.** The same cost line over the same days is not asked again, unless its weekly amount has grown by
more than half.

**What the scorecard can say.** How often reviewers agreed, how many flags were real, and how many automatic cases were not fine.
These are judgments on flagged cases. Problems that were never flagged are not in the sheet, so it cannot say what was missed.

Approving a case does not execute anything.
