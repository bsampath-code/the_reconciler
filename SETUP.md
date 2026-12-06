# Setup and execution

## Requirements

- Linux with Python 3.10 or newer and its standard library.
- No third-party Python packages, network access, cloud service, or API key is required.
- Two locally authorized CSV files with these columns: `record_id`, `name`, `jurisdiction`, `city`, `address_line`, `incorporated`, and `registry_ref`.

## Clean Linux setup

From a fresh checkout, verify Python and make the runner executable:

```sh
python3 --version
chmod +x run.sh
```

Run from the project directory, passing paths to the two inputs and the output:

```sh
./run.sh register_a.csv register_b.csv matches.csv
```

If the local inputs are stored in `data/`, use:

```sh
./run.sh data/register_a.csv data/register_b.csv matches.csv
```

The runner requires exactly three positional paths. It checks that both inputs are files; the application validates CSV headers, duplicate/blank IDs, and row shape before matching. The output path may not alias either input. Inputs are only read.

`matches.csv` has no header and contains exactly two CSV fields per output row: the original `a_record_id` and `b_record_id`. No score is included. If the inputs admit multiple matches for one record, each accepted pair is written; the application does not impose a one-to-one assignment.

Progress and summary diagnostics are written to standard error. The output file contains match rows only. A successful run exits with status 0. Invalid arguments or input files exit nonzero; processing and output errors also exit nonzero.

## Dataset-free checks

```sh
python3 -m compileall -q reconciler evaluation analysis benchmarks tests
python3 -m unittest discover -s tests -v
python3 scripts/validate_publication.py
```

The public CI runs these checks without registry files. Full production execution and benchmarking require locally supplied datasets and are not part of public CI.
