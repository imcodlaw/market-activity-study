# Is a busy coin worth trading?

When a coin suddenly trades far more than usual, does that tell us how much the price will move, or which way?

| Question | Answer (21 large Binance perpetuals, 2023-2026) |
|---|---|
| **How much?** | **Yes.** The busiest tenth of sessions moves about 100 bps in 4 hours, the quietest about 50, in both halves of the data |
| **Which way?** | **No.** No activity level gives a return that covers fees, in either half |
| **Buy when the scanner fires?** | **No.** Volume alone matches simply holding. With a 3% rise added, the average looks good, but it comes from about 5 days out of 400+ |

Read [market_activity.ipynb](market_activity.ipynb). It also shows a flaw in the original scanner: 86% of its signals fired in the first 15 minutes of a session,
and a beautiful pattern that mostly vanished once it used only what was known at the time.

## Files
| File | What it does |
|---|---|
| `market_activity.ipynb` | The study: charts, tables, conclusions |
| `activity.py` | The activity measure, the scanner rules and the later returns |
| `test_activity.py` | Small cases that can be checked by hand, including one for look-ahead |
| `download.py` | Gets the public Binance data |
| `results/` | Small tables, so the notebook runs without the download |

## Run it
```bash
pip install -r requirements.txt
pytest
jupyter notebook market_activity.ipynb    # works straight away from results/

python download.py                        # optional: rebuild everything, about 1 GB
python activity.py
```
