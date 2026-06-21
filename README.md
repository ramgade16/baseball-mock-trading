# Baseball Mock Trading Model

```bash
python final_model.py run-all --skip-fetch
```

Runs settlement TVs, one-week forecast, and spreads/baskets. All tables print to the terminal; CSVs are also written.

### Or run separately

**1. Settlement TVs** (ESPN + model + combined, 50k sims):

```bash
python final_model.py run --skip-fetch
```

**2. One-week TV forecast** (ESPN week + combined remainder, 1k×500 sims):

```bash
python final_model.py one-week --skip-fetch
```

**3. Spreads & baskets** (needs `combined_probs.csv` and `one_week_tv.csv`):

```bash
python final_model.py spreads --skip-fetch
```

Runs **one** combined path simulation (default 50k) for basket validity, correlation, and today's spread stats. Middle-spread direction uses the one-week TV forecast (ΔX = ΔTV_long − ΔTV_short) — no extra nested sims.

**4. Weekly trades** (interactive — cumulative positions saved to CSV):

```bash
python final_model.py trades
```

Prompts for team name, quantity (+ buy / − sell), and price. Re-run each week to add more trades; positions accumulate across weeks.

- `positions.csv` — team, net_position, avg_price, week_updated
- `trades_log.csv` — full history of every trade

**5. View portfolio:**

```bash
python final_model.py positions
python final_model.py positions --with-tv   # includes model TV and mark-to-market PnL
```

## Defaults

| Command | Simulations |
|---------|-------------|
| `run` / `run-all` settlement | 50,000 per source |
| `one-week` | 1,000 outer × 500 inner |
| `spreads` path sims | 50,000 (single pass) |
