## Support Triage Agent

This agent reads `support_tickets/support_tickets.csv`, triages each ticket using:

- rule-based request-type + escalation logic
- keyword retrieval over the local markdown corpus in `data/`
- deterministic response generation (default)
- optional Grok API structured generation (with deterministic fallback)

Then it writes predictions to `support_tickets/output.csv`.

### Run (Deterministic)

From repository root:

```bash
python code/main.py
```

Windows PowerShell:

```powershell
python .\code\main.py
```

### Run (Grok API mode)

Set environment variables first:

```powershell
$env:XAI_API_KEY="your_xai_api_key"
$env:USE_GROK="1"
$env:GROK_MODEL="grok-3-mini"
$env:GROK_MODELS="grok-3-mini,grok-3-fast"
python .\code\main.py
```

```bash
export XAI_API_KEY="your_xai_api_key"
export USE_GROK=1
export GROK_MODEL=grok-3-mini
export GROK_MODELS=grok-3-mini,grok-3-fast
python code/main.py
```

Notes:
- `GROK_MODELS` is an ordered fallback list. If one model fails/limits, the next one is tried automatically.
- `.env` is auto-loaded by `code/main.py`, so you can also set these values there.

### Output Schema

The script writes:

- `status` (`replied` or `escalated`)
- `product_area`
- `response`
- `justification`
- `request_type` (`product_issue`, `feature_request`, `bug`, or `invalid`)

### Notes

- Uses only local corpus files under `data/` for retrieval context.
- No external Python dependencies required (standard library only).
- If Grok call fails, it automatically falls back to deterministic output for that row.
