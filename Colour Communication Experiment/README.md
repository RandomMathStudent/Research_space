# Colour Communication Experiment

## First practical run

`run_pilot.py` implements the outline's frozen, independent-trial baseline:

- 100 seeded targets by default, including curated greys, saturated colours, and similar shades.
- The same OpenRouter model plays both roles; the guesser receives only the description.
- No feedback, cross-trial history, or model training.
- Each trial is appended to JSONL immediately, including invalid guesses and rule flags.
- Reward is the outline's normalized Euclidean RGB score; invalid guesses receive zero.
- Before each generation call, the runner uses OpenRouter's public model pricing and the token limit to estimate and guard per-run cost.

The default model is `google/gemini-3.8-flash`. Override it with an OpenRouter model ID if desired. Set the API key only in the shell environment, not in this folder:

```powershell
$env:OPENROUTER_API_KEY = "your-key"
python "Colour Communication Experiment\run_pilot.py" --count 2 --max-cost-usd 2
```

The two-trial run is a smoke test. Once its prompts and output look right, run the 100-trial baseline:

```powershell
python "Colour Communication Experiment\run_pilot.py"
```

Results default to `Colour Communication Experiment\results\pilot_<UTC timestamp>.jsonl`. The runner refuses to overwrite output files. `--max-cost-usd` is a per-run estimated ceiling; it reserves a token-based estimate before each API call and uses reported token usage when available. This is a safeguard, not a provider-enforced billing limit. Model pricing can change, so review the displayed estimate and OpenRouter activity before expanding the run.

Run the offline checks without an API key:

```powershell
python -m unittest discover -s "Colour Communication Experiment" -p "test_*.py"
```

This pilot tests ordinary-language reconstruction only. It does not implement repeated-play adaptation, joint RL, or human evaluation.
