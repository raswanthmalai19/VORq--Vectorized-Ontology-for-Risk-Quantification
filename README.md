# VORq

**V**ectorized **O**ntology for **R**isk **Q**uantification

You type something like "Semiconductor export ban to China" or "Major pandemic outbreak in India". VORq works out what kind of event it is, follows the shock through a graph of sectors, and shows which sectors and companies would take the hit, how bad it could get, and the chain of links that got it there.

Each result comes with the path behind it, so you can see why a sector was hit and argue with it.

Please don't make money decisions with it. The probabilities, the links between sectors and the limits on each impact are set by hand. They are not fitted to market data, and nobody has checked the predictions against what really happened yet.

## Run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/raswanthmalai19/VORq--Vectorized-Ontology-for-Risk-Quantification.git
cd VORq--Vectorized-Ontology-for-Risk-Quantification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./start.sh
```

The dashboard opens on http://localhost:8501 and the API docs are on http://localhost:8000/docs. `start.sh` first stops any other uvicorn copy of VORq and any Streamlit app you have running. To start the two parts yourself:

```bash
python3 -m uvicorn vorq.api.main:app --port 8000
streamlit run vorq/ui/app.py --server.port 8501
```

For live economic data, set `FRED_API_KEY` to a free key from FRED. Without it VORq uses built in values.

## What happens to a scenario

1. **Sort it.** The text becomes one of ten event types: war, sanctions, pandemic, natural disaster, supply shock, political crisis, economic crisis, cyberattack, energy crisis or trade agreement.
2. **Branch it.** A small Bayesian network gives five versions of the event, from contained to global, each with a probability.
3. **Check the economy.** GDP growth, inflation, unemployment, interest rates, VIX, oil and the yield spread decide whether we're in expansion, slowdown, contraction or crisis. The same shock hits harder in a crisis.
4. **Spread it.** The shock moves up to three steps through a graph of 8 sectors and 52 links. No sector can fall more than 80% or gain more than 30%, and each event type has its own lower limit.
5. **Shake it.** 2,000 Monte Carlo runs with fat tails (Student t, 4 degrees of freedom) turn one number into a range, with VaR and CVaR.

## The API

```bash
curl -X POST http://localhost:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{"scenario_text": "Oil supply shock in the Middle East", "mc_iterations": 2000}'
```

| Endpoint | What it gives |
| --- | --- |
| `POST /simulate` | the full result: branches, sectors, companies, risk range, chains |
| `POST /quick-score` | a fast score only |
| `GET /scenario-tree?event=war&confidence=0.6` | the branches for one event type |
| `GET /macro-context` | the economic numbers and the regime |
| `GET /validation/calibration` | how the logged predictions compare with outcomes, once there are any |
| `GET /graph`, `GET /labels`, `GET /health` | the graph, the event types, the status |

## What doesn't work well yet

- **The classifier is weak.** DistilBERT was fine-tuned on only 127 made up sentences, and it got 34.8% right on the 23 kept aside. The weights aren't in this repo, so a fresh clone uses keyword matching. The training notebook is `colab/01_train_event_extractor.ipynb`.
- **Nothing is scored against reality.** The app logs its predictions and can compute a Brier score, but no outcomes have been filled in, so there isn't one to report.
- **Company numbers are rough.** Each company gets its sector's impact times a hand-set multiplier.
- **The notebooks in `colab/` are experiments.** The rolling VAR, the agent model and the learned probability tables don't feed the app.

## Where things are

```
vorq/engine/     classifier, Bayesian branches, causal graph, scoring
vorq/api/        FastAPI app and the sector graph (JSON)
vorq/data/       FRED client, cached values, prediction log
vorq/ui/         Streamlit dashboard
notebooks/       the first version of the engine, step by step
colab/           training and experiments
tests/           pytest tests
```

Run the tests with `python3 -m pytest tests/`.

## Built on

DistilBERT from Hugging Face, NetworkX for the graph, pgmpy (optional, to check the network), FRED for the economic data, FastAPI and Streamlit.

MIT licence.
