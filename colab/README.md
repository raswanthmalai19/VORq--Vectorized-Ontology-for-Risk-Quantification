# Training and experiments

These notebooks are easier to run in [Google Colab](https://colab.research.google.com/) than on a laptop. The saved run of the first one was on a CPU and took about two minutes.

| Notebook | What it does | Used by the app |
| --- | --- | --- |
| `01_train_event_extractor.ipynb` | fine-tunes DistilBERT to name the event type | yes, if you copy the weights |
| `02_tvp_var_training.ipynb` | rolling VAR on FRED data | no |
| `03_agent_based_simulation.ipynb` | agents panicking and recovering in a market shock | no |
| `04_bayesian_network_learning.ipynb` | fits the probability tables from generated samples | no |

After the first notebook, copy everything in `vorq_model_output/best_model` to `vorq/models/event_classifier/`, so that `model.safetensors` sits next to `config.json`. Restart the API and `/health` should say the model is loaded.
