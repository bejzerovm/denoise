Place the trained checkpoint here as **best_model.pt** (state_dict of
BaselineUNet from Part 1). The service loads it at startup.

For local testing without real weights, generate an untrained one:

    python scripts/make_dummy_weights.py
