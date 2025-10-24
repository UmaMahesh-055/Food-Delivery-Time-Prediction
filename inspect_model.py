import pickle
from pathlib import Path
# Find a .pkl model file in the current directory (prefer common names)
possible = ['best_delivery_time_model.pkl', 'food_delivery_time_model.pkl', 'delivery_time_model.pkl']
p = None
for name in possible:
    cand = Path(name)
    if cand.exists():
        p = cand
        break
if p is None:
    pkls = list(Path('.').glob('*.pkl'))
    if len(pkls) == 0:
        print('No .pkl files found in', Path('.').resolve())
        raise SystemExit(1)
    # pick the first one
    p = pkls[0]

print('Using model file:', p.name)
with p.open('rb') as f:
    model = pickle.load(f)

print('Model type:', type(model))
# Try to discover how many features the model expects
n = None
if hasattr(model, 'n_features_in_'):
    n = getattr(model, 'n_features_in_')
    print('n_features_in_:', n)
# If it's a pipeline, try to inspect the final estimator
try:
    from sklearn.pipeline import Pipeline
    if isinstance(model, Pipeline):
        print('Pipeline steps:', model.named_steps.keys())
        final = model.steps[-1][1]
        print('Final estimator type:', type(final))
        if hasattr(final, 'n_features_in_'):
            print('final.n_features_in_:', final.n_features_in_)
        if hasattr(final, 'feature_names_in_'):
            print('final.feature_names_in_:', final.feature_names_in_)
except Exception:
    pass

# Feature names (scikit-learn >=1.0)
if hasattr(model, 'feature_names_in_'):
    print('feature_names_in_:', model.feature_names_in_)

# Print repr for small summary
print('\nModel repr (truncated):')
print(repr(model)[:1000])
