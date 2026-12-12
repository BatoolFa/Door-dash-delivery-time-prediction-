"""Save the explainer artifacts the app needs (run once from the repository root):

    python -m src.make_explainer_artifacts

Writes artifacts/explainer_artifacts.joblib: the mean and standard deviation of the 65 encoded
training columns (what LIME uses) and a 500-row imputed training sample (SHAP background).
Nothing is trained or tuned: the saved model is only loaded.
"""
import joblib

from src.data import prepare_data
from src.explain import EXPLAINER_ARTIFACTS, save_explainer_artifacts
from src.preprocessing import encode, load_spec

if __name__ == "__main__":
    X_train, _, _, _ = prepare_data()
    model = joblib.load("artifacts/final_model.joblib")
    art = save_explainer_artifacts(model, encode(X_train, load_spec()))
    print(f"saved {EXPLAINER_ARTIFACTS} ({art['n_training_rows']} training rows, "
          f"{len(art['columns'])} columns, background {len(art['shap_background'])} rows)")
