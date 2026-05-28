from _bootstrap import ensure_src_on_path


ensure_src_on_path()

from ml_m2.fruits import train_fruits_model


if __name__ == "__main__":
    result = train_fruits_model()
    print("Fruits unsupervised training complete")
    print(result["metrics"])
    print(f"Saved: {result['model_path']}")