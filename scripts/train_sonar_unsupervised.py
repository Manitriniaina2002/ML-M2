from _bootstrap import ensure_src_on_path


ensure_src_on_path()

from ml_m2.sonar import train_sonar_model


if __name__ == "__main__":
    result = train_sonar_model()
    print("Sonar training complete")
    print(result["metrics"])
    print(f"Saved: {result['model_path']}")
