from _bootstrap import ensure_src_on_path


ensure_src_on_path()

from ml_m2.smoke import smoke_test_pokemon, smoke_test_sonar, validate_artifacts


if __name__ == "__main__":
    validate_artifacts()
    pokemon_prediction = smoke_test_pokemon()
    sonar_cluster = smoke_test_sonar()
    print(f"Pokemon OK -> predicted victory rate={pokemon_prediction}")
    print(f"Sonar OK -> cluster={sonar_cluster}")
    print("Smoke tests passed")
