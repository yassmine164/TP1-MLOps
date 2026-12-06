PYTHON ?= python
.PHONY: install lint test train mlflow-ui serve docker-build docker-run ci clean

install:
	$(PYTHON) -m pip install -r requirements.txt

lint:
	$(PYTHON) -m ruff check src api tests

test:
	$(PYTHON) -m pytest -q

train:
	$(PYTHON) -m src.train --model rf --n-estimators 200

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

serve:
	$(PYTHON) -m uvicorn api.main:app --reload --port 8000

docker-build:
	docker build -t breast-cancer-api:1.0 .

docker-run:
	docker run --rm -p 8000:8000 breast-cancer-api:1.0

# TODO (Exercice 5) : définir la cible `ci` qui enchaîne, dans cet ordre,
# la vérification du code (lint), l'entraînement (train) puis les tests (test).
ci: lint train test

clean:
	rm -rf __pycache__ .pytest_cache
