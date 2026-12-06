
FROM python:3.12-slim

WORKDIR /app

# Copier et installer les dépendances
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copier le code et le modèle
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

# Créer un utilisateur non root
RUN useradd --create-home appuser
USER appuser

# Exposer le port de l'API
EXPOSE 8000

# Lancer FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
