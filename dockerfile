FROM python:3.11-slim

# Empêche python d'écrire des .pyc et force stdout immédiat (logs Docker)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Déps système minimales (souvent utiles pour matplotlib / fonts)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Installer dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code et les modèles
COPY streamlit_app.py .
COPY modelss ./models

# (optionnel) si tu veux embarquer un exemple de data
# COPY data_ana.csv .

EXPOSE 8501

# Lancer Streamlit
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
