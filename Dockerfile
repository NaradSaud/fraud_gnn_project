# A recipe for a small Linux computer that contains Python and this project.
FROM python:3.13-slim

# XGBoost needs this system library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch without GPU support is much smaller.
# Use the same version number as in requirements.txt.
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

# Copy the package list first and the code last. Docker then installs the packages
# again only when requirements.txt changes, not after every change of the code.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY fraud_detection ./fraud_detection
COPY main.py ./

ENTRYPOINT ["python", "main.py"]
CMD ["all"]
