FROM node:24-slim AS web
WORKDIR /ui
COPY package*.json ./
RUN npm ci
COPY docs/index.html docs/index.html
COPY index.html main.tsx style.css ./
RUN npm run build

FROM python:3.14-slim
WORKDIR /lab
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt prepare.py ./
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
RUN python prepare.py && rm cifar.tar.gz
COPY *.py *.json *.npz ./
COPY --from=web /ui/dist dist
EXPOSE 8765
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8765"]
