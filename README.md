# Golómetro — Sistema completo con datos reales

## ¿Qué incluye este paquete?

| Archivo | Descripción |
|---------|-------------|
| `scripts/build_golometro.py` | Script principal que descarga datos, entrena modelos y genera el HTML |
| `scripts/requirements.txt` | Dependencias Python |
| `scripts/golometro_template.html` | Plantilla HTML (no abrir directo, es la base del build) |
| `output/golometro.html` | **HTML final generado** — este es el que publicás |

---

## Cómo usarlo (primera vez)

### 1. Instalar dependencias

```bash
pip install -r scripts/requirements.txt
```

> Tiempo estimado: 2–3 minutos

### 2. Correr el build

```bash
python scripts/build_golometro.py
```

> **Tiempo estimado: 15–40 minutos** la primera vez.  
> El paso más lento es el entrenamiento MCMC (PyMC) para cada liga.  
> Una vez terminado, `output/golometro.html` estará listo para publicar.

### 3. Abrir la página

```bash
# Opción A — abrir directamente en el navegador
open output/golometro.html   # macOS
xdg-open output/golometro.html   # Linux

# Opción B — servir localmente (recomendado)
cd output && python -m http.server 8080
# Luego abrir http://localhost:8080/golometro.html
```

---

## Ligas incluidas

### Selecciones nacionales
- ~8.100 partidos desde 2018 (repo: `martj42/international_results`)
- 230+ selecciones con suficiente historial

### Clubes (15 ligas)

| Liga | País | Fuente |
|------|------|--------|
| Premier League | Inglaterra | football-data.co.uk |
| La Liga | España | football-data.co.uk |
| Bundesliga | Alemania | football-data.co.uk |
| Serie A | Italia | football-data.co.uk |
| Ligue 1 | Francia | football-data.co.uk |
| Eredivisie | Países Bajos | football-data.co.uk |
| Primeira Liga | Portugal | football-data.co.uk |
| Brasileirão | Brasil | football-data.co.uk |
| Liga Argentina | Argentina | football-data.co.uk |
| Liga BetPlay | Colombia | openfootball |
| Primera División | Chile | openfootball |
| Liga 1 | Perú | openfootball |
| LigaPro | Ecuador | openfootball |
| Liga MX | México | football-data.co.uk |
| MLS | EE.UU. | football-data.co.uk |

---

## Cómo actualizar los datos

Simplemente volvé a correr:

```bash
python scripts/build_golometro.py
```

El script siempre descarga la versión más reciente de GitHub.

---

## Pipeline técnico (lo que hace el script)

```
GitHub CSV
    ↓
Limpieza + filtrado desde 2016
    ↓
Dixon-Coles (pesos temporales con decay exponencial)
    → Estima fuerza ofensiva y defensiva de cada equipo
    ↓
MCMC Bayesiano (PyMC)  +  XGBoost
    → Predicen goles esperados (λ_local, λ_visitante)
    ↓
Distribución de Poisson
    → P(Marcador = i-j) para todo i,j ∈ {0,...,18}
    ↓
Backtest sobre partidos 2025 (nunca vistos durante entrenamiento)
    ↓
HTML generado con todos los datos embebidos
```

---

## Notas importantes

- **Esto es educativo.** No es una recomendación de apuestas.
- El HTML generado es **autocontenido** — no necesita backend ni internet para funcionar.
- Si una liga no tiene datos suficientes en las fuentes, el script la omite y lo indica en consola.
- Las ligas sudamericanas usan el dataset de openfootball JSON, que puede tener menos temporadas históricas.

---

## Requisitos del sistema

- Python 3.10+
- ~2 GB de RAM (para PyMC MCMC)
- Conexión a internet (para descargar los CSVs)
- Tiempo: 15–40 minutos en la primera ejecución
# GOLOMETRO-PRUEBA1
