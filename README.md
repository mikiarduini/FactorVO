# FactorVO

Pipeline di **Visual Odometry monoculare** e **Visual-Inertial Odometry** basata su factor graph
(**GTSAM**), sviluppata a partire dalla baseline del corso ed estesa al dataset **EuRoC MAV**
(`V2_01_easy`, 2240 frame con distorsione).

| Livello | Estensione |
|---|---|
| Bare Minimum | EuRoC con correzione della distorsione, intera sequenza (2240 frame), triangolazione dinamica di nuovi punti 3D quando quelli disponibili per il PnP scendono sotto una soglia |
| Medium | Frontend con reti neurali: **SuperPoint + LightGlue** (su CPU) |
| Advanced | **Scala metrica con fattori IMU nel Bundle Adjustment** (preintegrazione, `CombinedImuFactor`, iSAM2) |

📄 **Report:** [`report/report.md`](report/report.md) (cosa è stato fatto, criticità, risultati e grafici).
Registro dettagliato delle modifiche: [`report/diario_modifiche.md`](report/diario_modifiche.md).

**Risultato principale** (intera sequenza, 36.4 m): con FAST+KLT e IMU nel BA l'ATE è **0.214 m (0.59 %)**,
con scala metrica stimata (errore di scala 0.2 %), contro 1.23 m della sola visione con la scala corretta a
posteriori.

---

## 1. Requisiti

- **Ubuntu Linux `x86_64`**: i wheel precompilati di `gtsam` su PyPI sono per `x86_64`. Sviluppato e testato su
  Ubuntu 26.04.
- **Python 3.10.** Sui sistemi con Python più recente l'ambiente viene creato con `uv` (vedi sotto), senza
  toccare il Python di sistema.
- Qualche GB di spazio libero per il dataset; connessione internet per scaricare dataset e pesi delle reti.
- **Nessuna GPU necessaria:** tutto gira su CPU.

Librerie di sistema richieste da OpenCV:

```bash
sudo apt update && sudo apt install -y libgl1 libglib2.0-0 curl unzip
```

---

## 2. Installazione

```bash
git clone https://github.com/mikiarduini/FactorVO FactorVO
cd FactorVO

# 1. uv, per creare un ambiente Python 3.10 isolato
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Ambiente virtuale nella cartella del progetto
uv venv .venv --python 3.10 --seed
source .venv/bin/activate
pip install --upgrade pip

# 3. PyTorch nella versione solo CPU (PRIMA di requirements.txt,
#    altrimenti pip installerebbe la versione CUDA, molto più pesante)
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

# 4. Tutte le altre dipendenze (versioni fissate, vedi sezione 7)
pip install -r requirements.txt
```

Verifica:

```bash
python -c "import gtsam, cv2, torch, lightglue, plotly, yaml; print('Ambiente OK', cv2.__version__, torch.__version__)"
```

---

## 3. Dataset

### EuRoC MAV `V2_01_easy` (necessario)

1. Scarica la sequenza **`V2_01_easy` in formato ASL** dalla pagina ufficiale del dataset, ospitata sulla
   ETH Research Collection: <https://doi.org/10.3929/ethz-b-000690084>
   (pagina descrittiva: <https://projects.asl.ethz.ch/datasets/euroc-mav/>).
2. Estrai l'archivio in modo da ottenere questa struttura:

```text
data/EuRoC/V2_01_easy/mav0/
├── cam0/                         # immagini (data/*.png, data.csv) e sensor.yaml
├── imu0/                         # data.csv (200 Hz) e sensor.yaml
└── state_groundtruth_estimate0/  # ground truth
```

Le altre cartelle (`cam1`, `leica0`, `pointcloud0`, …) non servono e possono essere cancellate.
Intrinseci, distorsione ed estrinseci camera–IMU vengono letti automaticamente da `sensor.yaml`: non serve
modificare il config.

### KITTI 04 (solo per riprodurre la baseline del docente, opzionale)

Le prime 25 immagini di `sequences/04/image_0` di KITTI Odometry vanno in `data/KITTI/04/image_0/*.png`.

---

## 4. Esecuzione

Sempre con l'ambiente attivo (`source .venv/bin/activate`), dalla cartella del progetto.

### 4.1 FAST+KLT + IMU — risultato principale (pochi minuti)

```bash
python main.py --config config/default.yaml
```

La pipeline completa: estrazione delle tracce FAST+KLT, inizializzazione, PnP e triangolazione dinamica,
selezione dei keyframe, analisi IMU e inizializzazione visivo-inerziale, BA visivo-inerziale incrementale,
valutazione. Risultati in `outputs/euroc_v201_full/`.

### 4.2 SuperPoint + LightGlue + IMU

```bash
python main.py --config config/euroc_superpoint.yaml
```

⚠️ **L'estrazione delle feature con le reti su CPU è lenta: circa 3 h 30 min** per l'intera sequenza
(~5.5 s per frame su 4 core). Per evitarla si può usare la cache già pronta (sezione 4.4). Al primo avvio i pesi di SuperPoint e LightGlue vengono scaricati
automaticamente (~50 MB, serve internet). Il risultato viene salvato in
`data/features_cache_euroc_v201_superpoint.npz`; le esecuzioni successive possono ripartire da lì (sotto).
Con una GPU NVIDIA si può impostare `frontend.device: "cuda"` nel config: molto più veloce, ma i risultati
possono differire leggermente da quelli del report, ottenuti su CPU.

### 4.3 Frontend e backend separati

Le tracce del frontend vengono salvate in una cache `.npz` in `data/`. Il backend può essere rieseguito senza
ripetere l'estrazione:

```bash
# solo estrazione delle tracce (salva la cache)
python main.py --config config/euroc_superpoint.yaml --mode extract

# solo geometria + BA + valutazione, partendo dalla cache
python main.py --config config/euroc_superpoint.yaml --mode optimize
```

Lo stesso vale per `config/default.yaml`.

### 4.4 Cache pronte (consigliato per SuperPoint)

Le cache con le tracce usate per i risultati del report sono allegate alla
[Release v1.0](https://github.com/mikiarduini/FactorVO/releases/tag/v1.0). Con quella di SuperPoint si evitano
le ~3 h 30 min di estrazione:

```bash
wget -P data/ https://github.com/mikiarduini/FactorVO/releases/download/v1.0/features_cache_euroc_v201_superpoint.npz
wget -P data/ https://github.com/mikiarduini/FactorVO/releases/download/v1.0/features_cache_euroc_v201_full.npz

python main.py --config config/euroc_superpoint.yaml --mode optimize   # SuperPoint + LightGlue + IMU
python main.py --config config/default.yaml --mode optimize            # FAST+KLT + IMU
```

`--mode optimize` legge le tracce dalla cache, ma serve comunque il dataset in `data/` (calibrazione,
timestamp, IMU e ground truth). In questa modalità le reti neurali non vengono caricate.

### 4.5 Opzioni utili

- `--no-show`: alla fine non apre il browser. La mappa 3D `map_3d.html` viene **salvata comunque**.
- `imu.use_in_ba: false` (nel config): BA solo visivo, con valutazione Sim(3) come nella pipeline monoculare.
- `imu.ba_mode: "batch"`: BA visivo-inerziale in un'unica ottimizzazione (prima versione, vedi report §6.3).

### 4.6 Baseline del docente (KITTI 04)

```bash
python main.py --config config/kitti_04.yaml
```

Produce l'output originale della baseline (`outputs/trajectory_2d.png`). Non c'è ground truth, quindi niente
metriche.

---

## 5. Output

Per ogni configurazione EuRoC, nella cartella `outputs/<nome>/`:

| File | Contenuto |
|---|---|
| `metrics.json` | ATE (RMSE, media, mediana, massimo, % del percorso), RPE su 1 s, scala Sim(3) di controllo; per la traiettoria iniziale e per quella ottimizzata |
| `trajectory_vs_gt.png` | traiettoria stimata e ground truth, vista dall'alto e laterale |
| `ate_per_frame.png` | errore di posizione per frame |
| `map.png` | ambiente ricostruito (punti 3D) e traiettoria, in metri |
| `map_3d.html` | **mappa 3D interattiva**: si apre con un browser, funziona offline |
| `map_points.ply` | nuvola di punti (apribile con MeshLab o Open3D) |
| `pnp_stats.png`, `geometry_stats.npz` | corrispondenze e inlier del PnP, eventi di triangolazione dinamica, dimensione della mappa |
| `trajectories_aligned.npz` | traiettorie allineate e ground truth (per analisi successive) |

Con l'IMU, "initial" è la traiettoria solo visiva portata in metri e "optimized" è il risultato del BA
visivo-inerziale.

Il terminale stampa anche righe di diagnostica: `[Geometry]`, `[IMU]`, `[VI-init]` (scala stimata), `[Timing]`.

---

## 6. Risultati attesi

Intera sequenza `V2_01_easy` (2240 frame), valutazione **SE(3)** (nessuna correzione di scala):

| Configurazione | ATE RMSE | RPE 1 s (trasl. / rot.) | Scala Sim(3) (ideale 1) |
|---|---|---|---|
| `config/default.yaml` (FAST+KLT + IMU) | **0.214 m** | 0.098 m / 2.36° | 1.002 |
| `config/euroc_superpoint.yaml` (SuperPoint + IMU) | 2.66 m | 1.024 m / 2.34° | 0.451 |

Con SuperPoint il BA visivo-inerziale diverge nell'ultimo tratto: è una criticità nota, analizzata nel report
(§7.3 e §8). Con il BA solo visivo (`imu.use_in_ba: false`, valutazione Sim(3)) si ottengono 1.23 m
(FAST+KLT) e 1.30 m (SuperPoint).

---

## 7. Riproducibilità

A parità di macchina e di versioni la pipeline è deterministica. **Versioni diverse di OpenCV o GTSAM
possono però cambiare leggermente i risultati** (RANSAC, ottimizzatori), e la pipeline amplifica piccole
differenze nelle tracce. I risultati del report sono stati ottenuti con:

| Pacchetto | Versione |
|---|---|
| Python | 3.10 |
| gtsam | 4.2 |
| opencv-python | 4.11.0.86 |
| numpy | 1.26.4 |
| torch / torchvision | 2.14.1+cpu / 0.29.2+cpu |
| lightglue | commit `5a650c4` di `cvg/LightGlue` |

Queste versioni sono fissate in `requirements.txt` e nel comando di installazione di PyTorch.

---

## 8. Struttura del progetto

```text
FactorVO/
├── config/
│   ├── default.yaml            # EuRoC V2_01_easy, FAST+KLT + IMU (risultato principale)
│   ├── euroc_superpoint.yaml   # EuRoC V2_01_easy, SuperPoint + LightGlue + IMU
│   └── kitti_04.yaml           # baseline originale del docente
├── data/                       # dataset e cache .npz (non versionati)
├── outputs/                    # risultati (non versionati)
├── report/
│   ├── report.md               # report finale
│   ├── diario_modifiche.md     # registro delle modifiche passo per passo
│   └── figures/                # grafici usati nel report
├── src/
│   ├── dataset.py              # loader KITTI/EuRoC, calibrazione, distorsione, ground truth, IMU
│   ├── frontend.py             # FAST + KLT, cache delle tracce
│   ├── frontend_superpoint.py  # SuperPoint + LightGlue
│   ├── geometry.py             # inizializzazione, PnP, triangolazione dinamica
│   ├── keyframes.py            # selezione dei keyframe
│   ├── backend_gtsam.py        # BA visivo (GTSAM)
│   ├── imu.py                  # fase statica, preintegrazione, inizializzazione visivo-inerziale
│   ├── backend_vi.py           # BA visivo-inerziale (GTSAM, iSAM2)
│   ├── metrics.py              # ATE/RPE, grafici, mappa 3D
│   └── evaluation.py           # output della baseline, statistiche PnP
├── main.py                     # entry point
└── requirements.txt
```

---

## 9. Licenze e crediti

- **EuRoC MAV:** M. Burri et al., *The EuRoC micro aerial vehicle datasets*, IJRR 2016.
- **LightGlue** (`cvg/LightGlue`): codice con licenza Apache-2.0.
- **SuperPoint:** i pesi preaddestrati (Magic Leap) sono rilasciati **solo per uso non commerciale**.
- **GTSAM:** licenza BSD.
