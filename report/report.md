# FactorVO — Odometria visiva e visivo-inerziale con factor graph su EuRoC MAV

**Report del progetto.** Il punto di partenza è la baseline del docente: odometria visiva monoculare con
Bundle Adjustment in GTSAM su KITTI 04. Il report descrive le estensioni realizzate, le criticità
incontrate e come sono state risolte, e i risultati ottenuti. Il registro dettagliato di ogni modifica,
passo per passo, è in [`diario_modifiche.md`](diario_modifiche.md). Le istruzioni per eseguire il
progetto sono nel [`README`](../README.md).

Tutti i grafici sono generati dalla pipeline (cartella `outputs/`) e copiati in `report/figures/`.

---

## Indice

1. [Obiettivi e sintesi dei risultati](#1-obiettivi-e-sintesi-dei-risultati)
2. [Baseline di partenza](#2-baseline-di-partenza)
3. [Dataset e notazione](#3-dataset-e-notazione)
4. [Bare Minimum: sequenza lunga con distorsione e triangolazione dinamica](#4-bare-minimum-sequenza-lunga-con-distorsione-e-triangolazione-dinamica)
5. [Medium: feature extraction con reti neurali (SuperPoint + LightGlue)](#5-medium-feature-extraction-con-reti-neurali-superpoint--lightglue)
6. [Advanced: scala metrica con fattori IMU nel BA](#6-advanced-scala-metrica-con-fattori-imu-nel-ba)
7. [Risultati](#7-risultati)
8. [Discussione: perché FAST+KLT funziona meglio di SuperPoint+LightGlue con l'IMU](#8-discussione-perché-fastklt-funziona-meglio-di-superpointlightglue-con-limu)
9. [Riproducibilità](#9-riproducibilità)
10. [Limiti e sviluppi futuri](#10-limiti-e-sviluppi-futuri)
11. [Struttura del codice](#11-struttura-del-codice)
12. [Riferimenti](#12-riferimenti)

---

## 1. Obiettivi e sintesi dei risultati

| Livello | Requisito | Cosa è stato fatto |
|---|---|---|
| **Bare Minimum** | Dataset con distorsione, almeno 1000 frame | EuRoC MAV `V2_01_easy`, camera `cam0` con distorsione radiale-tangenziale, **2240 frame** (intera sequenza con ground truth) |
| | Triangolazione dinamica quando i punti per il PnP scendono sotto una soglia | Nuovi punti triangolati dalla prima osservazione della traccia quando i punti della mappa visibili scendono sotto 150, con culling dei punti outlier |
| **Medium** | Reti neurali per feature extraction / optical flow | Frontend **SuperPoint + LightGlue** (CPU), con associazione a frame di riferimento per ottenere tracce lunghe |
| **Advanced** | Scala metrica con fattori GTSAM aggiuntivi | **IMU nel Bundle Adjustment**: preintegrazione, inizializzazione visivo-inerziale e `CombinedImuFactor`, risolto in modo incrementale con iSAM2 |
| **Riproducibilità** | Codice su GitHub, README, report | README con installazione ed esecuzione, due configurazioni pronte, versioni delle librerie fissate |

**Risultato principale** (intera sequenza, 36.4 m di percorso):

| Configurazione | Valutazione | ATE RMSE |
|---|---|---|
| FAST+KLT, BA solo visivo | Sim(3) (scala corretta a posteriori) | 1.23 m (3.39 %) |
| **FAST+KLT, BA visivo-inerziale** | **SE(3) (scala metrica stimata)** | **0.214 m (0.59 %)**, scala 1.002 |
| SuperPoint+LightGlue, BA solo visivo | Sim(3) | 1.30 m (3.58 %) |
| SuperPoint+LightGlue, BA visivo-inerziale | SE(3) | 2.66 m (diverge nell'ultimo tratto) |

Con l'IMU nel BA la pipeline FAST+KLT recupera la scala metrica (errore di scala 0.2 %) e riduce l'errore di
traiettoria di circa 6 volte rispetto alla sola visione, pur essendo valutata in modo più severo (senza
correzione della scala).

---

## 2. Baseline di partenza

La baseline fornita dal docente:

- **dataset:** KITTI 04, camera `image_0`, 25 frame, immagini già rettificate (nessuna distorsione);
- **frontend:** corner FAST e tracking KLT; nuovi corner cercati quando le tracce scendono sotto `min_features`;
- **inizializzazione:** matrice essenziale tra i frame 0 e 1, triangolazione, poi PnP su ogni frame usando
  solo i punti triangolati all'inizio;
- **backend:** BA completo in GTSAM (`GenericProjectionFactorCal3_S2`, perdita robusta di Cauchy, prior sulla
  prima camera, Levenberg–Marquardt);
- **output:** grafico 2D della traiettoria, senza confronto con un ground truth.

![Baseline su KITTI 04](figures/baseline_kitti04_trajectory_2d.png)

*Figura 1 – Output della baseline su KITTI 04 (25 frame): pose iniziali (rosso), pose ottimizzate (blu) e
punti 3D (verde), nel sistema della prima camera e in unità arbitrarie.*

Il limite principale: la mappa non cresce mai. Dopo poche decine di frame i punti iniziali escono dalla vista
e il PnP fallisce. La configurazione originale è conservata in `config/kitti_04.yaml`.

---

## 3. Dataset e notazione

### EuRoC MAV `V2_01_easy`

Sequenza registrata da un drone in una stanza con sistema Vicon (formato ASL). Motivi della scelta:

- **2280 immagini** a 20 Hz (752×480), di cui **2240 con ground truth**: requisito dei 1000 frame soddisfatto con
  la sequenza intera;
- **distorsione marcata** (modello radiale-tangenziale, k1 ≈ −0.28): richiesta esplicita del progetto;
- **IMU a 200 Hz** sincronizzata con la camera, necessaria per il livello Advanced;
- **ground truth 6-DoF**, che permette metriche quantitative;
- sequenza "easy" (moto lento, buona illuminazione), adatta a sviluppare la pipeline. Il tratto finale
  (atterraggio, con rotazioni brusche e motion blur) resta comunque difficile.

Si usano solo `cam0`, `imu0` e `state_groundtruth_estimate0`.

### Notazione

`T_A_B` è la trasformazione rigida che porta un punto dal sistema B al sistema A: `p_A = T_A_B · p_B`.
Equivale alla posa di B espressa in A. Sistemi usati: **W** mondo, **C** camera, **B** body (IMU),
**G** mondo metrico allineato alla gravità.

| Dove | Grandezza | Notazione |
|---|---|---|
| OpenCV (`recoverPose`, `solvePnP`) | rotazione e traslazione mondo → camera | `T_C_W` |
| GTSAM (pose delle camere) | posa della camera nel mondo | `T_W_C` |
| EuRoC `sensor.yaml` (`T_BS`) | camera → body | `T_B_C` |
| EuRoC ground truth | posa del body nel mondo | `T_W_B` |

Il ground truth EuRoC descrive la posa dell'IMU, non della camera. Per confrontarlo con la stima si usa
`T_W_C = T_W_B · T_B_C`; senza questa conversione ci sarebbero un offset di circa 7 cm e una rotazione di
circa 89° tra i due sistemi.

---

## 4. Bare Minimum: sequenza lunga con distorsione e triangolazione dinamica

### 4.1 Loader EuRoC e correzione della distorsione (`src/dataset.py`)

- Lettura di intrinseci, coefficienti di distorsione ed estrinseci camera–IMU direttamente da `sensor.yaml`,
  invece di copiarli a mano nel config.
- Associazione del ground truth a ogni immagine tramite timestamp; i frame senza ground truth all'inizio e
  alla fine vengono scartati (2240 frame restanti).
- Correzione della distorsione con mappe calcolate **una sola volta** (`initUndistortRectifyMap` + `remap`)
  invece di `cv2.undistort` a ogni frame: stesso risultato, meno tempo su migliaia di immagini.
- Maschera dei pixel validi dopo la correzione: esclude una fascia di bordo in cui la rettifica crea
  falsi corner.

### 4.2 Criticità: corner duplicati nel frontend FAST+KLT (`src/frontend.py`)

Con i parametri della baseline (soglia FAST 25, `min_features` 2000) FAST trovava solo ~194 corner per
immagine, perché le immagini interne hanno meno contrasto di KITTI. Poiché 194 < 2000, la baseline rilevava di
nuovo **a ogni frame** su tutta l'immagine, ritrovando gli stessi corner con **ID nuovi**: dopo 10 frame
2111 punti su 2132 avevano un duplicato a meno di 1 px. Lo stesso punto veniva quindi contato più volte
nel PnP e nel BA.

**Soluzione:**
- nuovi corner cercati solo a più di 10 px dai punti già tracciati (maschera di rilevamento);
- soglia FAST 25 → 10 (~540 corner per immagine), `min_features` 400 e `max_features` 800;
- **controllo forward-backward** di KLT: una traccia viene scartata se, ritracciata all'indietro, non torna
  entro 1 px dal punto di partenza;
- scarto delle tracce che finiscono nella fascia di bordo.

### 4.3 Criticità: il drone è fermo all'inizio (`src/geometry.py`)

Nei primi ~65 frame (≈ 3 s) il drone è fermo. La baseline inizializza con la matrice essenziale tra i frame
0 e 1: **senza traslazione la geometria epipolare è degenere**, la traslazione stimata è solo rumore e la
triangolazione produce punti senza senso. Su KITTI il problema non si vedeva perché l'auto è già in moto.

**Soluzione:** il secondo frame di inizializzazione viene scelto automaticamente, usando solo le immagini e
non il ground truth. Si prende il primo frame j che soddisfa tre condizioni:

1. flusso ottico mediano rispetto al frame 0 > 15 px;
2. almeno 100 punti triangolati validi;
3. angolo di triangolazione mediano > 1°, che esclude le rotazioni pure.

Risultato con FAST+KLT: coppia (0, 89), 102 punti, angolo mediano 3.6°.

### 4.4 Triangolazione dinamica e culling dei punti (`src/geometry.py`)

La mappa diventa un insieme di punti che cresce nel tempo. Dopo aver registrato il frame k si contano i
punti della mappa visibili nel frame k+1. Se sono **meno di 150** (`retriangulation_threshold`), si
triangolano subito nuovi punti, prima che il PnP del frame successivo resti senza corrispondenze:

- per ogni traccia non ancora in mappa si usa la sua **prima osservazione** registrata come seconda vista:
  con KLT la traccia è continua, quindi la prima osservazione dà la base più ampia;
- i nuovi punti devono essere davanti a entrambe le camere, avere un errore di riproiezione < 2 px e un
  angolo tra i raggi ≥ 2°.

**Criticità: la soglia sui candidati non bastava.** Nella prima versione i punti visibili restavano sopra
200, ma gli **inlier** del PnP crollavano da ~250 a ~60: molti punti erano stati triangolati con un angolo
piccolo e una profondità imprecisa. La triangolazione non scattava perché i punti "c'erano".
**Soluzione:** *culling*. Un punto scartato come outlier dal PnP RANSAC viene rimosso dalla mappa e, se la
sua traccia è ancora viva, potrà essere triangolato di nuovo con una base più ampia. Così la soglia conta
solo punti affidabili.

![Statistiche PnP FAST+KLT](figures/fastklt_pnp_stats.png)

*Figura 2 – FAST+KLT, intera sequenza. In alto: punti della mappa visibili (candidati PnP, blu) e inlier del
PnP RANSAC (arancione); i punti rossi indicano i frame in cui è scattata la nuova triangolazione. In basso:
dimensione della mappa. La triangolazione dinamica tiene gli inlier attorno a 150 per quasi tutta la
sequenza (707 eventi, 7387 punti finali, mediana 166 inlier). I cali attorno ai frame ~1000–1100 e ~1370
corrispondono a moti più rapidi, ma la pipeline non perde mai il tracking.*

### 4.5 Recupero con modello a velocità costante

Se in un frame il PnP non ha abbastanza corrispondenze, invece di fermare la pipeline la posa viene prevista
supponendo lo stesso moto del frame precedente: `T_Ck_W = ΔT · T_Ck-1_W`, con `ΔT = T_Ck-1_W · (T_Ck-2_W)⁻¹`.
A 20 Hz tra due frame passano 50 ms, in cui il moto cambia poco. Con la posa prevista la triangolazione
dinamica ricrea punti e i frame successivi tornano al PnP; il BA corregge poi anche le pose previste. Con
FAST+KLT non è mai servito (0 frame); con SuperPoint ha fatto da ponte per 12 frame nell'atterraggio (§5).

### 4.6 Criticità: tempo del Bundle Adjustment → keyframe (`src/keyframes.py`, `src/backend_gtsam.py`)

Sulla sequenza intera il BA della baseline ottimizzava tutte le 2240 pose: **~15.5 minuti** di BA,
~20 minuti in totale. A 20 Hz frame consecutivi sono quasi identici, quindi il problema cresce senza
aggiungere informazione.

**Soluzione:** BA solo sui **keyframe**. Il frame k diventa keyframe se, rispetto all'ultimo keyframe:
il flusso ottico mediano supera 25 px, oppure sopravvive meno del 70 % delle tracce, oppure sono passati
10 frame. Le pose degli altri frame vengono recuperate dopo il BA con PnP RANSAC e raffinamento
Levenberg–Marquardt sui punti ottimizzati. Inoltre le osservazioni vengono raccolte con un solo passaggio
sulle tracce, invece di scorrere tutti i frame per ogni punto.

| | BA su tutti i frame | BA sui keyframe |
|---|---|---|
| Pose nel BA | 2240 | 463 |
| Fattori di proiezione | centinaia di migliaia | 79 428 |
| Tempo totale | ~20 min | **3.7 min** |

### 4.7 Metriche e mappa dell'ambiente (`src/metrics.py`)

La baseline giudicava la traiettoria solo a occhio. Sono state aggiunte:

- **ATE** (Absolute Trajectory Error): errore di posizione per frame dopo l'allineamento al ground truth
  (Umeyama). In monoculare l'allineamento è una **similitudine Sim(3)** (rotazione, traslazione e scala),
  perché la scala non è osservabile; con l'IMU è **rigido SE(3)**, quindi un errore di scala conta come errore;
- **RPE** (Relative Pose Error) su 20 frame (1 s): misura la deriva locale;
- traiettoria **iniziale** (dopo PnP) e **ottimizzata** (dopo BA) valutate separatamente, per misurare il
  contributo del BA;
- output: `metrics.json`, `trajectory_vs_gt.png`, `ate_per_frame.png`, `pnp_stats.png`;
- **mappa dell'ambiente ricostruito**: punti trasformati con lo stesso allineamento della traiettoria
  (`map.png`, `map_points.ply`) e visualizzazione 3D interattiva nel browser (`map_3d.html`).

**Risultato della pipeline solo visiva con FAST+KLT** (intera sequenza, Sim(3)): ATE 1.66 m dopo il PnP e
**1.23 m (3.39 %) dopo il BA** (−26 %). L'errore dominante è la **deriva di scala** tipica del monoculare:
la scala della ricostruzione cambia lungo la traiettoria, e un'unica similitudine non può correggerla.

---

## 5. Medium: feature extraction con reti neurali (SuperPoint + LightGlue)

### 5.1 Come funziona rispetto a FAST+KLT

| | FAST+KLT | SuperPoint+LightGlue |
|---|---|---|
| Rilevamento | corner FAST (test di intensità su un cerchio di 16 pixel) | rete convoluzionale che assegna a ogni pixel un punteggio di "keypoint" |
| Descrizione | nessuna: si usa la patch di pixel | descrittore appreso a 256 dimensioni, robusto a luce e punto di vista |
| Associazione | **tracking**: KLT cerca la stessa patch nel frame successivo | **matching**: LightGlue (transformer con attenzione) abbina due insiemi di keypoint |
| Precisione | sub-pixel | al pixel intero |
| Costo | millisecondi per frame | ~5.5 s per frame su CPU |

Implementazione ufficiale `cvg/LightGlue` (commit fissato). Il frontend è in `src/frontend_superpoint.py`,
ha la stessa interfaccia e lo stesso formato di cache di FAST+KLT: geometria, keyframe e backend non
cambiano. Ogni insieme di corrispondenze passa un controllo geometrico (RANSAC sulla matrice fondamentale,
1 px). La rete gira **su CPU**, per riproducibilità: non tutti hanno una GPU NVIDIA, e GPU e CPU non danno
risultati identici. L'estrazione sull'intera sequenza richiede **3 h 24 min** (VM con 4 core), poi il
risultato viene riusato dalla cache.

### 5.2 Criticità: tracce cortissime

Nella prima versione ogni frame veniva abbinato solo al precedente. KLT **insegue** la stessa patch finché
è visibile; SuperPoint invece **ri-rileva** i keypoint in ogni frame, e basta un frame in cui un punto non
viene ritrovato per spezzare la traccia. A drone fermo le tracce si consumavano senza movimento e
l'inizializzazione falliva.

**Soluzione: frame di riferimento (ancora).** Ogni frame viene abbinato (1) a un frame di riferimento A, i cui
ID restano validi finché la vista non cambia troppo, così un punto mancato in qualche frame viene ricollegato
al suo ID originale; (2) al frame precedente, per i keypoint nati dopo A. L'ancora si sposta quando meno del
30 % dei suoi keypoint viene ritrovato.

### 5.3 Criticità: la pipeline si fermava al frame 2149

Durante l'atterraggio i punti della mappa visibili crollavano in pochi frame (24 → 7 → 3) e il PnP restava
senza corrispondenze, fermando la pipeline 91 frame prima della fine. Da qui l'introduzione del recupero a
velocità costante (§4.5): 12 frame previsti (2149–2160), poi il PnP riprende con 70–100 inlier fino alla fine.

### 5.4 Criticità: quasi ogni frame diventava keyframe

Il criterio "sopravvive meno del 70 % delle tracce" presuppone tracce lunghe. Con SuperPoint molti keypoint
vivono 1–2 frame, la frazione crolla subito e **2139 frame su 2240** diventavano keyframe (474 659 fattori
nel BA invece di ~80 000). **Soluzione:** nuovo parametro `kf_min_track_length`, che conta solo le tracce
lunghe almeno N frame. Vale 1 per FAST+KLT (comportamento originale invariato) e 10 per SuperPoint.
Risultato: 515 keyframe, BA ~4.6 volte più veloce e convergente, con la stessa precisione.

### 5.5 Risultati solo visivi: FAST+KLT e SuperPoint a confronto

| | ATE dopo BA (Sim(3)) | RPE 1 s (trasl. / rot.) | Punti in mappa | Keyframe |
|---|---|---|---|---|
| FAST+KLT | 1.23 m (3.39 %) | 0.111 m / 2.23° | 7 387 | 463 |
| SuperPoint+LightGlue | 1.30 m (3.58 %) | 0.176 m / 2.22° | 16 278 | 515 |

![Statistiche PnP SuperPoint](figures/superpoint_pnp_stats.png)

*Figura 3 – SuperPoint+LightGlue: stesse grandezze della Figura 2. La mappa è più del doppio più densa
(16 278 punti) e il tratto ~1370, critico con FAST+KLT, viene superato bene. Il crollo a zero attorno al
frame 2150 è il tratto coperto dal modello a velocità costante.*

SuperPoint rende il tracking più robusto e la mappa più densa, ma l'errore di traiettoria è
praticamente uguale: il limite è la deriva di scala del monoculare, non il frontend. L'RPE in traslazione è
peggiore con SuperPoint, coerente con la localizzazione dei keypoint al pixel intero.

---

## 6. Advanced: scala metrica con fattori IMU nel BA

L'IMU entra **solo nel Bundle Adjustment**, come visto a lezione: il tracking (PnP e triangolazione) resta
solo visivo. Il lavoro è diviso in tre parti.

### 6.1 Analisi della fase statica (`src/imu.py`)

L'IMU misura la velocità angolare (giroscopio) e la **forza specifica** (accelerometro, cioè l'accelerazione
meno la gravità), ciascuna con un bias che varia lentamente. Nei primi secondi il drone è fermo, quindi:

- la media del giroscopio è il suo **bias**;
- la media dell'accelerometro indica la **direzione della gravità** nel sistema dell'IMU.

La fase statica (2.0 s) viene trovata automaticamente dalla varianza dell'accelerometro, senza ground truth.

| | Stima dalla fase statica | Ground truth EuRoC |
|---|---|---|
| Bias giroscopio [rad/s] | (−0.0023, 0.0231, 0.0833) | (−0.0023, 0.0249, 0.0817) |
| Modulo medio accelerometro | 9.786 m/s² | 9.81 m/s² |

Il bias del giroscopio coincide con il ground truth entro 0.002 rad/s.

**Criticità: rumore molto più alto del catalogo.** Da fermo il rumore misurato è 5–13 volte quello di
`sensor.yaml` (giroscopio 0.013–0.024 rad/s contro 0.0024; accelerometro 0.16–0.38 m/s² contro 0.028), a
causa delle **vibrazioni dei motori**. Con i valori di catalogo il BA darebbe troppa fiducia all'IMU, quindi
il rumore bianco nei fattori IMU è moltiplicato per 10 (`noise_inflation`).

### 6.2 Inizializzazione visivo-inerziale

La traiettoria visiva ha scala arbitraria e un mondo che non sa dov'è il basso. Prima del BA servono una
stima della scala `s` e delle velocità dei keyframe.

Le misure IMU tra due keyframe vengono riassunte con la **preintegrazione** (Forster et al.): variazioni di
rotazione, velocità e posizione nel sistema del body, indipendenti dallo stato iniziale. Tra due keyframe
consecutivi vale:

```
p_j = p_i + v_i Δt + ½ g Δt² + R_WB_i Δp_ij
v_j = v_i + g Δt + R_WB_i Δv_ij
```

con `p_k = s · c_k + R_WC_k · t_CB`, dove `c_k` è il centro della camera stimato dalla visione. Scala e
velocità compaiono linearmente: un solo problema ai minimi quadrati, come in VINS-Mono e ORB-SLAM3. Si usano
solo i primi 10 s di moto, perché il problema assume una scala unica e la traiettoria visiva deriva.

| Frontend | Scala stimata con l'IMU | Scala di riferimento (ground truth, stessi frame) | Errore |
|---|---|---|---|
| FAST+KLT | 0.3024 | 0.3000 | **+0.8 %** |
| SuperPoint+LightGlue | 0.1561 | — | **+9.0 %** |

Come controllo, lasciando libera anche la gravità il sistema la ritrova con modulo 9.75 m/s² e a 0.2° dalla
direzione della fase statica: visione e IMU sono coerenti.

### 6.3 Bundle Adjustment visivo-inerziale (`src/backend_vi.py`)

Pose e punti vengono prima portati nel mondo **G metrico e allineato alla gravità**. Per ogni keyframe k il
grafo contiene:

- `X(k)`: posa del **body** `T_G_B`; `V(k)`: velocità; `B(k)`: bias di accelerometro e giroscopio;
- **fattori di proiezione** (come nel BA visivo), con `body_P_sensor = T_B_C`, così camera e IMU sono legati
  rigidamente;
- **`CombinedImuFactor`** tra keyframe consecutivi, che vincola rotazione, velocità e posizione relative **in
  metri** e lascia variare lentamente i bias;
- **prior** sul primo keyframe: posa, velocità nulla e bias dalla fase statica.

Il prior sulla prima camera del BA visivo non serve più: la scala è fissata dall'accelerometro.

**Criticità: il BA batch non correggeva la scala.** La prima versione ottimizzava tutto il grafo in un'unica
esecuzione di Levenberg–Marquardt, partendo dalla traiettoria visiva scalata:

| | FAST+KLT | SuperPoint+LightGlue |
|---|---|---|
| ATE dopo VI-BA batch (SE(3)) | 2.06 m | 1.30 m |
| Scala Sim(3) del risultato (ideale 1) | **0.543** | **1.158** |
| Bias accelerometro stimato (asse y) | **−0.657 m/s²** (ground truth 0.121) | 0.062 m/s² |

Le cause:

1. **valore iniziale troppo lontano.** La traiettoria visiva deriva sia in scala (fino a un fattore ~2) sia
   in **rotazione** (decine di gradi nella seconda metà). LM è un metodo locale e si ferma in un minimo
   sbagliato;
2. **il bias "assorbe" l'errore.** Con il random walk dei bias moltiplicato per 10, l'ottimizzatore usava il
   bias dell'accelerometro (−0.66 m/s²) per spiegare la differenza di scala invece di correggerla.

Tentativi scartati: una scala unica per tutta la traiettoria; una scala stimata a tratti di 10 s (presuppone
rotazioni visive corrette, che oltre metà sequenza non lo sono).

**Soluzione: BA incrementale con iSAM2**, lo schema standard dell'odometria visivo-inerziale:

1. i keyframe della finestra di inizializzazione, dove scala e gravità sono affidabili, vengono ottimizzati in
   batch;
2. ogni keyframe successivo viene aggiunto **uno alla volta**, con posa e velocità iniziali **previste
   dall'IMU** (`pim.predict`) a partire dallo stato già ottimizzato del keyframe precedente. Della traiettoria
   visiva si usano solo le tracce 2D, non le pose che hanno deriva;
3. i nuovi punti vengono triangolati dalle **pose metriche correnti** e accettati solo con errore di
   riproiezione < 3 px e parallasse ≥ 1°;
4. **iSAM2** aggiorna la soluzione risolvendo solo la parte del grafo toccata dai nuovi fattori.

Accorgimenti:

- **random walk dei bias non più gonfiato** (`bias_rw_inflation` 10 → 1): il rumore bianco resta ×10 (le
  vibrazioni sono reali), ma i bias veri cambiano lentamente;
- **prior debolissimo su ogni punto** (σ = 5 m). iSAM2 non ha lo smorzamento di LM e si fermava con
  `IndeterminateSystemException` sui punti con profondità poco vincolata; il prior non cambia la soluzione
  ma rende il sistema sempre risolvibile.

**Criticità di compatibilità:** con GTSAM 4.2 il metodo `ISAM2.calculateEstimateConstantBias` non esiste.
Il codice usa `calculateEstimate()` come alternativa, così funziona con entrambe le versioni.

---

## 7. Risultati

Tutti i numeri sono sull'intera sequenza `V2_01_easy` (2240 frame, 36.4 m). Con l'IMU la valutazione è
**SE(3)**: nessuna correzione di scala a posteriori. La "scala Sim(3)" è la scala che sceglierebbe un
allineamento con similitudine, riportata solo come controllo (valore ideale 1).

Nelle tabelle e nei grafici dei run con l'IMU, **"initial"** è la traiettoria **solo visiva** portata in metri
con la scala dell'inizializzazione, mentre **"optimized"** è il risultato del BA visivo-inerziale. Il confronto
mostra quindi direttamente il guadagno dell'IMU.

### 7.1 Tabella riassuntiva

| | FAST+KLT initial | **FAST+KLT VI-BA** | SuperPoint initial | SuperPoint VI-BA |
|---|---|---|---|---|
| ATE RMSE | 2.44 m (6.70 %) | **0.214 m (0.59 %)** | 1.40 m (3.84 %) | 2.66 m (7.32 %) |
| ATE mediana | 1.48 m | **0.110 m** | 0.99 m | 1.75 m |
| ATE massimo | 5.04 m | **1.09 m** | 3.24 m | 22.6 m |
| RPE 1 s, traslazione | 0.270 m | **0.098 m** | 0.207 m | 1.024 m |
| RPE 1 s, rotazione | 2.64° | **2.36°** | 3.83° | 2.34° |
| Scala Sim(3) (ideale 1) | 0.477 | **1.002** | 1.082 | 0.451 |

ATE RMSE per tratto [m] (stesso allineamento dell'intera sequenza):

| Frame | 0–900 | 900–1350 | 1350–1700 | 1700–2140 | 2140–2240 (atterraggio) |
|---|---|---|---|---|---|
| FAST+KLT VI-BA | 0.18 | 0.08 | 0.11 | 0.18 | 0.71 |
| SuperPoint VI-BA | 1.80 | 0.93 | 1.66 | 2.96 | 8.82 |

Escludendo l'atterraggio (frame 0–2140), l'ATE di FAST+KLT con IMU è **0.156 m**.

### 7.2 FAST+KLT con IMU

![Traiettoria FAST+KLT con IMU](figures/fastklt_vi_trajectory_vs_gt.png)

*Figura 4 – FAST+KLT, vista dall'alto e laterale, allineamento SE(3). Nero: ground truth; arancione:
traiettoria solo visiva in metri; blu: BA visivo-inerziale (punti = keyframe).*

La traiettoria solo visiva (arancione) mostra entrambe le derive: è fuori scala (il grande anello è più largo
del reale) e ruota progressivamente, anche in verticale (vista laterale, fino a 5 m sopra e 3 m sotto il
percorso reale). Il BA visivo-inerziale (blu) segue il ground truth per quasi tutto il percorso, anche in
quota: l'IMU fissa la scala e rende osservabili rollio e beccheggio, attraverso la gravità. L'unico tratto
che si stacca è l'atterraggio finale, a sinistra nella vista dall'alto.

![ATE per frame FAST+KLT con IMU](figures/fastklt_vi_ate_per_frame.png)

*Figura 5 – Errore di posizione per frame (FAST+KLT). La stima solo visiva arriva a 5 m; con l'IMU l'errore
resta tra 0.03 e 0.3 m fino al frame ~2170 e sale a ~1 m solo durante l'atterraggio.*

![Mappa FAST+KLT](figures/fastklt_vi_map.png)

*Figura 6 – Ambiente ricostruito (FAST+KLT con IMU): punti della mappa in metri, nel sistema del ground
truth. Si riconoscono le pareti della stanza Vicon (allineamenti di punti attorno a x ≈ −5 m, x ≈ 3 m e
y ≈ 4 m) e, nella vista laterale, il pavimento a z ≈ 0 e la parete verticale a destra. La versione
interattiva è `outputs/euroc_v201_full/map_3d.html`.*

### 7.3 SuperPoint+LightGlue con IMU

![Traiettoria SuperPoint con IMU](figures/superpoint_vi_trajectory_vs_gt.png)

*Figura 7 – SuperPoint+LightGlue, stesse grandezze della Figura 4. La traiettoria ottimizzata (blu) è più
grande del reale (scala Sim(3) 0.45, cioè circa 2.2 volte troppo grande) e alla fine diverge: gli ultimi
keyframe sono distanti metri l'uno dall'altro.*

![ATE per frame SuperPoint con IMU](figures/superpoint_vi_ate_per_frame.png)

*Figura 8 – Errore per frame (SuperPoint). Il risultato del BA visivo-inerziale è peggiore della stima solo
visiva per quasi tutta la sequenza; supera 3 m dal frame 1856 e 5 m dal frame 2196, fino a 22.6 m alla fine.*

**Criticità non risolta: divergenza del BA visivo-inerziale con SuperPoint.** La stima solo visiva di
SuperPoint ha meno deriva di scala di quella di FAST+KLT (scala Sim(3) 1.08 contro 0.48), ma il BA
visivo-inerziale peggiora invece di migliorare. L'analisi dei risultati indica una catena di cause:

1. **inizializzazione peggiore:** errore di scala +9 % contro +0.8 % di FAST+KLT. Il BA incrementale parte
   dalla finestra iniziale e propaga in avanti quello che trova;
2. **vincoli visivi meno affidabili:** nel BA incrementale un punto nuovo viene accettato solo se è
   coerente (< 3 px) con le pose metriche correnti. Con keypoint localizzati al pixel intero e tracce più corte,
   quando le pose si allontanano dal vero sempre meno punti passano il controllo;
3. **l'IMU da sola non basta:** senza abbastanza vincoli visivi, l'integrazione dell'accelerometro fa
   crescere velocità e posizione in pochi secondi, ed è la divergenza finale visibile nelle figure.

Correggerla richiederebbe un'analisi più profonda (per esempio un raffinamento sub-pixel dei keypoint o un
diverso trattamento dei punti nel BA incrementale), quindi il risultato è presentato così com'è. Il livello
Advanced è dimostrato con il frontend FAST+KLT.

---

## 8. Discussione: perché FAST+KLT funziona meglio di SuperPoint+LightGlue con l'IMU

Il risultato può sembrare controintuitivo: un metodo classico batte una rete neurale recente. I motivi
principali sono quattro.

1. **Tracking contro matching.** KLT *insegue* lo stesso punto frame dopo frame con precisione sub-pixel,
   producendo tracce lunghe e coerenti. SuperPoint+LightGlue *ri-rileva* i punti in ogni immagine (al pixel
   intero) e le tracce nascono concatenando abbinamenti: basta un frame mancato per spezzarle. Per il BA
   servono proprio tracce lunghe e precise, cioè punti osservati da molte pose.
2. **Lo scenario favorisce KLT.** KLT assume spostamenti piccoli e luminosità costante tra frame consecutivi:
   a 20 Hz, in una stanza illuminata uniformemente, le ipotesi valgono. I vantaggi delle reti (abbinare
   immagini con grandi cambi di punto di vista o di illuminazione) emergono nella loop closure e nella
   rilocalizzazione, non nell'odometria tra frame consecutivi. Anche sistemi di riferimento come VINS-Mono
   usano feature classiche con KLT.
3. **La valutazione metrica rende visibili le differenze.** Con la sola visione e l'allineamento Sim(3) i due
   frontend sembrano equivalenti (1.23 m contro 1.30 m), perché la scala viene corretta a posteriori. Con
   l'IMU la scala va stimata davvero e ogni debolezza dei vincoli visivi si traduce in errore metrico.
4. **La pipeline è nata attorno a FAST+KLT.** Soglie, criteri dei keyframe e controlli sugli outlier sono
   stati messi a punto partendo da FAST+KLT; le reti sono usate preaddestrate, senza fine-tuning su EuRoC.

La conclusione non è che le reti neurali siano peggiori in generale. In odometria sequenziale ad alta
frequenza un tracker classico fornisce tracce più lunghe e precise, e il BA visivo-inerziale, che lavora in
metri reali, rende visibile questa differenza.

---

## 9. Riproducibilità

- **Due configurazioni pronte**, che differiscono solo per frontend e percorsi: `config/default.yaml`
  (FAST+KLT) e `config/euroc_superpoint.yaml` (SuperPoint+LightGlue). La baseline originale resta riproducibile
  con `config/kitti_04.yaml`.
- **Frontend e backend disaccoppiati:** le tracce vengono salvate in una cache `.npz` (`--mode extract`) e il
  backend può essere rieseguito da lì (`--mode optimize`). È particolarmente utile per SuperPoint, la cui
  estrazione su CPU richiede più di 3 ore.
- **Determinismo:** a parità di macchina e di versioni la pipeline dà sempre gli stessi risultati. SuperPoint
  gira su CPU con seme fisso e algoritmi deterministici di PyTorch.
- **Criticità: dipendenza dalle versioni delle librerie.** OpenCV e GTSAM in versioni diverse producono
  risultati leggermente diversi (RANSAC, ottimizzatori), e la pipeline amplifica piccole differenze nelle
  tracce. Per questo il README indica le versioni esatte usate per i risultati di questo report:
  Python 3.10, `gtsam==4.2`, `opencv-python==4.11.0.86`, `numpy==1.26.4`, `torch==2.14.1+cpu`,
  `torchvision==0.29.2+cpu`.

---

## 10. Limiti e sviluppi futuri

- **Atterraggio:** in tutte le configurazioni l'errore più alto è nel tratto finale (rotazioni brusche e
  motion blur). Un tracking guidato dalla previsione IMU (posizione attesa dei punti nel frame successivo)
  aiuterebbe KLT nei moti rapidi.
- **Tracking solo visivo:** come richiesto, l'IMU entra solo nel BA. Usarla anche nel tracking (previsione
  della posa al posto del modello a velocità costante) è il passo naturale successivo.
- **Loop closure:** l'ATE residuo di FAST+KLT con IMU (0.21 m) viene da deriva lenta e dall'atterraggio. Una
  loop closure, dove le feature neurali darebbero il meglio, ridurrebbe ulteriormente l'errore.
- **SuperPoint con IMU:** raffinamento sub-pixel dei keypoint e gestione diversa dei nuovi punti nel BA
  incrementale (§7.3).
- **Una sola sequenza:** i risultati andrebbero confermati su altre sequenze EuRoC (`V1_*`, `MH_*`).

---

## 11. Struttura del codice

| File | Contenuto | Rispetto alla baseline |
|---|---|---|
| `main.py` | entry point: caricamento, frontend, geometria, keyframe, inizializzazione IMU, BA, valutazione | esteso |
| `src/dataset.py` | loader KITTI ed EuRoC, calibrazione da `sensor.yaml`, ground truth, IMU, correzione della distorsione | esteso |
| `src/frontend.py` | FAST+KLT con maschera di rilevamento e controllo forward-backward; cache `.npz` | modificato |
| `src/frontend_superpoint.py` | frontend SuperPoint + LightGlue con frame di riferimento | **nuovo** |
| `src/geometry.py` | inizializzazione per parallasse, PnP, triangolazione dinamica, culling, velocità costante | esteso |
| `src/keyframes.py` | selezione dei keyframe | **nuovo** |
| `src/backend_gtsam.py` | BA visivo sui keyframe, recupero delle altre pose | modificato |
| `src/imu.py` | fase statica, preintegrazione, inizializzazione visivo-inerziale | **nuovo** |
| `src/backend_vi.py` | BA visivo-inerziale (batch e incrementale iSAM2) | **nuovo** |
| `src/metrics.py` | allineamento Sim(3)/SE(3), ATE, RPE, grafici, mappa, `map_3d.html` | **nuovo** |
| `src/evaluation.py` | output 2D della baseline (solo KITTI), statistiche PnP | esteso |

---

## 12. Riferimenti

- M. Burri et al., *The EuRoC micro aerial vehicle datasets*, IJRR 2016.
- C. Forster, L. Carlone, F. Dellaert, D. Scaramuzza, *IMU Preintegration on Manifold for Efficient
  Visual-Inertial Maximum-a-Posteriori Estimation*, RSS 2015.
- T. Qin, P. Li, S. Shen, *VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator*,
  IEEE T-RO 2018.
- C. Campos et al., *ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map
  SLAM*, IEEE T-RO 2021.
- D. DeTone, T. Malisiewicz, A. Rabinovich, *SuperPoint: Self-Supervised Interest Point Detection and
  Description*, CVPR Workshops 2018.
- P. Lindenberger, P.-E. Sarlin, M. Pollefeys, *LightGlue: Local Feature Matching at Light Speed*, ICCV 2023.
- M. Kaess et al., *iSAM2: Incremental Smoothing and Mapping Using the Bayes Tree*, IJRR 2012.
- S. Umeyama, *Least-squares estimation of transformation parameters between two point patterns*,
  IEEE TPAMI 1991.
- J. Shi, C. Tomasi, *Good Features to Track*, CVPR 1994; B. Lucas, T. Kanade, *An Iterative Image
  Registration Technique*, IJCAI 1981; E. Rosten, T. Drummond, *Machine learning for high-speed corner
  detection* (FAST), ECCV 2006.
