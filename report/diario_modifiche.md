# Diario delle modifiche rispetto alla baseline

Registro progressivo di cosa cambiamo, perché, e quali criticità incontriamo.
Serve come base per il report finale.

---

## Notazione

`T_A_B` (a lezione: ᴬT_B) è la trasformazione rigida che porta un punto dal sistema B al sistema A:
`p_A = T_A_B · p_B`. Equivale alla posa di B espressa in A.

- Composizione: gli indici adiacenti si "cancellano": `T_W_C = T_W_B · T_B_C`.
- Inversa: si scambiano gli indici: `T_C_W = (T_W_C)⁻¹`.
- Sistemi usati: W mondo, C camera, B body/IMU.

| Dove | Grandezza | Notazione |
|---|---|---|
| OpenCV (`recoverPose`, `solvePnP`) | (R, t) mondo → camera | `T_C_W` |
| GTSAM (`Pose3` delle camere) | posa della camera nel mondo | `T_W_C` |
| EuRoC `sensor.yaml`, campo `T_BS` | camera → body | `T_B_C` |
| EuRoC ground truth (`p_RS_R`, `q_RS`) | posa del body nel mondo | `T_W_B` |

OpenCV e GTSAM usano convenzioni opposte: nel backend la conversione è `T_W_C = (T_C_W)⁻¹`.

---

## Stato iniziale (baseline del docente)

- Dataset: KITTI 04, `image_0`, solo 25 frame, immagini già rettificate (distorsione nulla).
- Frontend: FAST + tracking KLT; nuovi punti rilevati quando i tracciati scendono sotto `min_features`.
- Inizializzazione: matrice essenziale tra **frame 0 e 1**, triangolazione, poi PnP per ogni frame
  usando **solo i punti triangolati all'inizio** (nessuna nuova triangolazione).
- Backend: BA completo in GTSAM (`GenericProjectionFactorCal3_S2`, Cauchy, prior su `c0`, LM).
- Valutazione: grafico 2D della traiettoria, nessun confronto con ground truth.

Limite principale: oltre poche decine di frame i punti iniziali escono dalla vista e il PnP fallisce
(`match 2D-3D insufficienti`).

---

## Passo 1 — Scelta del dataset: EuRoC MAV `V2_01_easy`

**Cosa:** sostituito KITTI 04 con EuRoC MAV, sequenza `V2_01_easy` (Vicon Room 2), formato ASL.
Estratte solo le cartelle necessarie: `cam0`, `imu0`, `state_groundtruth_estimate0`.

**Perché:**
- KITTI 04 ha circa 270 frame, il requisito è ≥ 1000; inoltre le immagini KITTI sono già rettificate,
  mentre il progetto richiede di gestire la distorsione.
- `V2_01_easy`: 2280 frame a 20 Hz (752×480), distorsione radiale-tangenziale marcata
  (k1 ≈ −0.28), IMU a 200 Hz (utile per il livello Advanced: scala metrica), ground truth 6-DoF.
- Sequenza "easy": moto lento, buona illuminazione e texture → adatta a sviluppare la pipeline.
- Peso contenuto (~0.7 GB per `cam0`).

**Verifiche fatte sul dataset:**
- 2280 immagini, tutte presenti e corrispondenti a `cam0/data.csv`; frame rate costante (50 ms).
- IMU: 22 800 campioni a 200 Hz, nessun buco; copre l'intera sequenza video.
- Ground truth: 200 Hz, inizia ~1.25 s dopo la prima immagine e finisce ~1 s prima dell'ultima
  → 2240 frame con riferimento.
- Undistortion con i parametri di `sensor.yaml` verificata visivamente (bordi curvi → rettilinei).

---

## Passo 2 — Loader EuRoC (`src/dataset.py`, `config/`)

**Cosa è cambiato:**
1. `load_sequence` ora smista in base a `dataset.name` (`KITTI` / `EuRoC`). Il caso KITTI è identico
   alla baseline.
2. Nuovo loader EuRoC:
   - L'elenco dei frame viene da `cam0/data.csv` (timestamp + file) invece che da un `glob`;
     verifica che ogni immagine esista.
   - **Intrinseci, distorsione ed estrinseci camera→IMU (`T_BS`) letti da `sensor.yaml`**
     invece di essere copiati a mano nel config.
   - Lettura del ground truth (posa del body/IMU) e associazione a ogni frame per timestamp
     (vicino più prossimo, tolleranza 2.5 ms).
   - Conversione del ground truth da body a camera: `T_W_C = T_W_B · T_B_C`.
   - Opzione `trim_to_groundtruth`: scarta i frame iniziali/finali senza ground truth.
   - Opzioni `start_frame` e `max_frames` per scegliere il tratto di sequenza.
3. Il dizionario restituito ha nuovi campi (`timestamps`, `image_size`, `T_B_C`, `gt_T_W_C`),
   valorizzati a `None` per KITTI, così il resto della pipeline resta compatibile.
4. Config: `config/default.yaml` ora punta a EuRoC; la configurazione originale è conservata in
   `config/kitti_04.yaml` per poter riprodurre la baseline.

**Perché:**
- Leggere la calibrazione dal file del dataset evita errori di trascrizione e rende il loader
  riutilizzabile su altre sequenze EuRoC senza toccare il config.
- Il timestamp serve per associare ground truth e, più avanti, le misure IMU.
- Il ground truth EuRoC descrive la posa dell'IMU, non della camera: senza la conversione
  con `T_B_C` il confronto delle traiettorie sarebbe sbagliato (offset di ~7 cm e
  rotazione di ~89° tra i due sistemi di riferimento).
- Scartare i frame senza ground truth evita buchi nelle metriche.

**Scelte e alternative considerate:**
- Associazione GT per vicino più prossimo invece che interpolazione: in `V2_01_easy` i timestamp
  di immagini e GT coincidono a meno di 1 µs, quindi l'interpolazione (slerp) non porterebbe
  benefici; la tolleranza segnala comunque eventuali frame non associabili.
- Supportato solo il modello `pinhole` + `radial-tangential` (quello di EuRoC). Per dataset con ottica
  fisheye (es. TUM-VI, modello `equidistant`) il loader solleva un errore esplicito: servirebbe
  `cv2.fisheye`.

### Criticità emersa: il drone è fermo all'inizio della sequenza

Dal ground truth: nei primi ~65 frame (≈ 3 s) il drone è praticamente fermo
(spostamento < 1 mm tra frame consecutivi); supera 5 cm di spostamento solo al frame ~72
e 30 cm al frame ~90.

**Conseguenza:** l'inizializzazione della baseline calcola la matrice essenziale tra i **frame 0 e 1**.
Senza traslazione la geometria epipolare è degenere (parallasse nulla): la `t` stimata è solo rumore e la
triangolazione produce punti senza senso. Su KITTI il problema non si vedeva perché l'auto è già in moto.

**Soluzione prevista (prossimo passo):** scegliere automaticamente il secondo frame di inizializzazione
in base alla parallasse misurata sulle tracce (non usando il ground truth, che in un sistema reale
non c'è).

---

## Passo 3 — Correzione della distorsione più efficiente (`src/dataset.py`)

**Cosa:** `cv2.undistort` (che ricalcola le mappe di correzione a ogni chiamata) è sostituito da
`cv2.initUndistortRectifyMap` calcolata **una volta** + `cv2.remap` per ogni frame.
Aggiunta `undistorted_valid_mask`: maschera dei pixel validi dell'immagine corretta meno una fascia di
`border_px` lungo i bordi.

**Perché:** il risultato è identico (stessa K come nuova matrice della camera), ma con più di 1000 frame
evitare di ricalcolare le mappe fa risparmiare tempo. La maschera serve al frontend: con distorsioni a
cuscinetto la correzione lascia zone nere i cui bordi generano falsi corner; con la distorsione a barilotto
di EuRoC l'immagine viene invece ritagliata e resta solo la fascia di bordo da escludere.

---

## Passo 4 — Frontend più robusto (`src/frontend.py`)

### Criticità: punti duplicati con ID diversi
Prima prova della baseline su EuRoC: con `fast_threshold: 25` FAST trova solo **~194 corner** per
immagine (ambiente interno, contrasto più basso di KITTI). Poiché 194 < `min_features` (2000), la baseline
rileva di nuovo a **ogni frame** su tutta l'immagine, senza escludere i punti già tracciati: ritrova gli
stessi corner e assegna loro **ID nuovi**. Dopo 10 frame **2111 punti su 2132** avevano un duplicato a meno
di 1 px. Effetti: conteggi gonfiati per il PnP, la stessa osservazione contata più volte nel BA, e solo
194 tracce realmente distinte.

**Modifiche:**
1. **Rilevamento con maschera:** i nuovi corner vengono cercati solo a più di `min_distance_px` (10 px)
   dai punti già tracciati e tra loro, in ordine di risposta FAST decrescente, fino a `max_features`.
   → niente duplicati e punti distribuiti meglio nell'immagine.
2. **Soglia FAST 25 → 10:** ~540 corner per immagine invece di ~194.
3. **`min_features` 2000 → 400, nuovo `max_features` 800:** 2000 non era raggiungibile su queste immagini
   e faceva scattare il rilevamento a ogni frame.
4. **Controllo forward-backward di KLT:** ogni punto viene tracciato in avanti e poi all'indietro; se non
   torna entro `fb_thresh_px` (1 px) dal punto di partenza la traccia viene scartata. Elimina le tracce
   che "scivolano" su bordi o zone uniformi.
5. **Scarto delle tracce fuori immagine o nella fascia di bordo** (maschera del passo 3).
6. Parametri KLT espliciti (finestra 21×21, 3 livelli di piramide).

---

## Passo 5 — Inizializzazione con selezione automatica del secondo frame (`src/geometry.py`)

**Problema (vedi passo 2):** il drone è fermo nei primi ~65 frame; la baseline inizializza sempre tra i
frame 0 e 1 → matrice essenziale degenere.

**Modifica:** `initialize_map` cerca il primo frame j (fino a `init_max_frame`) che rispetta tre condizioni:
1. flusso ottico mediano rispetto al frame 0 > `init_min_flow_px` (15 px): controllo economico che salta i
   frame statici senza stimare E;
2. dopo E + `recoverPose` + triangolazione, almeno `init_min_points` (100) punti superano i filtri del
   passo 6 (davanti alle camere, errore di riproiezione, angolo);
3. angolo di triangolazione mediano > `init_min_median_angle_deg` (1°): esclude le rotazioni pure, che
   producono flusso ottico ma non parallasse.

Il ground truth **non** viene usato: la scelta si basa solo sulle immagini, come in un sistema reale.
I frame tra 0 e j vengono poi registrati con PnP sulla mappa iniziale.

**Risultato su `V2_01_easy`:** scelta automatica della coppia (0, 89), 102 punti, angolo mediano 3.6°.
Correzioni minori in `compute_essential`: la maschera RANSAC viene passata a `recoverPose` (la baseline
contava solo la cheiralità, includendo gli outlier RANSAC) e viene controllato il caso in cui
`findEssentialMat` non restituisce una matrice 3×3 valida.

---

## Passo 6 — Triangolazione dinamica di nuovi punti 3D (`src/geometry.py`)

**Requisito:** triangolare nuovi punti dalle immagini precedenti quando quelli disponibili per il PnP
scendono sotto una soglia critica.

**Modifiche:**
1. La mappa diventa un dizionario `{id punto: X_W}` che cresce nel tempo (prima era fissa dopo
   l'inizializzazione).
2. Dopo aver registrato il frame k, si contano i punti della mappa visibili nel frame **k+1**. Se sono meno
   di `retriangulation_threshold` (150), si triangolano **subito** nuovi punti, prima che il PnP del
   frame successivo resti senza corrispondenze.
3. **Scelta della seconda vista:** per ogni traccia non ancora in mappa si usa la sua **prima
   osservazione** registrata. Con KLT una traccia è continua, quindi la prima osservazione dà la base
   (e l'angolo di triangolazione) più ampia disponibile. Le tracce più giovani di
   `min_track_age_frames` (5) vengono saltate.
4. **Filtri sui punti triangolati** (`filter_triangulated`, usati anche nell'inizializzazione):
   davanti a entrambe le camere (cheiralità), errore di riproiezione < `max_reproj_error_px` (2 px)
   in entrambe le viste, angolo tra i raggi ≥ `min_triangulation_angle_deg`.
5. PnP: soglia RANSAC esplicita (`pnp_reproj_thresh` 2 px) e restituzione degli outlier.
6. Statistiche per frame (candidati PnP, inlier, eventi di triangolazione, dimensione della mappa) salvate
   in `outputs/.../geometry_stats.npz` e nel grafico `pnp_stats.png` (`src/evaluation.py`).

### Criticità: la soglia sui candidati non basta → culling dei punti
Nella prima versione la soglia contava solo i **candidati** (punti della mappa visibili). Sul tratto di
prova i candidati restavano > 200, ma gli **inlier** del PnP crollavano da ~250 a ~60: molti punti erano
stati triangolati con un angolo piccolo, quindi con una profondità imprecisa, e allontanandosi la loro
proiezione non coincideva più con la traccia. La triangolazione non scattava perché i punti "c'erano".

**Soluzione:** *culling* dei punti della mappa: un punto scartato come outlier dal PnP RANSAC viene rimosso
dalla mappa. Se la sua traccia è ancora viva, potrà essere triangolato di nuovo più avanti con una base più
ampia. Così la soglia conta solo punti affidabili.

---

## Passo 7 — Esecuzione su 1000 frame e sull'intera sequenza (2240 frame)

| | 1000 frame | 2240 frame (intera sequenza) |
|---|---|---|
| Frame registrati | 1000 | 2240 |
| Punti in mappa | 2904 | 7387 |
| Eventi di nuova triangolazione | 211 | 707 |
| Punti rimossi (culling) | 10 870 | 27 326 |
| Inlier PnP (mediana) | 170 | 166 |
| Tempo totale | ~1 min | **~20 min** (di cui BA ~15.5 min) |

Eseguito sulla macchina di sviluppo (Ubuntu in VirtualBox, OpenCV 4.x).

### Criticità 1: tempo del BA
Frontend 35 s, geometria 10 s, **BA ~15.5 min**. Il BA ottimizzava tutte le 2240 pose: a 20 Hz frame
consecutivi sono quasi identici, quindi il problema diventa molto grande (centinaia di migliaia di fattori)
senza aggiungere informazione.

### Criticità 2: deriva e fragilità del PnP
- La pipeline arriva in fondo, ma gli inlier del PnP scendono quasi a zero intorno ai frame ~1370 e ~2150.
- Circolo vizioso: pose sbagliate → nuovi punti sbagliati → PnP peggiore → pose peggiori. Il BA finale non
  può intervenire perché arriva dopo. Soluzione prevista: BA locale a finestra durante il tracking.

---

## Passo 8 — Bundle Adjustment solo sui keyframe

**Perché:** ridurre il tempo del BA (criticità 1 del passo 7) senza perdere precisione.

**Modifiche:**
1. **Nuovo modulo `src/keyframes.py`** con `select_keyframes`. Il frame k diventa keyframe rispetto
   all'ultimo keyframe L se vale almeno una condizione:
   - flusso ottico mediano delle tracce in comune con L > `kf_max_flow_px` (25 px): c'è abbastanza moto;
   - frazione delle tracce di L ancora visibili < `kf_min_track_ratio` (0.7): la scena sta cambiando;
   - k − L ≥ `kf_max_gap` (10 frame): limite massimo alla distanza tra keyframe.

   Il frame 0, il frame di inizializzazione e l'ultimo frame sono sempre keyframe. La selezione usa solo le
   tracce 2D, quindi avviene prima del BA.
2. **`src/backend_gtsam.py`:**
   - nel grafo entrano solo le pose dei keyframe e le loro osservazioni;
   - le osservazioni sono raccolte con **un solo passaggio** sulle tracce, indicizzate per id del punto
     (la baseline, per ogni punto, scorreva tutti i frame: costo punti × frame);
   - `min_track_length` conta le osservazioni nei keyframe;
   - **recupero delle pose degli altri frame** dopo il BA: stima iniziale = moto relativo rispetto al
     keyframe precedente (dalla traiettoria PnP) applicato alla posa ottimizzata del keyframe
     (`T_W_Ck = T_W_Ca(opt) · T_Ca_W(init) · T_W_Ck(init)`), poi PnP RANSAC + raffinamento LM
     (`solvePnPRefineLM`) sui punti ottimizzati; se i punti visibili sono meno di `recover_min_points`
     (15) si tiene la stima iniziale;
   - l'output contiene ancora una posa per ogni frame, quindi `evaluation.py` non cambia.
3. **`src/geometry.py`:** le statistiche includono il frame di inizializzazione (`j_init`).
4. **`main.py`:** chiama `select_keyframes` (sezione `keyframes` del config; `enabled: false` = BA su
   tutti i frame come nella baseline) e stampa il tempo di ogni fase (`[Timing]`).
5. **Config:** nuova sezione `keyframes`; in `backend` aggiunti `recover_min_points` e
   `recover_reproj_thresh`.

Scelti i valori intermedi (0.7 / 25 px / 10): un keyframe ogni ~5 frame e al massimo ogni 0.5 s.
Durante la fase iniziale da fermo i keyframe sono solo uno ogni 10 frame.

**Risultato sull'intera sequenza (2240 frame, macchina di sviluppo):**

| | BA su tutti i frame | BA sui keyframe |
|---|---|---|
| Pose nel BA | 2240 | 463 (1 ogni 4.8 frame) |
| Fattori di proiezione | centinaia di migliaia | 79 428 |
| Iterazioni LM | 69 (converge) | **100 (limite raggiunto, non converge)** |
| Tempo backend | ~15.5 min | 2.6 min |
| Tempo totale | ~20 min | **3.7 min** |

Geometria identica al run precedente (stessi numeri di punti, triangolazioni e culling): sulla stessa
macchina la pipeline è deterministica. Il guadagno è ~6× perché il BA
raggiunge il limite di 100 iterazioni: partendo da una traiettoria iniziale
degradata dalla deriva (tratti ~1370 e ~2150) LM avanza a piccoli passi. Ogni iterazione costa poco
(~1.5 s); il problema è il numero di iterazioni → va risolta la deriva.


## Passo 9 — Metriche di valutazione rispetto al ground truth (`src/metrics.py`, `main.py`)

**Perché:** finora la qualità della traiettoria era giudicata solo a occhio su un grafico 2D in unità
arbitrarie, nel sistema della prima camera (assi z, −x: non una vera vista dall'alto, perché su EuRoC la
camera guarda in avanti e verso il basso). Per confrontare le varianti della pipeline, e in seguito FAST+KLT
con la rete neurale, servono numeri.

**Modifiche:**
1. **Nuovo modulo `src/metrics.py`:**
   - `umeyama_sim3`: allineamento ai minimi quadrati con **similitudine Sim(3)** (rotazione, traslazione e
     **scala**; Umeyama 1991). In monoculare la scala non è osservabile, quindi senza la scala il confronto
     con il ground truth metrico non avrebbe senso.
   - **ATE** (Absolute Trajectory Error): errore di posizione per frame dopo l'allineamento; si riportano
     RMSE, media, mediana, massimo e RMSE in % della lunghezza del percorso.
   - **RPE** (Relative Pose Error) su `rpe_delta_frames` frame (default 20 = 1 s): confronta il moto
     relativo `T_i⁻¹ · T_{i+Δ}` stimato e reale, quindi misura la **deriva locale** indipendentemente
     dall'errore accumulato prima; traslazione [m] e rotazione [°].
   - Valutate sia la traiettoria **iniziale** (PnP) sia quella **ottimizzata** (BA): si vede quanto
     contribuisce il BA.
   - Output: `metrics.json` (tutte le metriche, per le tabelle del report), `trajectories_aligned.npz`,
     `trajectory_vs_gt.png` (vista dall'alto x-y e laterale x-z nel sistema del ground truth, in cui
     z è allineato alla gravità, con i keyframe evidenziati) e `ate_per_frame.png`.
2. **`main.py`:** dopo il BA, se il dataset ha il ground truth, converte le pose GTSAM in matrici
   `T_W_C` e chiama `evaluate_trajectories`.
3. I frame senza ground truth (righe NaN) sono esclusi automaticamente.

**Intera sequenza (2240 frame, 36.4 m, macchina di sviluppo): punto di partenza misurato di FAST+KLT**

| | ATE RMSE | ATE % percorso | RPE 1 s (trasl. / rot.) |
|---|---|---|---|
| Iniziale (PnP) | 1.66 m | 4.57 % | 0.171 m / 2.64° |
| Ottimizzata (BA sui keyframe) | 1.23 m | 3.39 % | 0.111 m / 2.23° |

Sulla sequenza completa il BA riduce l'ATE del 26 %, pur senza convergere
(limite di 100 iterazioni). Tempi: geometria 10 s, backend 132 s.

---

## Passo 10 — Pulizia degli output e mappa dell'ambiente ricostruito

**Perché:** `save_results` della baseline produceva `trajectory_2d.png` e `trajectory_data.npz`, entrambi nel
sistema della prima camera (assi z, −x), con una scala corretta solo sull'ultima posa e senza ground truth.
Con le metriche del passo 9 sono superati per EuRoC. Però `trajectory_2d.png` era l'unico output con i
**punti della mappa**, cioè l'ambiente ricostruito richiesto dal Bare Minimum.

**Modifiche:**
1. **`main.py`:** con il ground truth (EuRoC) si chiama solo `evaluate_trajectories`, passando anche i punti
   ottimizzati; senza ground truth (configurazione KITTI della baseline) si chiama ancora `save_results`,
   così la baseline continua a produrre il suo output.
2. **`src/metrics.py`:**
   - `align_trajectory` restituisce la trasformazione Sim(3) completa (s, R, t), non solo la scala;
   - nuova `_save_map`: i punti della mappa vengono trasformati con **la stessa Sim(3) della traiettoria
     ottimizzata**, quindi punti e traiettoria sono in metri nel sistema del ground truth; i punti a più di
     `max_point_dist_m` (5 m) da ogni posizione della camera vengono scartati (triangolazioni mal
     condizionate con raggi quasi paralleli);
   - nuovi output: `map.png` (vista dall'alto e laterale con punti, ground truth e traiettoria ottimizzata) e
     `map_points.ply` (punti in grigio, posizioni della camera in blu; apribile con Open3D o MeshLab, senza
     dipendere da open3d per scriverlo).
3. **`src/evaluation.py`:** `save_results` resta invariata, con un commento che indica che serve solo senza
   ground truth.
4. **Config:** `evaluation.max_point_dist_m: 5.0`.

**Output per una sequenza EuRoC:** `metrics.json`, `trajectories_aligned.npz`, `trajectory_vs_gt.png`,
`ate_per_frame.png`, `map.png`, `map_points.ply`, `pnp_stats.png`, `geometry_stats.npz`.

5. **Visualizzazione 3D interattiva** (`show_map_3d` in `src/metrics.py`, chiamata alla fine di `main.py`):
   genera `map_3d.html`, una pagina autonoma (plotly, funziona anche offline) con i punti della mappa
   (grigio), la traiettoria ottimizzata (blu) e il ground truth (nero), in metri nel sistema del ground truth,
   e la apre nel browser; si ruota e si zooma con il mouse. Legge i file appena salvati (`map_points.ply`,
   `trajectories_aligned.npz`), quindi non dipende dai risultati GTSAM in memoria. Rispetto a una finestra
   OpenGL (Open3D) non dipende dal desktop o dalla scheda grafica (utile in una VM) e il file si può
   condividere. Attiva con `evaluation.show_map: true`, disattivabile con `--no-show`.
   La funzione `visualize_open3d` della baseline non è usata: lavora nel sistema della prima camera con una
   scala approssimativa e disegna un sistema di assi per ogni frame (2240 oggetti).

---

## Passo 11 — Frontend con reti neurali: SuperPoint + LightGlue (livello Medium)

**Scelta:** SuperPoint (rilevatore e descrittore di keypoint) + LightGlue (matcher), implementazione ufficiale
`cvg/LightGlue` (licenza del codice Apache-2.0). I pesi vengono scaricati automaticamente al primo uso da una
release GitHub (~45 MB per LightGlue, più SuperPoint). I pesi di SuperPoint sono rilasciati per uso non
commerciale: va citato nel README.

**Esecuzione su CPU (scelta per la riproducibilità):** la macchina di sviluppo è una VM VirtualBox senza
accesso alla GPU; non sappiamo se chi valuta il progetto ha una GPU NVIDIA; GPU e CPU non danno risultati
identici (ordine diverso delle operazioni in virgola mobile) e la pipeline è sensibile a piccole differenze
nelle tracce. Default `device: cpu`, opzioni `cuda` / `auto`; seme fisso, `torch.use_deterministic_algorithms`,
attenzione standard (non FlashAttention). La rete gira una volta sola: il risultato va nella stessa cache
`.npz` di FAST+KLT, poi si lavora con `--mode optimize`.

### Come funziona rispetto a FAST+KLT
| | FAST+KLT | SuperPoint+LightGlue |
|---|---|---|
| Rilevamento | corner FAST (test di intensità su un cerchio di 16 pixel) | CNN che dà per ogni pixel un punteggio di "keypoint" |
| Descrizione | nessuna: si usa la patch di pixel | descrittore a 256 dimensioni appreso, robusto a luce e punto di vista |
| Associazione | tracking: KLT cerca la stessa patch nel frame successivo (flusso ottico, assume luminosità costante e piccoli spostamenti) | matching: LightGlue (transformer con attenzione intra e inter immagine) abbina due insiemi di keypoint usando descrittori e posizioni |
| Posizione | sub-pixel (KLT ottimizza lo spostamento) | al pixel intero (massimo locale della mappa dei punteggi) |
| Vita di una traccia | finché la patch resta visibile | finché il punto viene ri-rilevato e abbinato |
| Costo | millisecondi per frame | secondi per frame su CPU |

### Modifiche
1. **Nuovo `src/frontend_superpoint.py`** (`SuperPointLightGlueTracker`), stessa interfaccia e stesso formato
   di cache di `FrontendTracker`: geometria, keyframe e backend non cambiano.
   - Ingresso: immagini in grigio corrette dalla distorsione, a risoluzione piena (`resize=None`), quindi
     coordinate coerenti con K; keypoint nella fascia di bordo scartati (stessa maschera di FAST+KLT).
   - Ogni insieme di corrispondenze passa un controllo geometrico (RANSAC sulla matrice fondamentale, 1 px).
   - Costruzione delle tracce con **frame di riferimento** (vedi criticità).
   - `torch` e `lightglue` importati solo se si usa questo frontend.
2. **`main.py`:** `make_tracker` sceglie il frontend da `frontend.type` (`fast_klt` / `superpoint_lightglue`);
   con `--mode optimize` la cache si legge senza caricare le reti.
3. **Nuovo `config/euroc_superpoint.yaml`:** identico a `config/default.yaml` tranne `paths` e `frontend`
   (parametri di SuperPoint e LightGlue, `device`, `ransac_thresh_px`, `anchor_min_match_ratio`).
   Le due varianti si lanciano senza modificare file.
4. **`requirements.txt`:** `torch`, `torchvision`, `kornia`, `lightglue` (da GitHub, commit fissato);
   PyTorch va installato prima nella versione CPU.

### Criticità: tracce cortissime con il matching tra frame consecutivi
Prima versione: ogni frame abbinato solo al precedente.
KLT **insegue** la stessa patch finché è visibile; SuperPoint **ri-rileva** i keypoint in ogni frame e un punto
non viene ritrovato ogni volta: un solo frame mancato spezza la traccia e il punto riappare con un id nuovo.
A drone fermo (frame 0–65) le tracce si consumano senza movimento → l'inizializzazione falliva
("only 98 tracks shared between frame 0 and 61").

**Soluzione:** ogni frame viene abbinato (1) a un **frame di riferimento** A, i cui id restano validi finché la
vista non cambia troppo: un punto mancato in qualche frame viene ricollegato al suo id originale; (2) i
keypoint ancora liberi al frame precedente, per i punti nati dopo A. A si sposta sul frame corrente quando
meno del 30 % dei suoi keypoint viene ritrovato (`anchor_min_match_ratio`). La lunghezza media resta bassa
perché molti keypoint compaiono in un solo frame e non vengono mai abbinati, ma quelli non entrano in mappa.

### Risultato sull'intera sequenza (SuperPoint+LightGlue)
- Estrazione: **3 h 24 min** su CPU (VM con 4 core, 5.5 s/frame), 831 keypoint per frame, 483 tracce
  continuate in media tra frame consecutivi (minimo 143), 80 cambi del frame di riferimento.
- Inizializzazione sui frame (0, 75), 249 punti, angolo mediano 2.51°.
- **La pipeline si ferma al frame 2149** (4 corrispondenze 2D-3D), 91 frame prima della fine.

Il tratto finale è l'atterraggio: il drone scende verso il pavimento con rotazioni brusche e motion blur
(lo stesso tratto in cui anche FAST+KLT scendeva a pochi inlier). Le tracce tra frame consecutivi ci sono
ancora (143–278), ma i **punti della mappa** visibili crollano in pochi frame (24 → 7 → 3): la
triangolazione dinamica non fa in tempo ad aggiungerne di nuovi e il PnP resta senza corrispondenze.
Fino al frame ~2140, invece, il PnP regge, compreso il tratto ~1370 che con FAST+KLT era critico.

---

## Passo 12 — Recupero con modello a velocità costante (`src/geometry.py`)

**Perché lo inseriamo:** il crash al frame 2149 non è dovuto alla mancanza di tracce, ma a pochi frame in cui
la mappa non ha abbastanza punti visibili. Fermare l'intera pipeline per un buco di pochi frame impedisce di
valutare la sequenza completa. Serve un "ponte" che permetta di superare quei frame, finché la triangolazione
dinamica non ricostruisce abbastanza punti.

**Come funziona:** se il PnP non ha abbastanza corrispondenze (o RANSAC fallisce), la posa del frame k viene
**prevista** assumendo che tra k−1 e k la camera compia lo stesso movimento che ha compiuto tra k−2 e k−1:

`T_Ck_W = ΔT · T_Ck-1_W`, con `ΔT = T_Ck-1_W · (T_Ck-2_W)⁻¹`

A 20 Hz tra due frame passano 50 ms, in cui il moto del drone cambia poco. Con la posa prevista la
triangolazione dinamica crea subito nuovi punti dalle tracce disponibili, così i frame successivi tornano a
essere registrati con il PnP; il BA corregge poi anche le pose previste. È il meccanismo standard dei sistemi
di odometria visiva (ORB-SLAM usa lo stesso modello come stima iniziale del tracking).

**Limiti:**
- se il moto cambia bruscamente (rotazioni rapide, come nell'atterraggio) la previsione è meno precisa e i
  punti triangolati da quella posa possono non superare i filtri;
- se il recupero si ripete per molti frame consecutivi, le pose sono solo estrapolate e l'errore si accumula;
- aumenta la robustezza (la pipeline arriva in fondo), non la precisione.

**Modifiche:**
1. nuova funzione `predict_constant_velocity`;
2. nel ciclo di registrazione la chiamata al PnP è protetta: in caso di fallimento si usa la posa prevista e
   il frame viene annotato (`pnp_fallback_frames`, 0 inlier nelle statistiche);
3. la riga `[Geometry]` del log riporta il numero di frame recuperati (`motion-model fallbacks`);
4. config: `geometry.pnp_fallback_motion_model: true` in entrambe le configurazioni (`false` = errore come
   prima), così FAST+KLT e SuperPoint+LightGlue usano la stessa geometria.

### Confronto sull'intera sequenza con il recupero attivo (FAST+KLT vs SuperPoint+LightGlue)

| | FAST+KLT | SuperPoint+LightGlue |
|---|---|---|
| Frame recuperati (velocità costante) | 0 | 12 (2149–2160) |
| Punti in mappa | 7 387 | 16 278 |
| Inlier PnP (mediana) | 166 | 148 |
| Keyframe | 463 | **2139** |
| Iterazioni / tempo BA | 100 (limite) / 317 s | 17 (converge) / 342 s |
| ATE iniziale | 1.66 m (4.57 %) | 1.39 m (3.82 %) |
| ATE dopo BA | 1.23 m (3.39 %) | 1.31 m (3.61 %) |
| RPE 1 s (trasl. / rot.) | 0.111 m / 2.23° | 0.183 m / 2.83° |

ATE dopo il BA per tratto [m]:

| Frame | 0–900 | 900–1350 | 1350–1700 | 1700–2140 | 2140–2240 |
|---|---|---|---|---|---|
| FAST+KLT | 1.46 | 0.39 | 0.82 | 1.40 | 1.78 |
| SuperPoint+LightGlue | 0.75 | 1.12 | 0.80 | 1.96 | 2.96 |

Allineando solo i frame 0–2140 l'ATE è praticamente uguale (1.18 m FAST+KLT, 1.17 m SuperPoint): la differenza
complessiva viene dall'atterraggio, coperto in parte con pose previste.

Osservazioni:
- il recupero fa da ponte come previsto: dopo 12 frame previsti il PnP riprende con 70–100 inlier fino alla fine;
- SuperPoint rende il tracking più robusto (supera il tratto ~1370) e la mappa più densa (16k punti contro 7k);
- RPE peggiore con SuperPoint: i keypoint sono localizzati al pixel intero, quelli di KLT sub-pixel;
- in entrambi i casi l'errore dominante è la **deriva di scala** del monoculare (in `trajectory_vs_gt.png` il
  grande anello è più largo del reale e una parte del percorso manca);
- con SuperPoint quasi ogni frame diventa keyframe (2139 su 2240) → BA con quasi tutte le pose → passo 13.

---

## Passo 13 — Criterio dei keyframe adatto a SuperPoint (`src/keyframes.py`)

**Problema:** un frame diventa keyframe anche quando sopravvive meno del 70 % (`kf_min_track_ratio`) delle tracce
dell'ultimo keyframe. Il criterio presuppone tracce **lunghe**:
- con **FAST+KLT** un corner viene inseguito frame dopo frame finché resta visibile: le tracce durano decine di
  frame e la frazione scende lentamente → un keyframe ogni ~5 frame (463);
- con **SuperPoint+LightGlue** i keypoint vengono ri-rilevati in ogni frame: molti non vengono mai abbinati
  (compaiono in un solo frame) e gran parte di quelli abbinati vive solo pochi frame. Nel conteggio questi punti
  "muoiono" quasi subito, la frazione scende sotto il 70 % già dopo 1–2 frame e quasi ogni frame diventa
  keyframe (2139 su 2240). Il BA ottimizza così quasi tutte le pose (474 659 fattori invece di ~80 000) e il
  confronto con FAST+KLT non è più equo.

Il criterio non misurava più "quanta parte della scena vista dall'ultimo keyframe è ancora visibile", ma solo
quanto sono corte le tracce del frontend.

**Soluzione:** nuovo parametro `keyframes.kf_min_track_length`: nel calcolo della frazione (numeratore e
denominatore) si contano solo le tracce dell'ultimo keyframe che durano almeno quel numero di frame nell'intera
sequenza, cioè la struttura stabile della scena. La lunghezza delle tracce si calcola sulla cache completa: la
selezione dei keyframe avviene offline, prima del BA.
- `config/default.yaml` (FAST+KLT): `kf_min_track_length: 1` → si contano tutte le tracce, **comportamento
  identico a prima** (risultati di FAST+KLT invariati e riproducibili);
- `config/euroc_superpoint.yaml`: `kf_min_track_length: 10` → si contano solo le tracce lunghe almeno 10 frame
  (0.5 s), per un ritmo di keyframe paragonabile a quello di FAST+KLT.

**Risultato (SuperPoint+LightGlue, intera sequenza):**

| | Criterio originale | `kf_min_track_length: 10` |
|---|---|---|
| Keyframe | 2139 | **515** (1 ogni 4.3 frame) |
| Punti nel BA / fattori | 16 077 / 474 659 | 11 108 / 103 198 |
| Iterazioni / tempo LM | 17 / 342 s | 24 / **75 s** |
| ATE dopo BA | 1.31 m (3.61 %) | 1.30 m (3.58 %) |
| RPE 1 s (trasl. / rot.) | 0.183 m / 2.83° | 0.176 m / **2.22°** |

Il BA è ~4.6 volte più veloce e converge, con precisione uguale o migliore (RPE in rotazione ora pari a
FAST+KLT, 2.23°). L'ATE non cambia: il limite resta la deriva di scala, non la dimensione del BA.

**Confronto finale dei frontend (solo visione, intera sequenza):**

| | ATE dopo BA | RPE 1 s (trasl. / rot.) | Punti in mappa | Keyframe |
|---|---|---|---|---|
| FAST+KLT | 1.23 m (3.39 %) | 0.111 m / 2.23° | 7 387 | 463 |
| SuperPoint+LightGlue | 1.30 m (3.58 %) | 0.176 m / 2.22° | 16 278 | 515 |


---

## Passo 14 — Advanced, parte 1: lettura dell'IMU e analisi della fase statica

**Obiettivo dell'Advanced:** recuperare la **scala metrica** (e ridurre la deriva) aggiungendo l'IMU nel BA come
fattori GTSAM, come visto a lezione. Il tracking (PnP e triangolazione) resta solo visivo. Il lavoro è diviso in
passi: (1) lettura dell'IMU e analisi della fase statica; (2) inizializzazione visivo-inerziale (gravità, scala,
velocità); (3) fattori IMU nel BA; (4) valutazione in SE(3).

**Cosa misura l'IMU** (nel proprio sistema di riferimento, che in EuRoC coincide con il body B):
- giroscopio: velocità angolare `ω_mis = ω + b_g + rumore` [rad/s];
- accelerometro: **forza specifica** `a_mis = R_B_W (a − g) + b_a + rumore` [m/s²], cioè l'accelerazione del corpo
  **meno la gravità**. Da fermo (`a = 0`) legge `−R_B_W g`: un vettore di ~9.81 m/s² diretto verso l'alto;
- `b_g`, `b_a` sono i **bias**: offset che variano lentamente e vanno stimati, altrimenti l'integrazione delle
  misure deriva molto in fretta.

**Perché la fase statica:** nei primi secondi il drone è fermo a terra con i motori accesi. In quella fase:
- la velocità angolare vera è nulla → la media del giroscopio è il suo **bias** `b_g`;
- l'accelerazione vera è nulla → la media dell'accelerometro indica la **direzione della gravità** nel sistema
  dell'IMU (rollio e beccheggio del drone). Il bias dell'accelerometro non si può separare dalla gravità (sono
  entrambi vettori costanti); si vede solo come differenza tra il modulo misurato e 9.81 m/s².

**Modifiche:**
1. **`src/dataset.py`:** opzione `dataset.load_imu`; legge `imu0/data.csv` (giroscopio e accelerometro a 200 Hz),
   solo nell'intervallo di tempo dei frame selezionati, e i parametri di rumore di `imu0/sensor.yaml`
   (densità di rumore bianco e random walk dei bias, che serviranno ai fattori IMU). Per controllo legge anche i
   bias stimati nel ground truth al primo frame. Nuove chiavi `imu` e `gt_imu_bias` (None per KITTI).
2. **Nuovo `src/imu.py`:**
   - `detect_static_phase`: divide il flusso IMU in finestre di 0.5 s; una finestra è "statica" se la deviazione
     standard del modulo dell'accelerazione è sotto `static_max_acc_std` (0.35 m/s²). La fase statica finisce
     alla prima finestra non statica. Usa solo l'IMU, non il ground truth;
   - `estimate_static_imu_state`: bias del giroscopio, direzione della gravità, rumore misurato da fermo;
   - `report_imu_initialization`: stampa le stime (e, per confronto, i bias del ground truth).
3. **`main.py`:** dopo il caricamento della sequenza, se c'è l'IMU, esegue l'analisi e stampa le righe `[IMU]`.
   L'IMU non entra ancora nel BA: i risultati della pipeline non cambiano.
4. **Config (entrambe le configurazioni EuRoC):** `dataset.load_imu: true` e nuova sezione `imu`
   (`static_window_s`, `static_max_acc_std`).

**Risultati (intera sequenza):**

| | Stima dalla fase statica | Ground truth EuRoC |
|---|---|---|
| Durata fase statica | 2.0 s (400 campioni) dal primo frame | — |
| Bias giroscopio `b_g` [rad/s] | (−0.0023, 0.0231, 0.0833) | (−0.0023, 0.0249, 0.0817) |
| Modulo medio accelerometro | 9.786 m/s² | gravità 9.81 m/s² |
| Bias accelerometro `b_a` [m/s²] | non osservabile da fermo | (−0.024, 0.121, 0.075) |

- Il **bias del giroscopio** stimato coincide con quello del ground truth entro 0.002 rad/s: è circa 0.08 rad/s
  (~5°/s) sull'asse z, quindi senza stimarlo l'integrazione del giroscopio sbaglierebbe di ~50° in 10 s.
- La direzione "su" nel sistema dell'IMU è (0.96, −0.01, −0.27): l'asse x dell'IMU punta quasi verso l'alto
  (il sensore è montato ruotato sul drone).
- Il modulo dell'accelerometro differisce di 0.024 m/s² da 9.81: è la parte del bias dell'accelerometro lungo la
  gravità (il resto del bias non si vede da fermo).
- **Rumore misurato da fermo ≫ rumore di catalogo:** giroscopio 0.013–0.024 rad/s contro 0.0024 (5–10×),
  accelerometro 0.16–0.38 m/s² contro 0.028 (6–13×). La causa sono le **vibrazioni dei motori**, assenti nelle
  prove di laboratorio da cui vengono i valori di catalogo. Conseguenza per i fattori IMU: i parametri di rumore
  di `sensor.yaml` vanno aumentati, altrimenti il BA darebbe troppa fiducia all'IMU.

---

## Passo 15 — Advanced, parte 2: inizializzazione visivo-inerziale (scala metrica)

**Problema:** la traiettoria della pipeline visiva ha due proprietà incompatibili con l'IMU:
- **scala arbitraria** (il monoculare non osserva la scala: le distanze sono in "unità visive");
- **mondo arbitrario** (il sistema W è quello della prima camera, che non sa dov'è il basso).

Prima di aggiungere fattori IMU al BA servono una stima iniziale della scala e delle velocità dei keyframe:
partendo da valori sbagliati il BA visivo-inerziale non converge.

**Preintegrazione IMU** (Forster et al., RSS 2015): le misure IMU (~10–100) tra due keyframe i, j vengono
riassunte in un unico "pacchetto": rotazione `ΔR_ij`, variazione di velocità `Δv_ij` e di posizione `Δp_ij`,
espresse nel sistema del body in i e **senza gravità**. Dipendono solo dalle misure IMU e dai bias, non dallo
stato (posizione, velocità, orientamento) in i: per questo si possono usare sia nell'inizializzazione lineare
sia come fattori nel BA (`gtsam.PreintegratedImuMeasurements`).

**Equazioni** (cinematica tra due keyframe consecutivi distanti Δt):
```
p_j = p_i + v_i Δt + ½ g Δt² + R_WB_i Δp_ij
v_j = v_i + g Δt + R_WB_i Δv_ij
```
- `p_k = s · c_k + R_WC_k · t_CB`: posizione dell'IMU in metri; `c_k` è il centro della camera dalla pipeline
  visiva (in unità visive, moltiplicato per la scala `s`), `t_CB` lo sfasamento metrico camera–IMU (da `T_B_C`);
- le rotazioni `R` vengono dalla visione (affidabile sulle rotazioni), `g` dalla fase statica (passo 14);
- incognite: `s` e le velocità `v_k` di tutti i keyframe. Compaiono **linearmente** → un unico problema ai
  minimi quadrati `A x = b` (schema di VINS-Mono / ORB-SLAM3).

**Controllo di coerenza:** lo stesso sistema viene risolto anche con la gravità come incognita (3 colonne in più):
se i dati sono coerenti, il modulo stimato è ~9.81 m/s², la direzione coincide con quella della fase statica e la
scala è simile.

**Finestra di stima:** solo i primi `imu.vi_init_window_s` secondi di moto (10 s). Il problema assume una sola
scala per tutta la finestra, ma la traiettoria visiva ha una deriva di scala: su tratti lunghi una scala unica
non descrive più la traiettoria. La scala dei tratti successivi verrà corretta dal BA con l'IMU.

**Modifiche:**
1. **`src/imu.py`:**
   - `preintegrate`: preintegrazione GTSAM delle misure tra due istanti, con il bias del giroscopio della fase
     statica (i bordi dell'intervallo sono tagliati esattamente sui timestamp dei keyframe);
   - `visual_inertial_alignment`: costruisce e risolve il sistema lineare (scala e velocità), più la variante con
     gravità incognita;
   - `gravity_alignment_rotation`: rotazione che porta la gravità lungo −z (servirà al passo successivo per
     esprimere tutto in un mondo con l'asse z verso l'alto);
   - `report_vi_alignment`: stampa scala, controllo sulla gravità, velocità; se c'è il ground truth confronta
     la scala con quella dell'allineamento Sim(3) sugli stessi frame (solo verifica).
2. **`main.py`:** dopo la selezione dei keyframe esegue l'inizializzazione e stampa le righe `[VI-init]`.
   Il BA non cambia ancora: i risultati della pipeline restano gli stessi.
3. **Config:** `imu.vi_init_window_s: 10.0`.

**Risultati (FAST+KLT, intera sequenza):**

| | Valore |
|---|---|
| Keyframe usati / durata | 38 keyframe su 14.3 s (fase statica + 10 s di moto) |
| Scala metrica stimata con l'IMU | **0.3024** (1 unità visiva = 0.302 m) |
| Scala dall'allineamento Sim(3) con il ground truth (stessi frame) | 0.3000 |
| **Errore della scala** | **+0.8 %** |
| Residuo RMS del sistema lineare | 0.013 |
| Controllo con gravità incognita | \|g\| = 9.75 m/s², 0.2° dalla gravità della fase statica, scala 0.3112 |
| Velocità dei keyframe | mediana 0.30 m/s, massimo 0.68 m/s |

- La scala metrica è recuperata con un errore inferiore all'1 % usando solo camera e IMU (il ground truth serve
  solo a verificare).
- Lasciando la gravità libera il sistema la ritrova da solo con modulo 9.75 m/s² e direzione a 0.2° da quella
  della fase statica: le misure visive e inerziali sono coerenti tra loro.
- Le velocità stimate sono plausibili per un drone in una stanza (fino a ~0.7 m/s).

---

## Passo 16 — Advanced, parte 3: Bundle Adjustment visivo-inerziale (`src/backend_vi.py`)

**Idea:** aggiungere al BA sui keyframe i **fattori IMU**, come visto a lezione. L'accelerometro misura in metri,
quindi la scala non è più una direzione libera del problema: il BA la stima (e la corregge lungo tutta la
traiettoria, non solo nella finestra dell'inizializzazione).

**1. Cambio di mondo prima del BA** (`to_metric_gravity_world`): pose e punti della ricostruzione visiva vengono
portati nel mondo G **metrico e allineato alla gravità** (asse z verso l'alto):
`x_G = R_G_Wv · (s · x_Wv)` per punti e centri delle camere, `R_C_G = R_C_Wv · R_G_Wvᵀ` per le rotazioni, con `s`
e `R_G_Wv` dall'inizializzazione (passo 15, `gravity_alignment_rotation`). L'imbardata (rotazione attorno alla
verticale) resta arbitraria: non è osservabile.

**2. Variabili per ogni keyframe k:**
- `X(k)`: posa del **body (IMU)** nel mondo, `T_G_B` (non più quella della camera);
- `V(k)`: velocità del body [m/s];
- `B(k)`: bias di accelerometro e giroscopio;
- più i punti 3D della mappa (in metri).

Valori iniziali: pose dalla geometria portate in G (`T_G_B = T_G_C · T_C_B`), velocità per differenze finite
delle posizioni dei keyframe vicini, bias del giroscopio dalla fase statica e bias dell'accelerometro nullo.

**3. Fattori:**
- **proiezione** (come nel BA visivo, Cauchy, solo keyframe): la variabile è la posa del body e il fattore
  applica internamente `body_P_sensor = T_B_C`, così camera e IMU sono legati rigidamente;
- **`CombinedImuFactor`** tra keyframe consecutivi: la preintegrazione delle misure IMU tra i due keyframe
  (`PreintegratedCombinedMeasurements`) vincola rotazione, velocità e posizione relative **in metri**, e permette
  ai bias di variare lentamente da `B(i)` a `B(j)` (random walk);
- **prior sul primo keyframe**: posa (fissa i 4 gradi di libertà non osservabili: posizione e imbardata),
  velocità nulla (il drone parte fermo), bias (giroscopio dalla fase statica, σ 0.01 rad/s; accelerometro
  attorno a 0, σ 0.2 m/s²).

Il prior sulla prima camera del BA visivo non c'è più: la scala ora è fissata dall'IMU.

**4. Rumore dell'IMU:** i valori di `sensor.yaml` (densità di rumore bianco e random walk dei bias) vengono
moltiplicati per `noise_inflation` e `bias_rw_inflation` (10). Nel passo 14 il rumore misurato da fermo era
5–13 volte quello di catalogo per le vibrazioni dei motori: con i valori di catalogo il BA darebbe troppa
fiducia all'IMU rispetto alle immagini.

**5. Uscita:** le pose della camera dei keyframe si ottengono come `T_G_C = T_G_B · T_B_C`; le pose degli altri
frame con lo stesso recupero PnP del BA visivo (passo 8).

**6. Valutazione in SE(3)** (`src/metrics.py`): con una stima metrica l'allineamento al ground truth è **rigido**
(rotazione + traslazione, senza scala), così un errore di scala conta come errore. Si riporta comunque la scala
che sceglierebbe un allineamento Sim(3), come controllo (valore ideale 1). Opzione `alignment` di
`evaluate_trajectories` (`"sim3"` / `"se3"`).

**Modifiche:**
1. nuovo `src/backend_vi.py` (`VisualInertialOptimizer`, `to_metric_gravity_world`); il backend solo visivo
   (`src/backend_gtsam.py`) resta invariato;
2. `src/imu.py`: la funzione `integrate_samples` (integrazione delle misure tra due istanti) è separata da
   `preintegrate`, così la usano sia l'inizializzazione sia i fattori IMU del BA;
3. `src/metrics.py`: allineamento SE(3) (`with_scale=False`), scala Sim(3) riportata come controllo, titoli dei
   grafici aggiornati;
4. `main.py`: con `imu.use_in_ba: true` usa il BA visivo-inerziale e la valutazione SE(3), altrimenti il BA visivo
   e la valutazione Sim(3) come prima;
5. config (entrambe le configurazioni EuRoC): sezione `imu` con `use_in_ba`, `noise_inflation`,
   `bias_rw_inflation`, `prior_acc_bias_sigma`, `prior_gyro_bias_sigma`.

**Risultati (intera sequenza, valutazione SE(3)):**

| | FAST+KLT | SuperPoint+LightGlue |
|---|---|---|
| Scala `[VI-init]` (errore rispetto al GT) | 0.3024 (+0.8 %) | 0.1561 (**+9.0 %**) |
| Iterazioni / tempo LM | 99 / 214 s | 14 (si ferma: lambda massimo) / 124 s |
| Bias acc. stimato all'ultimo keyframe [m/s²] | (0.007, **−0.657**, −0.180) | (0.002, 0.062, −0.022) |
| Bias acc. del ground truth [m/s²] | (−0.024, 0.121, 0.075) | (−0.024, 0.121, 0.075) |
| ATE iniziale (scalata con `[VI-init]`) | 2.44 m, scala Sim(3) 0.477 | 1.40 m, scala Sim(3) 1.082 |
| **ATE dopo VI-BA** | **2.06 m** (5.67 %), scala Sim(3) **0.543** | **1.30 m** (3.56 %), scala Sim(3) **1.158** |
| ATE dopo BA solo visivo (Sim(3), passo 13) | 1.23 m | 1.30 m |

### Criticità: il BA visivo-inerziale non corregge la scala
- Con un BA davvero metrico la scala Sim(3) dovrebbe essere ~1. Invece è 0.54 (FAST+KLT) e 1.16 (SuperPoint): la
  traiettoria ottimizzata è ancora fuori scala, e l'ATE non migliora rispetto al solo visivo (FAST+KLT peggiora).
- **Causa principale: valore iniziale lontano dalla soluzione.** La scala dell'inizializzazione vale per i primi
  ~14 s; a causa della deriva di scala del visivo, nel resto della sequenza la traiettoria iniziale è fuori scala
  anche di un fattore ~2 (scala Sim(3) della traiettoria iniziale 0.477). I fattori IMU partono con residui enormi
  e Levenberg–Marquardt, che è un metodo locale, si ferma in un minimo locale.
- **Il bias dell'accelerometro "assorbe" l'errore:** per FAST+KLT il BA stima −0.66 m/s² sull'asse y, contro 0.12
  del ground truth. Con il random walk dei bias moltiplicato per 10 il bias è libero di cambiare molto tra
  keyframe, e l'ottimizzatore lo usa per spiegare la differenza di scala invece di correggere la scala.
- SuperPoint: l'inizializzazione ha già un errore di scala del 9 % e LM si ferma dopo 14 iterazioni (non riesce a
  ridurre l'errore neanche con lo smorzamento massimo).

---

## Passo 17 — BA visivo-inerziale incrementale (iSAM2) e bias meno liberi

**Diagnosi della criticità del passo 16:** oltre alla scala, la traiettoria visiva deriva anche in **rotazione**
(decine di gradi nella seconda metà della sequenza). Qualunque valore iniziale costruito sull'intera traiettoria
visiva parte quindi lontano dalla soluzione, e un BA batch (metodo locale) si ferma in un minimo sbagliato.
Tentativi scartati: una sola scala per tutta la traiettoria (passo 16) e una scala stimata a tratti su finestre
di 10 s (le stime per finestra presuppongono rotazioni visive corrette, che oltre metà sequenza non lo sono).

**Soluzione (schema standard dell'odometria visivo-inerziale):** costruire il grafo **un keyframe alla volta**,
usando l'IMU per i valori iniziali (`VisualInertialOptimizer.optimize_incremental`):
1. i keyframe della finestra di inizializzazione (dove scala e gravità del passo 15 sono affidabili) vengono
   ottimizzati in batch con Levenberg–Marquardt;
2. ogni keyframe successivo viene aggiunto singolarmente:
   - posa e velocità iniziali sono **previste con l'IMU** (`pim.predict`) a partire dallo stato già ottimizzato
     del keyframe precedente (al massimo 0.5 s prima: con i bias stimati la previsione è precisa). Della
     traiettoria visiva si usano solo le tracce 2D;
   - fattore IMU verso il keyframe precedente e fattori di proiezione per i punti già in mappa;
   - un punto nuovo entra in mappa quando ha `min_track_length` osservazioni nei keyframe: viene triangolato dalle
     pose **metriche correnti** (prima e ultima osservazione) e controllato (davanti alle camere, errore di
     riproiezione < 3 px, parallasse ≥ 1°), poi aggiunto con tutte le sue osservazioni;
   - **iSAM2** (versione incrementale dell'ottimizzazione in GTSAM) aggiorna la soluzione risolvendo solo la parte
     del problema interessata dai nuovi fattori;
3. opzionalmente un LM batch finale sull'intero grafo (`final_batch_iterations`, disattivo per default).

**Accorgimenti:**
- **prior molto debole su ogni punto** (σ = 5 m): non cambia la soluzione, ma evita sistemi lineari indeterminati
  per punti con profondità poco vincolata (iSAM2, a differenza di LM, non ha smorzamento e si fermava con
  `IndeterminateSystemException`); anche nella finestra iniziale un punto entra solo se ha parallasse sufficiente
  (i punti visti solo a drone fermo restano in attesa);
- **random walk dei bias non più gonfiato** (`bias_rw_inflation` 10 → 1): il rumore bianco resta moltiplicato per
  10 (le vibrazioni sono reali), ma i bias veri cambiano lentamente; lasciarli liberi permetteva all'ottimizzatore
  di usarli per "spiegare" l'errore di scala (bias dell'accelerometro −0.66 m/s² nel passo 16);
- nella valutazione la traiettoria "initial" è sempre quella visiva portata in metri dall'inizializzazione, così
  "initial → optimized" confronta stima solo visiva e stima visivo-inerziale.

**Modifiche:**
1. `src/backend_vi.py`: nuovo metodo `optimize_incremental`; `optimize` (batch) resta disponibile;
2. `main.py`: sceglie la modalità con `imu.ba_mode` (`"incremental"` default, `"batch"`);
3. config: `ba_mode`, `bias_rw_inflation: 1.0`, `point_prior_sigma_m`, `triangulation_max_reproj_px`,
   `triangulation_min_angle_deg`, `final_batch_iterations`.
