# 🔒 Face Recognition System & Performance Analysis

Questo repository ospita un sistema completo di riconoscimento facciale sviluppato come progetto universitario per il corso di **Digital Security**.

Oltre all'implementazione della pipeline biometrica standard, il progetto include un'analisi avanzata delle prestazioni tramite metriche come **FMR**, **FNMR** ed **EER**, valutate su dataset separati *Gallery* e *Probe*.

---

## 🎯 Obiettivi del Progetto

* **Sistema End-to-End**: Creare un sistema biometrico in grado di rilevare, allineare e riconoscere volti partendo da immagini grezze.
* **Ottimizzazione**: Utilizzare *multiprocessing* per velocizzare il processamento di dataset di grandi dimensioni.
* **Analisi Metrica**: Generare grafici e statistiche avanzate (ROC, CMC, EER) per valutare l'affidabilità del sistema al variare delle soglie di decisione.

---

## 🛠 Tecnologie Utilizzate

Il progetto utilizza Python e librerie specializzate per Computer Vision e analisi dei dati:

* **MTCNN** – rete neurale in cascata per il Face Detection e l'estrazione dei landmarks facciali.
* **face_recognition** – libreria state-of-the-art per l’estrazione dei **128-D embeddings** e la misura della similarità.
* **OpenCV (cv2)** – caricamento, manipolazione ed elaborazione immagini.
* **NumPy** – operazioni vettoriali e matriciali.
* **Multiprocessing** – parallelizzazione delle operazioni CPU-intensive.

---

## ⚙️ Pipeline di Riconoscimento

La pipeline segue una struttura a blocchi (*cascaded processing*):

### 1. Face Detection & Alignment (MTCNN)

L'immagine viene analizzata tramite 3 reti neurali:

* **P-Net (Proposal Network)** — genera regioni candidate a contenere un volto.
* **R-Net (Refinement Network)** — elimina falsi positivi e raffina i bounding box.
* **O-Net (Output Network)** — produce bounding box definitivi e landmarks (occhi, naso, bocca).

Questi landmarks vengono utilizzati per **cropping** e **rotazione** del volto per ottenere immagini allineate.

---

### 2. Preprocessing

* Ritaglio dell’area facciale
* Rotazione basata sugli occhi
* Ridimensionamento
* Normalizzazione del formato dell’immagine

---

### 3. Feature Extraction

Generazione dei **128-D embeddings** per ogni volto contenuto:

* nella **Gallery** (identità note)
* nella **Probe** (immagini di test)

---

### 4. Matching

Calcolo della **distanza euclidea** tra il vettore di una probe e tutti i vettori della gallery.

Distanze minori indicano maggiore similarità.

---

## 📊 Analisi delle Performance

L’analisi delle performance viene eseguita tramite un **Jupyter Notebook** dedicato.

### Metriche Chiave

* **FMR — False Match Rate**: frequenza con cui il sistema accetta erroneamente un impostore.
* **FNMR — False Non-Match Rate**: frequenza con cui il sistema rifiuta un utente legittimo.
* **EER — Equal Error Rate**: punto in cui FMR e FNMR si intersecano (più basso → più preciso).

---

### Grafici Generati

* **FMR vs FNMR Curve** — analisi della soglia e del compromesso tra sicurezza e usabilità.
* **CMC Curve (Cumulative Match Characteristic)** — valutazione Rank-k accuracy.

---

## 📂 Struttura del Repository

```
├── Code/                       # Script Python modulari
│   ├── crop_and_rotate.py      # Pre-processing con MTCNN
│   ├── create_embeddings.py    # Generazione embeddings
│   ├── compare.py              # Matching e calcolo distanze
│   └── discard_imgs.py         # Pulizia dataset
│
├── Gallery/                    # Dataset soggetti noti (raw images)
├── Probe/                      # Dataset per test (raw images)
├── imgs_cropped_and_aligned/   # Immagini preprocessate
│
├── Memory/
│   ├── embeddings.json         # Embeddings della gallery
│   ├── probe_embedding.json    # Embeddings della probe
│   └── distance.json           # Tutte le comparazioni
│
├── test.ipynb                  # Notebook per demo e grafici
└── README.md
```

---

## 🧩 Installazione e Utilizzo

### 1. Clona il repository

```
git clone https://github.com/tuo-username/Face-Recognition.git
cd Face-Recognition
```

### 2. Installa le dipendenze

```
pip install -r requirements.txt
```

### 3. Esegui la pipeline completa

```
python Code/crop_and_rotate.py      # Step 1: Preprocessing
python Code/create_embeddings.py    # Step 2: Feature Extraction
python Code/compare.py              # Step 3: Matching
```

### 4. Visualizza i risultati

```
jupyter notebook test.ipynb
```

---

## 👨‍💻 Autore

**Daniele Francesco Satta**
Progetto accademico — Corso di Digital Security
Università degli Studi di Sassari (UNISS)
