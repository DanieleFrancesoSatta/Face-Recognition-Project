🔒 Face Recognition System & Performance Analysis

Questo repository ospita un sistema completo di riconoscimento facciale sviluppato come progetto universitario per il corso di Digital Security.

Oltre all'implementazione della pipeline biometrica standard, il progetto si distingue per una profonda analisi delle prestazioni del sistema, valutando metriche critiche come FMR, FNMR ed EER attraverso test rigorosi su dataset "Gallery" e "Probe".


🎯 Obiettivi del Progetto

Sistema End-to-End: Creare un sistema biometrico funzionante in grado di rilevare, allineare e riconoscere volti partendo da immagini grezze.

Ottimizzazione: Implementare il multiprocessing per gestire grandi moli di dati e ridurre drasticamente i tempi di esecuzione.

Analisi Metrica: Generare grafici e statistiche avanzate per valutare l'affidabilità del sistema (es. curve CMC, EER) al variare delle soglie di distanza.

🛠 Tecnologie Utilizzate

Il progetto è sviluppato in Python e integra diverse librerie specializzate per la Computer Vision e l'analisi dati:

-MTCNN (Multi-task Cascaded Convolutional Networks): Utilizzata per un rilevamento dei volti (Face Detection) robusto e preciso, superiore ai metodi tradizionali basati su Haar Cascades.

-Face_recognition: Libreria stato dell'arte per l'estrazione delle feature (vettori di embedding a 128 dimensioni) e il calcolo delle similarità.

-OpenCV (cv2): Per la manipolazione, il caricamento e il pre-processing delle immagini.

-NumPy: Per operazioni matriciali efficienti e la gestione dei dati vettoriali.

-Multiprocessing: Modulo nativo di Python utilizzato per parallelizzare le operazioni CPU-intensive.

⚙️ Pipeline di Riconoscimento

Il flusso di lavoro segue un approccio a stadi successivi ("Cascaded Structure"):

Face Detection & Alignment (MTCNN):
L'immagine attraversa tre reti neurali in cascata per raffinare progressivamente la rilevazione:

PNet (Proposal Network): Scansiona l'immagine a varie scale per generare finestre candidate.

RNet (Refinement Network): Filtra le proposte scartando i falsi positivi.

ONet (Output Network): Localizza con precisione i punti chiave del volto (occhi, naso, bocca) per l'allineamento.

Preprocessing: Esecuzione di ritaglio (cropping) e rotazione basata sulla posizione degli occhi per normalizzare l'input visivo.

Feature Extraction: Generazione degli embeddings (vettori numerici univoci) per ogni volto nella "Gallery" (soggetti noti) e nella "Probe" (soggetti da testare).

Matching: Calcolo della Distanza Euclidea tra i vettori per determinare la similarità e identificare il soggetto.

📊 Analisi delle Performance

Una parte fondamentale del progetto è l'analisi quantitativa dell'accuratezza del sistema, documentata tramite notebook Jupyter:

Metriche Chiave

-FMR (False Match Rate): La frequenza con cui il sistema accetta erroneamente un impostore.

-FNMR (False Non-Match Rate): La frequenza con cui il sistema rifiuta erroneamente un utente legittimo.

-EER (Equal Error Rate): Il punto di equilibrio in cui FMR e FNMR si intersecano. Un EER più basso indica prestazioni migliori del sistema.

Grafici Generati

-Curve FMR vs FNMR: Analisi del trade-off tra sicurezza e usabilità al variare della soglia (threshold).

-Curva CMC (Cumulative Match Characteristic): Valuta la capacità di identificazione (Rank-1, Rank-k accuracy), mostrando la probabilità che il soggetto corretto appaia nei primi k risultati.



📂 Struttura del Repository

├── Code/                       # Script Python modulari
│   ├── crop_and_rotate.py      # Implementazione MTCNN per pre-processing
│   ├── create_embeddings.py    # Generazione vettori con face_recognition
│   ├── compare.py              # Logica di matching e calcolo distanze
│   └── discard_imgs.py         # Pulizia del dataset
├── Gallery/                    # Dataset soggetti noti (Raw Images)
├── Probe/                      # Dataset per test di riconoscimento (Raw Images)
├── imgs_cropped_and_aligned/   # Immagini processate pronte per l'analisi
├── Memory/                       # Script Python modulari
│   ├── embeddings.json             # Database vettoriale serializzato (Gallery)
│   ├── probe_embedding.json        # Database vettoriale serializzato (Probe)
│   ├── distance.json               # Output grezzo delle comparazioni
├── test..ipynb                 # Notebook Jupyter per generazione grafici e demo


 Installazione e Utilizzo

Clona il repository e installa le dipendenze:

git clone [https://github.com/tuo-username/face-recognition.git](https://github.com/tuo-username/face-recognition.git)
cd face-recognition
pip install -r requirements.txt


Esegui la pipeline:
Seguire l'ordine degli script nella cartella Code/ per riprodurre l'intero processo:

python Code/crop_and_rotate.py    # Step 1: Preprocessing
python Code/create_embeddings.py  # Step 2: Feature Extraction
python Code/compare.py            # Step 3: Matching


Visualizza i Risultati:
Avviare il notebook per vedere i grafici delle performance:

jupyter notebook test..ipynb


👨‍💻 Autore

Daniele Francesco Satta

Progetto accademico - Corso di Digital Security