# 📦 ICRA 2026 Held-Object Segmentation — Inventar Datoteka

Izgubio si kod? Evo što trebau:

## 🔥 Gdje početi?

**Ako trebaš odmah:**
1. Otvori `QUICKSTART.md` → 5-minutni setup
2. Preuzmi: `mobilesam_held_object_test_v4.py` + `held_object_segmenter.py`
3. Instaliraj: `pip install -r requirements.txt`
4. Preuzmite modele (vidiš `QUICKSTART.md`)
5. Pokreni: `python3 mobilesam_held_object_test_v4.py`

**Ako trebaš razumjeti:**
1. `held_object_segmentation_writeup.md` — kako algoritam radi
2. `SETUP_INSTRUCTIONS_HR.md` — detalje za svaki setup

---

## 📄 Python Datoteke

### **mobilesam_held_object_test_v4.py** ⭐ GLAVNI
- Standalone test script — najjednostavnije za pokrenuti
- Koristi: RealSense D455 kamera + MediaPipe + MobileSAM
- Nema ROS-a, samo OpenCV vizuelni output
- Sprema snapshots (`s` tipka) za debug
- **Koristi OVO prvi za testiranje**

### **held_object_segmenter.py**
- Reusable klasa: `HeldObjectSegmenter`
- Backend-agnostic — možeš zamijeniti MobileSAM s SAM 2 kasnije
- Javni API: `__init__()`, `set_image()`, `predict()`
- Vraća: `object_mask`, `hand_mask`, `bbox`, `score`, `object_prompts`
- **Koristi se u drugim skriptama i ROS nodu**

### **held_object_segmentation_node.py**
- ROS 2 node verzija
- Koristi: `HeldObjectSegmenter` + MediaPipe + RealSense
- Objavljuje ROS topics: `/held_object/mask`, `/held_object/hand_mask`, `/held_object/centre_point_3d`, `/held_object/hand_grip_bbox_3d`
- Trebaju ti ROS 2 instalacija + `held_object_segmenter.py` u path-u
- **Za robotiku nakon što je test gotov**

---

## 📖 Dokumentacija

### **QUICKSTART.md** (Čitaj PRVI!)
- 5-minutni setup bez detaljnih objašnjavanja
- Naredbe copy-paste
- Česti problemi + brza rješenja

### **SETUP_INSTRUCTIONS_HR.md** (Detaljan)
- Detaljni setup sa svim verzijama (CPU test, klasa, ROS 2)
- Gdje skinuti modele (direktni linkovi)
- Struktura projekta
- Performance očekivanja
- Dugo (ali svaki dio je jasna uputa)

### **held_object_segmentation_writeup.md** (Teorija)
- Objašnjenje algoritma (zašto ring sampling, zašto MobileSAM umjesto VLM)
- Vizuelne legende (što znače boje)
- Integracijska arhitektura
- Failure modes — što ne radi

### **requirements.txt**
- Sve Python biblioteke za `pip install -r requirements.txt`
- Nije u njemu MobileSAM jer ide s `git+https://...`

### **INDEX.md** (OVO!)
- Što je što, gdje što početi

---

## 🎯 Gdje su Modeli?

**Trebam skinuti:**

1. **hand_landmarker.task** (MediaPipe)
   - Za download: `https://storage.googleapis.com/mediapipe-tasks/python/hand_landmarker.task`
   - Gdje: `~/icra2026_project/models/hand_landmarker.task` ili tvoja putanja

2. **mobile_sam.pt** (MobileSAM)
   - Za download: `https://github.com/ChaoningZhang/MobileSAM/releases/download/v1/mobile_sam.pt`
   - Gdje: `~/icra2026_project/models/mobile_sam.pt` ili tvoja putanja

**Starei lokacije (ako ih još imaš):**
- `/home/vex/Documents/seminar/icra_rgmc2026/handover-hand-detection-rgbd/models/hand_landmarker.task`
- `/home/vex/Documents/seminar/icra_rgmc2026/mobile_sam.pt`

Ako su tamo, koristi te putnje. Ako nisu — slijedi QUICKSTART.md.

---

## 📋 Što trebau za što?

### Trebau samo CPU test (bez ROS-a)?
✅ `mobilesam_held_object_test_v4.py`
✅ `held_object_segmenter.py` (kao dependency)
✅ `requirements.txt`
✅ `QUICKSTART.md`

### Trebau programski pristup (klasa)?
✅ `held_object_segmenter.py`
✅ Ostatak kao gore

### Trebau ROS 2 node?
✅ `held_object_segmentation_node.py`
✅ `held_object_segmenter.py`
✅ ROS 2 instalacija (vidiš `SETUP_INSTRUCTIONS_HR.md` verzija 3)
✅ Ostatak kao gore

### Trebau razumjeti algoritam?
✅ `held_object_segmentation_writeup.md`
✅ Vidiš dijagrame u njemu

---

## 🔄 Git Verzije (Arhivske — ne trebaju)

U `/mnt/user-data/outputs/` su i:
- `mobilesam_held_object_test_v1.py` (stara verzija)
- `mobilesam_held_object_test_v2.py` (stara verzija)
- `mobilesam_held_object_test_v3.py` (stara verzija)

**Koristi SAMO v4.** (v3 je imala bug sa bleeding_guard-om koji je odbijao legitimne maske.)

---

## ⚙️ Kako se sve povezuje?

```
┌─────────────────────────────────┐
│   RealSense D455 kamera         │
└──────────────┬──────────────────┘
               │ RGB slika
               ▼
┌─────────────────────────────────┐
│   MediaPipe Hand Landmarks      │  ← 21 ključne točke
│   (hand_landmarker.task)        │
└──────────────┬──────────────────┘
               │ 21 točke
               ▼
┌─────────────────────────────────┐
│   HeldObjectSegmenter           │  ← NAŠA klasa
│   (mobilesam_held_object_test)  │  │   koristi MobileSAM
└──────────────┬──────────────────┘  │   engine
               │ object_mask,        │   poziva
               │ hand_mask,          │   
               │ bbox,               │
               │ score,              │
               │ prompts             │
               ▼
         ┌─────────────┐
         │ Output      │  ← 2D maske (kao pred)
         │ Downstream  │   (widest slice, 3D bbox, itd...)
         │ Pipeline    │
         └─────────────┘
```

**Datoteke:**
- `mobilesam_held_object_test_v4.py` → koristi sve gore + OpenCV (vizuelni output)
- `held_object_segmenter.py` → implementira `HeldObjectSegmenter` klasu
- `held_object_segmentation_node.py` → koristi klasu u ROS 2 nodu

---

## ✅ Checklist

Trebam sve ove datoteke:

- [ ] `mobilesam_held_object_test_v4.py` ← КОПИЈ OVaj
- [ ] `held_object_segmenter.py` ← KOPIJ ovaj
- [ ] `held_object_segmentation_node.py` ← KOPIJ (ako trebaš ROS)
- [ ] `held_object_segmentation_writeup.md` ← KOPIJ (za razumijevanje)
- [ ] `requirements.txt` ← KOPIJ
- [ ] `QUICKSTART.md` ← ČITAJ
- [ ] `SETUP_INSTRUCTIONS_HR.md` ← ČITAJ (ako trebaju detaljи)
- [ ] `pipeline_dvostupanjski_sam.svg` ← Za prezentaciju (samo vizual)

---

## 🎯 Sljedeći koraci

1. **Odmah:** Otvori `QUICKSTART.md` → slijedi 5 koraka
2. **Testiraj:** `python3 mobilesam_held_object_test_v4.py` s kamerom
3. **Razumij:** Čitaj `held_object_segmentation_writeup.md`
4. **Proširi:** Ako trebaju ROS ili GPU — slijedi `SETUP_INSTRUCTIONS_HR.md` verzija 2/3

---

**Svi datoteke su u `/mnt/user-data/outputs/` — možeš ih preuzeti odatle. 🚀**
