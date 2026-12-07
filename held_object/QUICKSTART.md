# ⚡ QUICKSTART (5 minuta)

## Za odmah početi bez ROS-a

### 1. Preuzmi sve datoteke iz `/mnt/user-data/outputs/`

Trebau ti 4 Python datoteke:
```
mobilesam_held_object_test_v4.py     ← GLAVNI TEST SCRIPT
held_object_segmenter.py             ← Pomoćna klasa
held_object_segmentation_node.py      ← Za ROS (opciono)
held_object_segmentation_writeup.md   ← Dokumentacija
requirements.txt                      ← Biblioteke
SETUP_INSTRUCTIONS_HR.md              ← Detaljne upute
```

### 2. Skraćeni setup (3 minuta)

```bash
# Kreiraj folder
mkdir ~/icra2026_project
cd ~/icra2026_project

# Virtualna okolina
python3 -m venv venv
source venv/bin/activate

# Instaliraj sve
pip install -r held_object/requirements.txt   # uključuje MobileSAM i CPU torch

# Preuzmite modele (1-2 minuta)
mkdir models
wget https://storage.googleapis.com/mediapipe-tasks/python/hand_landmarker.task \
     -O models/hand_landmarker.task
wget https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt \
     -O models/mobile_sam.pt
```

### 3. Putanje do modela

Ne treba ništa editati: skripta traži modele u `models/` u rootu repoa
(`models/hand_landmarker.task`, `models/mobile_sam.pt`).
Druge putanje: `--hand-model PUTANJA --sam-ckpt PUTANJA`.

> Napomena: link `releases/download/v1/mobile_sam.pt` vraća 404. Koristi:
> `wget https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt -O models/mobile_sam.pt`

### 4. Pokreni! (1 minuta)

```bash
source venv/bin/activate
python3 held_object/mobilesam_held_object_test_v4.py                       # ugrađena web kamera (default)
python3 held_object/mobilesam_held_object_test_v4.py --cam-index 1 --mirror # druga kamera, zrcaljeno
python3 held_object/mobilesam_held_object_test_v4.py --camera realsense    # RealSense (pip install pyrealsense2)
```

Trebao bi vidjeti video s narančastim (ruka), magenta (objekt), zelenim točkama (ring prompts) i bijelim točkama (landmarks).

**Tipke:**
- `s` → spremi snapshot
- `q` → izlaz

---

## 📌 Ako nešto ne radi

### "No module named mobile_sam"
```bash
pip install git+https://github.com/ChaoningZhang/MobileSAM.git --upgrade
```

### "Cannot connect to RealSense"
```bash
# Provjeri je li kamera vidljiva
lsusb | grep -i realsense

# Ili testiraj s mp4 datotekom umjesto kamere:
# (trebao bi koristiti cv2.VideoCapture("video.mp4") umjesto rs.pipeline())
```

### "FileNotFoundError: hand_landmarker.task"
Provjeri da li su modeli stvarno preuzeti:
```bash
ls -lh ~/icra2026_project/models/
```

Trebale bi biti 2 datoteke, minimalno 50 MB zajedno.

---

## 🎯 Što testirati

Zadrži u ruci:
1. **Čašu / bocu** → trebala bi biti magenta
2. **Knjiga** → trebala bi biti magenta  
3. **Banana** → trebala bi biti magenta

Ako nemaš kamera / ne detektira ruku:
- Osiguraj dobar osvjetljenje
- Ruka mora biti u kadru
- Pokuša s drugačije udaljenosti (30-60 cm od kamere)

---

## 🚀 Dalje

Kad je test funkcionalan:
- Čitaj `SETUP_INSTRUCTIONS_HR.md` za detaljne upute
- Čitaj `held_object_segmentation_writeup.md` za algoritamske detalje
- Ako trebaš ROS, pogledaj verziju 3 u SETUP_INSTRUCTIONS_HR.md

**Sretno! 🎉**
