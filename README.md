# 🌀 Vortex

**Encrypted image steganography + steganalysis toolkit**
Information Security project – FAST-NU Lahore
Group: Shobaan Mohsin (23L-3009), Abdul Rafay (23L-3063), Rana Daniyal (23L-3057)
Advisor: Sarah Abid Khan

Vortex hides encrypted messages (or small files) inside ordinary images. It can also check
whether an image is hiding data.

```
message ──► AES-256-GCM encrypt ──► LSB embed ──► stego image (PNG)
stego image ──► LSB extract ──► AES-256-GCM decrypt + verify ──► message
any image ──► Chi-square + RS analysis + ML classifier ──► "clean" or "stego"
```

---

## 1. Setup

You need Python 3.10 or newer.

```bash
cd vortex
python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

Check that everything works:

```bash
pytest -q          # should say: 14 passed
```

## 2. Run the web app

```bash
streamlit run app.py
```

This opens a page in your browser with 4 tabs:

| Tab | What it does |
|---|---|
| 🔒 Hide | Upload a cover image, type a message or choose a file, set a password, then download the stego PNG. It shows PSNR, SSIM, how much capacity you used, and which pixels changed. |
| 🔓 Recover | Upload the stego image and enter the password to get the message back. Wrong password or a changed image gives an error. |
| 🔍 Scan | Runs the chi-square attack, RS analysis and the ML model, then gives a verdict. It also shows the chi-square curve and the LSB plane. |
| ℹ️ About | A short explanation and the trained model's accuracy. |

Try it with the files in `samples/`:
- `stego_text_password_abc.png` → Recover with password `abc`
- `stego_heavy_for_scan_demo.png` → Scan (50% of capacity is used, so all 3 tests flag it)
- `astronaut.png`, `coffee.png`, `camera_gray.png` → clean covers

## 3. Command line (optional)

```bash
python -m vortex.cli capacity samples/coffee.png
python -m vortex.cli hide samples/coffee.png out.png --text "meet at 5" -p mypass
python -m vortex.cli hide samples/coffee.png out.png --file notes.pdf -p mypass
python -m vortex.cli reveal out.png -p mypass
python -m vortex.cli scan out.png
```

Add `--sequential` to `hide` and `reveal` to use normal pixel order instead of random
order. This is useful for showing how the chi-square attack catches sequential hiding.

## 4. Training the detector and running experiments (BOSSbase)

The repo has a **demo model** that was trained on small patches from scikit-image
sample photos, so the app works right away. **For your report, retrain on BOSSbase.**

### 4.1 Get BOSSbase 1.01
Download `BOSSbase_1.01.zip` (10,000 grayscale 512×512 `.pgm` images, about 1.3 GB) from
the Binghamton DDE lab download page: <http://dde.binghamton.edu/download/>.
If that link has moved, search for "BOSSbase 1.01 download". Unzip it to:

```
vortex/data/BOSSbase_1.01/*.pgm
```

### 4.2 Train
```bash
python scripts/train_detector.py --images data/BOSSbase_1.01 --limit 2000 --size 256
```
- Uses 2,000 random images, centre-cropped to 256×256 (cropping keeps the natural noise,
  resizing would remove it).
- Each image makes 1 clean sample and 4 stego samples (rates 0.05, 0.1, 0.2, 0.4 bpp).
- The split is 70% train / 30% test **by image**, so one picture is never in both sets.
- It saves `models/detector.joblib` and prints test accuracy and AUC.
- Time: about 5–10 minutes on a normal laptop. Features are cached in `cache/`, so
  running it again is fast.
- Other models: `--model rf` (random forest) or `--model gb` (gradient boosting).

### 4.3 Evaluate (Goal 5 of the proposal)
```bash
python scripts/evaluate.py --images data/BOSSbase_1.01 --limit 600 --size 256
```
It only uses the held-out test images, then writes these to `results/`:

| File | Content |
|---|---|
| `distortion.csv/.png` | PSNR and SSIM vs embedding rate |
| `detection.csv`, `detection_vs_rate.png` | accuracy and AUC of chi-square (sequential), chi-square (random), RS and ML vs rate |
| `ml_roc.png` | ROC curves of the ML detector |
| `jpeg_robustness.csv/.png` | does the message survive JPEG at quality 100/95/90/75/50? |
| `results.md` | all tables in one file, ready to copy into the report |

The `results/` folder in this zip has the **demo** run (1,227 patches of 64×64). Numbers
on BOSSbase will be different. Use those numbers in your report.

### Quick demo without BOSSbase
```bash
python scripts/make_demo_dataset.py --out data/demo --size 64
python scripts/train_detector.py --images data/demo --size 0 --limit 5000
python scripts/evaluate.py --images data/demo --size 0
```

## 5. Project structure

```
vortex/
├── app.py                      Streamlit web interface          (Goal 4)
├── vortex/
│   ├── crypto.py               scrypt key + AES-256-GCM          (Goal 1)
│   ├── stego.py                LSB embed/extract, random order   (Goal 2)
│   ├── detection.py            Chi-square attack + RS analysis   (Goal 3)
│   ├── features.py             SPAM features for ML              (Goal 3)
│   ├── detector.py             SVM / RF / GB classifier          (Goal 3)
│   ├── metrics.py              PSNR, SSIM                        (Goal 5)
│   ├── core.py                 joins everything: hide / reveal / scan
│   ├── dataset.py              loads image folders (BOSSbase)
│   └── cli.py                  command-line tool
├── scripts/
│   ├── train_detector.py       train + save the ML model
│   ├── evaluate.py             all experiments, charts, tables   (Goal 5)
│   ├── make_demo_dataset.py    small offline dataset for testing
│   └── common.py               shared helpers
├── tests/test_vortex.py        14 unit tests
├── models/detector.joblib      demo-trained model
├── results/                    demo results
└── samples/                    example images
```

## 6. How each part works (for the report / viva)

### Crypto layer (`crypto.py`)
- **Key:** `scrypt(password, random 16-byte salt)` gives a 256-bit key. Scrypt is slow
  on purpose, so guessing passwords is expensive.
- **Encryption:** AES-256-GCM with a random 12-byte nonce. GCM gives a 16-byte tag. If even
  one bit of the data changes, decryption fails, so this is the tamper detection.
- **Blob format:** `"VTX1" | salt(16) | nonce(12) | ciphertext | tag(16)`. The header is
  also authenticated (it is passed as associated data).
- Encryption adds 48 bytes, plus 3 bytes and the file name for the payload header.

### Embedding (`stego.py`)
- 1 bit is stored in the lowest bit of each channel value. Capacity = (pixels × channels − 32) / 8 bytes.
- The first 32 bits store the data length.
- **Random order:** the password goes through PBKDF2 to make a seed, and the seed shuffles
  the pixel positions. Without the password you don't know where the bits are.
- Each value changes by at most ±1. At 100% capacity PSNR is still about 51 dB
  (anything above 40 dB is invisible to the eye).

### Chi-square attack (`detection.py`)
Writing random bits into LSBs makes the counts of value pairs (2k, 2k+1) become nearly
equal. The test measures this. A p-value near 1 means "probably stego". We scan growing
parts of the image. **Sequential** hiding shows high p at the start, then a drop where
the data ends. With **random order** the changes are spread out, so the test only works
when almost the whole image is used.

### RS analysis (`detection.py`)
Splits pixels into groups of 4 and checks how "smooth" each group is after two kinds of
LSB flipping (Regular vs Singular groups). It solves a quadratic equation to **estimate
the embedding rate**. It works for random order too.

### ML detector (`features.py`, `detector.py`)
- **SPAM features** (162): differences between neighbouring pixels → Markov transition
  probabilities. Plus the RS estimate and the chi-square p-value, for 164 features in total.
- **Model:** StandardScaler + SVM (RBF kernel), with probabilities from calibration.

## 7. Expected findings (what to write in the report)

1. **Distortion is tiny.** PSNR is above 50 dB and SSIM is above 0.99 even at full capacity.
2. **Chi-square** detects sequential embedding well, but random-order embedding only at
   high rates. This shows why random order helps.
3. **RS and ML** detect random-order embedding, and accuracy goes up with the embedding rate.
   At very low rates (≤ 0.05 bpp) they are close to guessing. **So: hide less data = safer.**
4. **JPEG destroys LSB data.** Even quality 100 flips about 9% of LSBs, and quality ≤ 95
   flips about 50% (random). AES-GCM then refuses the message, which is correct and shows
   the integrity check works. That's why the output is always PNG.

Demo results (64×64 patches, so lower than BOSSbase 256×256 will give):

| rate (bpp) | Chi-sq seq | Chi-sq random | RS | ML (SVM) |
|---|---|---|---|---|
| 0.05 | 0.66 | 0.51 | 0.67 | 0.60 |
| 0.1 | 0.67 | 0.51 | 0.79 | 0.75 |
| 0.2 | 0.67 | 0.56 | 0.84 | 0.84 |
| 0.4 | 0.67 | 0.59 | 0.85 | 0.91 |
| 1.0 | 0.75 | 0.75 | 0.86 | 0.97 |

## 8. Limitations / out of scope
- Only lossless still images (PNG, BMP, PGM, TIFF). No JPEG-domain hiding, audio or video.
- LSB replacement is a simple method. Modern adaptive methods (e.g. HUGO, WOW) are harder
  to detect, but they are out of scope.
- The ML detector is lightweight (SPAM + SVM). Deep CNN detectors (e.g. SRNet) would be
  stronger, but they are out of scope.
- A prototype, not hardened for production.

## 9. References
1. A. Westfeld and A. Pfitzmann, "Attacks on Steganographic Systems," Information Hiding, 1999.
2. J. Fridrich, M. Goljan, R. Du, "Reliable Detection of LSB Steganography in Color and Grayscale Images," ACM MM&Sec, 2001.
3. M. Dworkin, "Recommendation for Block Cipher Modes of Operation: GCM and GMAC," NIST SP 800-38D, 2007.
4. P. Bas, T. Filler, T. Pevný, "Break Our Steganographic System: The Ins and Outs of Organizing BOSS," Information Hiding, 2011.
5. T. Pevný, P. Bas, J. Fridrich, "Steganalysis by Subtractive Pixel Adjacency Matrix," IEEE TIFS, 2010. *(SPAM features: add this to your reference list)*
6. C. Percival, "Stronger Key Derivation via Sequential Memory-Hard Functions" (scrypt), 2009.
