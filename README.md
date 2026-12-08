# Speech Emotion Recognition on AESDD

Speaker-independent classification of emotional speech into five emotions (anger, disgust, fear, happiness and sadness) using the Acted Emotional Speech Dynamic Database (AESDD), a set of Greek acted speech recordings.

**Team:** Devin, Tristan and Farren (equal contributions)
Built as the course project for IT1244 at the National University of Singapore.

## Results

Every result is **speaker-independent**: we use leave-one-speaker-out cross-validation (6 folds), so a clip is only ever predicted by a model that never heard its speaker. All tuning happens in an inner cross-validation over the training speakers only.

| Model | Features | Accuracy | Macro-F1 |
|---|---|---|---|
| 1. Baseline | 88 eGeMAPS acoustic features, ANOVA feature selection, logistic regression | 60.3% | 0.599 |
| 2. Cascade | Model 1, plus pairwise "specialist" classifiers when the top two emotions are within 0.10 probability | 61.9% | 0.613 |
| 3. wav2vec 2.0 + cascade | Frozen `facebook/wav2vec2-base` layer-6 embeddings, PCA, logistic regression, plus the cascade | **82.8%** | **0.826** |

For reference, chance is 20% (5 balanced classes), and human listeners score about 74% on AESDD (Vryzas et al., 2018).

### Other findings

- **Self-supervised speech embeddings beat hand-crafted features by a wide margin.** wav2vec 2.0 was never trained on emotion labels, yet it outperforms eGeMAPS by about 22 points.
- **Per-speaker normalisation matters.** Without it, Model 1 falls from 60.3% to 47.8%, because the model starts learning *whose* voice it is rather than the emotion. Normalising a new speaker from just 20 unlabelled clips recovers most of the gap (56.6%).
- **The cascade helps only a little.** Most remaining errors are *confident* mistakes, which a confidence-triggered cascade cannot reach.
- **Sanity checks.** A label-shuffle test drops accuracy to chance (23.8%), and reruns reproduce identical predictions.

## Repository contents

| Path | Description |
|---|---|
| `speech_emotion_recognition.ipynb` | Full pipeline: data loading, feature extraction, normalisation, the three models, visualisations, sanity checks and final models |
| `features/egemaps_features.csv` | Cached eGeMAPS features (604 clips × 88 features), so Models 1 and 2 run without the audio |
| `requirements.txt` | Python packages used |

## How to run

The audio is **not** included in this repo. Request the AESDD dataset from its authors and place it in a `data/` folder with the sub-folders `anger/`, `disgust/`, `fear/`, `happiness/` and `sadness/`.

**Google Colab:** upload this folder to Google Drive as `MyDrive/IT1244_SER` with `data/` inside it, open the notebook and choose **Runtime → Run all**. You can change the location in the configuration cell (section 0.3).

**Locally:** run `pip install -r requirements.txt`, put `data/` next to the notebook and run all cells.

Flags in the configuration cell control which parts run. For example, `RUN_WAV2VEC = False` runs only Models 1 and 2 from the cached features. The whole notebook takes about 7 minutes from raw audio on a 4-core CPU.

## Key references

- Eyben et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing.*
- Vryzas et al. (2018). Speech emotion recognition for performance interaction. *Journal of the Audio Engineering Society.* (AESDD)
- Baevski et al. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *NeurIPS.*
- Pepino, Riera & Ferrer (2021). Emotion recognition from speech using wav2vec 2.0 embeddings. *Interspeech.*

The full reference list is at the top of the notebook.
