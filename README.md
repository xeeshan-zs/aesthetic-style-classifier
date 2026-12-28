# Aesthetic Style Classifier

Classifies an image as **cyberpunk**, **dreamy**, **minimalist** or **vintage** and shows a confidence score.
It is a CNN (MobileNetV2, pre-trained on ImageNet) with a small dense neural network on top, served through a Streamlit web app.

## Run it

Needs Python 3.12 (TensorFlow 2.20 does not support 3.14).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501 and upload a JPG, PNG or WEBP image.

Command line instead of the web app: `.\.venv\Scripts\python.exe predict.py`

## Retrain

The dataset is not included. Put images in `style_dataset/<class>/` (one folder each for `cyberpunk`, `dreamy`, `minimalist`, `vintage`), then run `python train.py`. It overwrites the model in `models/`.

## Structure

```
app.py             Streamlit web app
predict.py         Command-line prediction
train.py           Training script
requirements.txt   Pinned dependencies
models/            Trained model (.h5)
docs/              Report, documentation, slides
```

## Docs

- [Project report](docs/Report.pdf)
- [Original documentation](docs/Documentation.pdf)
- [Slides](docs/Slides.pptx)

## Team

Shahmir Hafeez (CS-376), Muneeb Najam (CS-372), Adeel Ahmad (CS-346), Eman Fatima (CS-351)
