# Mushroom image classification experiment

Never use predictions to decide whether to eat a mushroom. A predicted genus cannot establish safety. Grad-CAM highlights image regions associated with a prediction.

In a Python virtual environment run `python -m pip install -r requirements.txt`, then `python -m streamlit run app/app.py`. First use requires network access to Anuraaag17/mushroom-classifier-models on Hugging Face. Checkpoint downloads and inference may fail independently.

src/data_preprocessing.py targets the maysee/mushrooms-classification-common-genuss-images Kaggle dataset and describes a stratified 70/15/15 image split. Local data can also be supplied. outputs/efficientnet_b2_eval_metrics.json reports 86.51% accuracy for efficientnet_b2_final.pth. The hosted file is named efficientnet_b2_best.pth. Without a matching digest and split manifest, that historical result cannot be attributed to the hosted model. Similar images across splits remain a concern.
