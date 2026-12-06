# Implementation guide

| Notebook or script | Inputs and purpose |
| --- | --- |
| [summary.py](summary.py) | The GitHub entry point uses only numeric features and published summary scores. |
| [MLProject_AudioPhishing.ipynb](MLProject_AudioPhishing.ipynb) | The main transcript notebook handles data preparation, TF-IDF, random forest, KNN and decision trees. Run in a private working folder. |
| [classify_calls.py](classify_calls.py) | Separate reconstruction of the feedforward classifier. Use a CSV with label 0 or 1 and a text, transcript, cleaned_text or audio_path field. |
| [URLPhishing.ipynb](URLPhishing.ipynb) | Original URL feature checks, classifier comparisons and diagnostic plots. Run from this directory. |
| [TextPhishing.ipynb](TextPhishing.ipynb) and [GroupTextModels.ipynb](GroupTextModels.ipynb) | Team experiments combining spam.csv and spam_ham_dataset.csv. The notebook labeled Email in the archive includes SMS data. |
| [AudioEarlier.ipynb](AudioEarlier.ipynb) and [URLEarlier.ipynb](URLEarlier.ipynb) | Earlier experimental versions preserved for comparison. The newer analyses are the recommended starting points. |

The notebooks are historical experiments. Run each in a fresh kernel. The text versions use NLTK resources and can create intermediate CSVs containing personal text. Keep them outside any synced public folder. The full text workflows may require Jupyter, NLTK, seaborn, wordcloud, XGBoost and TensorFlow in addition to the main requirements. The local audio option uses openai-whisper and FFmpeg. No service credential is required for the GitHub analysis.
