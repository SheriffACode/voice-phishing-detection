# Detecting phishing in phone calls

A caller can sound professional and still make a fraudulent request. Can the words alone help identify a suspicious call? I worked on this question as part of a Georgia State University team project comparing phishing detection across phone calls, SMS messages and URLs.

## My contribution

I developed the audio transcription and classification pipeline and trained neural networks on the resulting text. The study used both synthetic and real-world recordings labeled as phishing or legitimate.

| Stage | Method | Output |
| --- | --- | --- |
| Transcription | OpenAI Whisper API | A text transcript for each recording |
| Text preparation | Lowercasing, tokenization, punctuation and stop-word removal, lemmatization | Normalized terms |
| Feature extraction | Term frequency–inverse document frequency (TF-IDF) | A numerical vector for each transcript |
| Classification | Feedforward network with ReLU hidden units and sigmoid output | An estimated probability of phishing |

I trained the network using binary cross-entropy. The classifier sees the transcript, so an error during transcription can change the features and the prediction. Pitch, pauses and tone are outside this representation.

## Reading the performance results

The team compared several classifiers on the audio task. The highest reported accuracy, 99.82%, belongs to the **k-nearest neighbors** model. The report lists no separate accuracy for my neural network.

A useful follow-up would group calls by speaker and script before splitting the dataset. This would test how well the classifier handles unfamiliar voices and wording. I would also compare predictions from automatic and corrected transcripts to measure the effect of recognition errors.

## Run the transcript classifiers

Open [MLProject_AudioPhishing.ipynb](MLProject_AudioPhishing.ipynb) for the original transcript preparation and three classifiers. The notebook uses Porter stemming and a training-only TF-IDF vocabulary. It evaluates a random forest, five-neighbor KNN and a depth-three decision tree. The neural network described above is a separate experiment.

Use a private working directory. The notebook lists the input tables and can also start from a prepared CSV with cleaned_text and label columns. The outputs include a token plot, three confusion matrices, an accuracy comparison and metrics.csv. Do not commit the intermediate conversation tables.

## Feedforward network companion

[classify_calls.py](classify_calls.py) reconstructs the neural network experiment from the report. The two hidden layers of 64 and 32 units are choices for this reconstruction. Its evaluation is separate from the historical scores above.

```bash
python -m pip install numpy pandas scikit-learn matplotlib
python classify_calls.py --demo
python classify_calls.py --csv /path/to/calls.csv
```

The demo uses synthetic text. For a local run, provide a CSV with a binary `label` column (0 for safe and 1 for phishing) and one of `text`, `transcript`, `cleaned_text` or `audio_path`. Audio paths are relative to the CSV. The optional local transcription step uses openai-whisper and FFmpeg and may download model weights.

The script saves aggregate metrics, a confusion matrix and a training loss curve. Keep all source recordings and transcripts in a private folder.

## Project scope

This page documents my part of *Multi-Modal Phishing Detection: A Comparative Machine Learning Study*. The recordings, transcripts and original team report remain private.

Sheriff A. Akeeb · Georgia State University
