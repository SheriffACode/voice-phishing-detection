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

## Project scope

This page documents my part of *Multi-Modal Phishing Detection: A Comparative Machine Learning Study*. The recordings, transcripts, original team report and training implementation are outside this public overview.

Sheriff A. Akeeb · Georgia State University
