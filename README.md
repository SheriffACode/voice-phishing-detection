# Machine Learning - Phishing Detection Across Voice, SMS and URLs

**Can the words in a phone call identify phishing?** My part of this team project focused on audio transcription and classification. We also studied text messages and numeric URL features, where the available evidence is very different.

Sheriff Akeeb · CSC 6850 · Georgia State University · Summer 2025

[Implementation guide](implementation/) · [Numeric data](data/) · [Key results](results/) · [Three assignments](course-materials/)

![Reported accuracy in the three channels](results/reported.png)

## What the team found

| Input | Best reported model | Accuracy | What the classifier saw |
| --- | --- | ---: | --- |
| Audio transcripts | Five-neighbor KNN | 99.82% | Word weights after transcription and cleaning |
| SMS | XGBoost | 97.00% | Text features |
| URLs | Random forest | 96.90% | Encoded address and domain properties |

The 99.82% figure belongs to KNN. The report did not give a separate neural network score for calls. The channels used different examples and evaluation procedures, so these numbers cannot establish which medium is inherently easier to classify.

## A fresh check on duplicate inputs

I found repeated rows in the archived working tables. The audio file alone contains 61,032 rows, of which 53,619 repeat an earlier label–text pair. That makes a random row split vulnerable to seeing the same wording in both sets. The [input audit](data/input_audit.csv) documents the counts. These counts do not establish which rows crossed any earlier split.

For a repeatable check, the new [evaluation script](implementation/summary.py) groups identical URL feature vectors before splitting, excludes the row index and measures precision, recall and F1 with phishing as the positive class. The split reserves 20% of distinct patterns for testing. On the supplied file the highest accuracy was **96.22%** from Random forest across 2,144 test rows. The data contain no original domain names, so related domains may still occur in both sets.

![Grouped URL evaluation](results/url_grouped.png)

## Run it on GitHub

[Open Run project](https://github.com/SheriffACode/voice-phishing-detection/actions/workflows/run-project.yml) and select **Run workflow** on `main`. Open the completed run and download the results under **Artifacts**. The workflow runs three classifiers on numeric URL features and regenerates the nine reported comparisons. It has read-only access to the repository. If you are visiting the project, fork it and run the workflow from the Actions tab of your fork.

For a local run, use Python 3.11 in a fresh environment at the repository root.

```bash
python -m pip install -r requirements.txt
python run.py
```

[run.py](run.py) writes to `outputs/`. The [saved results](results/) remain available for comparison.

## Follow the audio experiment

[Open the original transcript notebook](implementation/MLProject_AudioPhishing.ipynb). The steps cover normalization, tokenization, stemming, TF-IDF and three classifiers. In the integrated notebook the training set determines the vocabulary. A transcription mistake can change the tokens, and the text representation discards timing and tone.

For a small test without recordings, run `python implementation/classify_calls.py --demo`. For private labeled transcripts use `python implementation/classify_calls.py --csv /path/to/calls.csv`. The feedforward classifier is a separate reconstruction with hidden layers of 64 and 32 units. Its synthetic test has no bearing on the reported accuracy.

## Team and course context

The submitted report credits Sheriff Akeeb with the audio and neural network work, Rama Rahul with the SMS and URL modules, and Liam Finn with evaluation, aggregation and reporting. The [implementation folder](implementation/) includes the six project notebooks, with private paths and stored outputs removed. Recordings, message bodies and student identifiers stay out of the repository.

The [coursework](course-materials/) contains separate folders for dimensionality reduction, regression and support vector machines. Each includes the relevant original solution notebook and numerical inputs.
