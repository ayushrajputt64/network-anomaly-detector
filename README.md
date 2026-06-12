# Network Anomaly Detector

A machine learning system that detects malicious network traffic using the NSL-KDD dataset — an industry-standard benchmark for network intrusion detection.

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 99.57% |
| Precision (attack) | 1.00 |
| Recall (attack) | 0.99 |
| F1 Score | 1.00 |

Trained on 118,813 samples, tested on 29,704.

## How it works

1. Loads the NSL-KDD network intrusion dataset (148,517 labeled traffic records)
2. Encodes categorical features (protocol type, service, flag) into numeric form
3. Trains a Random Forest classifier with 100 decision trees
4. Evaluates using accuracy, precision, recall, and F1 score
5. Visualizes a confusion matrix and top 10 most important features

## Key finding

`src_bytes` (bytes sent by the source host) is the single most important feature — the model learned that abnormal data volumes are the strongest signal for attacks like DoS, without being told this explicitly.

## Tech stack

- Python, Pandas, Scikit-learn, Matplotlib, Seaborn
- Dataset: NSL-KDD (improved version of KDD Cup 99)

## Run it yourself

```bash
pip install pandas scikit-learn matplotlib seaborn
python anomaly_detector.py
```

## Output

![Confusion Matrix](confusion_matrix.png)
![Feature Importance](feature_importance.png)

## Connection to my other projects

This project extends my [Network Packet Analyzer](https://github.com/ayushrajputt64) — where I capture live traffic — by adding an ML layer that can classify that traffic as normal or malicious.