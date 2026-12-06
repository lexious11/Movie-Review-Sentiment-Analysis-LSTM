# Movie Review Sentiment Analysis Using LSTM

## 1. Introduction

This project develops a Long Short-Term Memory (LSTM) neural network to classify movie reviews as **positive** or **negative**. The project demonstrates how recurrent neural networks can be applied to sequential text data, where the order of words provides useful context for understanding sentiment.

The model is implemented in Python using TensorFlow/Keras and is developed and executed in Google Colab.

## 2. Case Description

Movie review platforms contain many user-written opinions. Reading and categorizing a large number of reviews manually can be time-consuming. This project addresses that problem by building a text-classification model that predicts whether a movie review expresses a positive or negative sentiment.

The task is a binary sentiment-classification problem:

- **Positive (1):** the review expresses a positive opinion.
- **Negative (0):** the review expresses a negative opinion.

An LSTM layer is used because it is designed to process sequential information and learn patterns across a sequence of words.

## 3. Data Description

The project uses the **IMDb Movie Reviews Dataset** provided through Keras.

- **Total reviews:** 50,000
- **Training split:** 25,000 reviews
- **Testing split:** 25,000 reviews
- **Classes:** positive and negative
- **Input representation:** reviews are encoded as sequences of integer word IDs.
- **Vocabulary limit:** 10,000 most frequent words (`num_words=10000`).
- **Sequence length:** each review is padded or truncated to 200 tokens.
- **Validation split:** 20% of the training split is used for validation during model training.

The dataset is loaded with `tensorflow.keras.datasets.imdb`. The reviews are prepared using `pad_sequences` with `maxlen=200`, post-padding, and post-truncation.

**Dataset documentation:** https://keras.io/api/datasets/imdb/

## 4. Performance Analysis

The model was trained for 5 epochs with a batch size of 64. The final training and validation metrics from epoch 5, followed by the evaluation on the separate test split, are shown below.

| Metric | Result |
|---|---:|
| Training accuracy (epoch 5) | 80.15% |
| Validation accuracy (epoch 5) | 79.38% |
| Test accuracy | 78.47% |
| Training loss (epoch 5) | 0.4651 |
| Validation loss (epoch 5) | 0.4517 |
| Test loss | 0.4640 |

The model achieved **78.47% test accuracy** on the held-out test dataset. The training and validation accuracy at the final epoch were relatively close. The accuracy and loss plots generated in the notebook show how these metrics changed over the five training epochs.

These results reflect this particular model configuration and training run. They are not a guarantee of the performance of other configurations or runs.

## 5. Coding

The implementation is provided in the Jupyter Notebook:

[`Movie_Review_Sentiment_Analysis_LSTM.ipynb`](Movie_Review_Sentiment_Analysis_LSTM.ipynb)

The notebook includes:

1. Importing the required libraries and loading the IMDb dataset.
2. Preparing the review sequences using padding and truncation.
3. Building the LSTM model with an Embedding layer, an LSTM layer, Dropout, and a sigmoid output layer.
4. Training the model for 5 epochs.
5. Evaluating the model on the test dataset.
6. Plotting training and validation accuracy and loss.

### Model architecture

- **Input:** sequence of 200 tokens
- **Embedding:** vocabulary size 10,000; embedding dimension 128
- **LSTM:** 64 units
- **Dropout:** 0.3
- **Output:** Dense layer with 1 unit and sigmoid activation

### Training configuration

- Optimizer: Adam
- Loss function: binary cross-entropy
- Metric: accuracy
- Epochs: 5
- Batch size: 64
- Validation split: 20% of the training data

### Main libraries

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib

---

**Author:** [Your Name]  
**Student ID:** [Your Student ID]
