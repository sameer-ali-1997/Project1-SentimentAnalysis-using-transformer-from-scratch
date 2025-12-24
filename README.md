# 🎬 Transformer from Scratch: IMDB Sentiment Analysis

> **Status:** Completed ✅
> **Accuracy:** ~60-68% (Limited by dataset size vs. model capacity)
> **Architecture:** Pure PyTorch Transformer Encoder (No pre-trained weights)

## 📌 Project Overview
This project implements a **Transformer Encoder** from scratch using PyTorch to perform binary sentiment analysis (Positive/Negative) on the IMDB Movie Review dataset. 

Unlike modern approaches that fine-tune BERT, this project builds the architecture layer-by-layer (Embeddings, Positional Encodings, Multi-Head Attention) to understand the **mathematical mechanics** of Large Language Models (LLMs).

## 📂 Project Structure
```text
.
├── model.py           # The SentimentEncoder class (Architecture)
├── train.py           # Training loop, Optimization, Validation
├── inference.py       # User-facing script for live predictions
├── sentiment_model.pth # Saved model weights
└── README.md          # You are here