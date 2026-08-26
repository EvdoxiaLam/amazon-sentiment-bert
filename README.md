# Amazon Product Reviews — Sentiment Analysis with BERT

Sentiment analysis pipeline built on ~34,000 real Amazon consumer reviews, using a fine-tuned BERT model via HuggingFace Transformers.

## Business Problem

E-commerce companies receive thousands of customer reviews daily. Manually reading and categorizing them is time-consuming and unscalable. This project builds an automated NLP pipeline that classifies reviews as **Positive**, **Negative**, or **Neutral** — enabling businesses to monitor customer satisfaction in real time, identify product weaknesses quickly, and make data-driven decisions.

## Dataset

- **Source:** Datafiniti's Amazon Consumer Reviews Dataset (Kaggle)
- **Size:** ~34,000 real consumer reviews
- **Products:** Amazon devices (Kindle, Fire Tablet, Echo, Fire TV Stick)
- **Period:** 2010–2018
- **Challenge:** Strong class imbalance — 4-5 star reviews represent ~94% of the dataset

## Approach

| Step | Description |
|---|---|
| EDA | Distribution analysis, review length patterns, class imbalance exploration |
| Preprocessing | Text cleaning, label encoding, class imbalance handling |
| Modelling | BERT fine-tuning via HuggingFace Transformers + LoRA (parameter-efficient fine-tuning) |
| Tuning | Hyperparameter optimization with Optuna |
| Evaluation | Accuracy, F1-score, Confusion Matrix |
| Business Insights | Translating model results into actionable recommendations |

## Tech Stack

- **Language:** Python 3
- **NLP & Deep Learning:** HuggingFace Transformers, BERT, LoRA (PEFT)
- **ML:** Scikit-learn, PyTorch
- **Hyperparameter Tuning:** Optuna
- **Data:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn

## Key Highlights

- Fine-tuned a pre-trained BERT model for sequence classification
- Applied **LoRA** (Low-Rank Adaptation) for parameter-efficient fine-tuning
- Handled significant class imbalance (~94% positive reviews)
- Used **Optuna** for automated hyperparameter search
- Translated model outputs into business-oriented insights

## Results

See the full notebook for detailed results, confusion matrix, and business recommendations.  
[View Notebook on Kaggle](https://www.kaggle.com/code/evdoxialamprinou/amazon-reviews-sentiment-analysis-with-bert)

## Author

**Evdoxia Lamprinou** — MSc AI & Data Science  
[LinkedIn](https://www.linkedin.com/in/evdoxia-lamprinou) | [Kaggle Profile](https://www.kaggle.com/evdoxialamprinou)
