# Lab 7: Encoder-Decoder Architecture with Attention

This repository contains the implementation for Lab 7 of the Advanced Topics in Machine Learning (ATML) course. It serves as a direct continuation of the Lab 6 baseline models, introducing a Bahdanau Additive Attention mechanism to an LSTM-based Sequence-to-Sequence (Seq2Seq) model for English to Hindi machine translation.

## Project Overview
While the baseline Encoder-Decoder model compresses the entire source sequence into a single, static context vector (creating an information bottleneck), this attention-based architecture calculates dynamic alignment scores. This allows the decoder to selectively focus on relevant encoder hidden states at each step of the translation process. 

## File Structure
Based on the current environment, the repository is organized as follows:
* **Scripts**
  * `lab7_attention_eng_hindi.py`: The primary training script that builds, compiles, and trains the Attention model.
  * `lab7_evaluate_compare.py`: Evaluation script used to plot and compare the training histories of both models.
* **Outputs**
  * `Lab7_Comparative_Metrics.png`: Side-by-side plots of Validation Loss and Validation Accuracy.
  * `task5_attention_training_plot.png`: Isolated training curves for the Attention model.
* **Environment**
  * `requirements.txt`: Python package dependencies.

## Prerequisites
To run these scripts, ensure your environment matches the dependencies in `requirements.txt`:
* `tensorflow>=2.15.0`
* `numpy`
* `pandas`
* `matplotlib`
* `scikit-learn`
* `nltk`

## Execution Steps
Don't forget to download Hindi English Truncated Corpora whatever
1. **Train the Attention Model:**
   ```bash
   python lab7_attention_eng_hindi.py

Comparative Metrics Assessment
The comparative analysis between the Lab 6 Baseline and the Lab 7 Attention model (trained under identical hyperparameters: 16,000 samples, batch size 64, 40 epochs) yields clear architectural distinctions:

Validation Accuracy: The Attention model achieves immediate and massive performance gains, starting near 48% and stabilizing around 53%. In stark contrast, the baseline model struggles with the sequential bottleneck, crawling to a mere 18% accuracy.

Validation Loss: The baseline model exhibits a slow, linear descent, hovering around a loss of 6.5. The Attention model converges rapidly, hitting a validation loss floor near 3.7 before early stopping triggers.

Conclusion
The metrics definitively prove the theoretical advantage of dynamic context vectors over static hidden states. However, viewed critically, a validation accuracy of ~53% on a highly truncated dataset of 16K sentences indicates the model is rapidly memorizing the training data rather than learning generalized linguistic mapping. While it successfully demonstrates the mechanics of Attention, achieving production-grade translation requires multi-headed self-attention (Transformers) and exponentially larger corpora.