## COVID-19 Infection Detection

This repository contains the code for detecting Covid-19 cases based on models developed for estimating breathing patterns from speech as described in the paper:

Z. Mostaani, R. Prasad, B. Vlasenko and M. Magimai-Doss, "Modeling of Pre-Trained Neural Network Embeddings Learned From Raw Waveform for COVID-19 Infection Detection," ICASSP 2022 - 2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), Singapore, Singapore, 2022, pp. 8482-8486, doi: 10.1109/ICASSP43922.2022.9746271.

# Usage
The folder `steps_tf.py` is used to extract breathing pattern embeddings from
speech signals. The folder `ml_TUNNING` contains code to train and evaluate
classifiers on the `boaw` and
`functionals` generated from the embeddings. The folder `scripts_boaw` contains
the code to generate `boaw` features from the embeddings. The
ipython notebooks are used for result aggregation and visualization.
