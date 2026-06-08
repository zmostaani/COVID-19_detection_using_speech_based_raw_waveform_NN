#!/usr/bin/env python
# This script has been written to write the wrong that had been done with dicova_t2_count data
# instead of using the provided cross validation list I concatenated the train and devel data from all the  cross validation data which meant there were repeated files
# since running the neural networks took long and I already have the results saved, I loaded the already calculated breathing predictions or embeddings and saved them to 5 folds accordigly

import scipy
import json
import numpy as np
import pandas as pd
import pickle
import os
import errno

import itertools
import random

import utils_evaluation

from utils_evaluation import NumpyArrayEncoder


def return_predicted_values(models_dir, model_name):
    predictions_all_original = []
    embedding_all_original = []
    for group in ["train", "devel", "test"]:
        prediction_file = f"{models_dir}/{model_name}/predictions_{group}_original.pkl"
        with open(prediction_file, "rb") as f:
            predictions_file = pickle.load(f)
        predictions_all_original.append(predictions_file)

        prediction_file = f"{models_dir}/{model_name}/embedding_predictions/embedding_predictions_{group}_original.pkl"
        with open(prediction_file, "rb") as f:
            predictions_file = pickle.load(f)
        embedding_all_original.append(predictions_file)

    predictions_concat = pd.concat(predictions_all_original, ignore_index=True)
    embedding_concat = pd.concat(embedding_all_original, ignore_index=True)

    return predictions_concat, embedding_concat

def remove_duplicated_data(predictions, embedding):
    predictions_removed = predictions.drop_duplicates(subset=["filename"], keep='first', inplace=False, ignore_index=True)
    embedding_removed = embedding.drop_duplicates(subset=["filename"], keep='first', inplace=False, ignore_index=True)
    return predictions_removed, embedding_removed

def save_cv_predictions(predictions, embedding, out_dir, list_dir):

    for fold in range(5):
        out_dir_fold = f"{out_dir}/fold_{fold+1}"
        list_dir_fold = f"{list_dir}/fold_{fold+1}"

        try:
            os.makedirs(out_dir_fold)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise

        out_dir_fold_embedding = f"{out_dir_fold}/embedding_predictions"
        try:
            os.makedirs(out_dir_fold_embedding)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise
        # saving all the predictions and embedding
        predictions_file_name = f"{out_dir_fold}/predictions_all_original.pkl"
        utils_evaluation.save_pickled_predictions(predictions, predictions_file_name, group="all")
        predictions_file_name = f"{out_dir_fold_embedding}/embedding_predictions_all_original.pkl"
        utils_evaluation.save_pickled_predictions(embedding, predictions_file_name, group="all")

        for group in ["train", "devel", "test"]:
            file_list = pd.read_csv(f"{list_dir_fold}/{group}.csv")
            filenames = list(file_list["audio_name"])

            # saving prediciton and embedding for each group
            predictions_group = predictions[predictions.filename.isin(filenames)]
            predictions_file_name = f"{out_dir_fold}/predictions_{group}_original.pkl"
            utils_evaluation.save_pickled_predictions(predictions_group, predictions_file_name, group)

            predictions_group = embedding[embedding.filename.isin(filenames)]
            predictions_file_name = f"{out_dir_fold_embedding}/embedding_predictions_{group}_original.pkl"
            utils_evaluation.save_pickled_predictions(predictions_group, predictions_file_name, group)


if __name__ == '__main__':

    database_name = "dicova_t2_count"
    # trained_database = "ucl"
    trained_database = "philips_ds"

    models_dir = f'/path_to_experiments/speech/interspeech-compare-2021/evaluations/{database_name}/{trained_database}'
    list_dir = "/path_to_experiments/speech/interspeeh_compare_2021/file_lists/dicova_t2_count/train_mode_cv"


    # models_dir = '/path_to_experiments/speech/interspeech-compare-2021/evaluations/compare_ccs/ucl'
    # models_dir = '/path_to_experiments/speech/interspeech-compare-2021/evaluations/compare_css/ucl'
    # models_dir = '/path_to_experiments/speech/interspeech-compare-2021/evaluations/compare_ccs/philips_ds'
    # models_dir = '/path_to_experiments/speech/interspeech-compare-2021/evaluations/compare_css/philips_ds'
    # models_dir = '/path_to_experiments/speech/interspeech-compare-2021/evaluations/dicova_t2_count/ucl'
    # models_dir = '/path_to_experiments/speech/interspeech-compare-2021/evaluations/dicova_t2_count/philips_ds'

    models = {
        # "model_01_corr_mse_test_ucl": "win:2, , corr_win: 400, loss: corr_mse, gradient: F",

        "model_01_corr_mse_philips_ds": "win:2, , corr_win: 400, loss: corr_mse, gradient: F",
        "model_02_corr_mse_philips_ds": "win:2, , corr_win: 512, loss: corr_mse, gradient: F",
        "model_03_corr_mse_philips_ds": "win:2, , corr_win: 1024, loss: corr_mse, gradient: F",
        "model_04_corr_mse_philips_ds": "win:3, , corr_win: 400, loss: corr_mse, gradient: F",
        "model_05_corr_mse_philips_ds": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
        "model_06_corr_mse_philips_ds": "win:3, , corr_win: 1024, loss: corr_mse, gradient: F",
        "model_07_corr_mse_philips_ds": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        "model_08_corr_mse_philips_ds": "win:4, , corr_win: 512, loss: corr_mse, gradient: F",
        "model_09_corr_mse_philips_ds": "win:4, , corr_win: 1024, loss: corr_mse, gradient: F",
        "model_10_mse_philips_ds": "win:2, loss: mse, batch: 32, gradient: F",
        "model_11_mse_philips_ds": "win:3, loss: mse, batch: 32, gradient: F",
        "model_12_mse_philips_ds": "win:4, loss: mse, batch: 32, gradient: F",
        "model_01_corr_philips_ds": "win:2, , corr_win: 400, loss: corr, gradient: F",
        "model_02_corr_philips_ds": "win:2, , corr_win: 512, loss: corr, gradient: F",
        "model_03_corr_philips_ds": "win:2, , corr_win: 1024, loss: corr, gradient: F",
        "model_04_corr_philips_ds": "win:3, , corr_win: 400, loss: corr, gradient: F",
        "model_05_corr_philips_ds": "win:3, , corr_win: 512, loss: corr, gradient: F",
        "model_06_corr_philips_ds": "win:3, , corr_win: 1024, loss: corr, gradient: F",
        "model_07_corr_philips_ds": "win:4, , corr_win: 400, loss: corr, gradient: F",
        "model_08_corr_philips_ds": "win:4, , corr_win: 512, loss: corr, gradient: F",
        "model_09_corr_philips_ds": "win:4, , corr_win: 1024, loss: corr, gradient: F",


    }

    for model in models.keys():
        # print(model)
        out_dir = f"{models_dir}/{model}/cv"
        predictions_concat, embedding_concat = return_predicted_values(models_dir=models_dir, model_name=model)
        predictions_removed, embedding_removed = remove_duplicated_data(predictions=predictions_concat, embedding=embedding_concat)
        save_cv_predictions(predictions=predictions_removed, embedding=embedding_removed, out_dir=out_dir, list_dir=list_dir)

        print(f"results for svm for model {model} is saved")



        # "model_01_corr_mse_philips_ds": "win:2, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_02_corr_mse_philips_ds": "win:2, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_03_corr_mse_philips_ds": "win:2, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_04_corr_mse_philips_ds": "win:3, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_05_corr_mse_philips_ds": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_06_corr_mse_philips_ds": "win:3, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_07_corr_mse_philips_ds": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_08_corr_mse_philips_ds": "win:4, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_09_corr_mse_philips_ds": "win:4, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_10_mse_philips_ds": "win:2, loss: mse, batch: 32, gradient: F",
        # "model_11_mse_philips_ds": "win:3, loss: mse, batch: 32, gradient: F",
        # "model_12_mse_philips_ds": "win:4, loss: mse, batch: 32, gradient: F",
        # "model_01_corr_philips_ds": "win:2, , corr_win: 400, loss: corr, gradient: F",
        # "model_02_corr_philips_ds": "win:2, , corr_win: 512, loss: corr, gradient: F",
        # "model_03_corr_philips_ds": "win:2, , corr_win: 1024, loss: corr, gradient: F",
        # "model_04_corr_philips_ds": "win:3, , corr_win: 400, loss: corr, gradient: F",
        # "model_05_corr_philips_ds": "win:3, , corr_win: 512, loss: corr, gradient: F",
        # "model_06_corr_philips_ds": "win:3, , corr_win: 1024, loss: corr, gradient: F",
        # "model_07_corr_philips_ds": "win:4, , corr_win: 400, loss: corr, gradient: F",
        # "model_08_corr_philips_ds": "win:4, , corr_win: 512, loss: corr, gradient: F",
        # "model_09_corr_philips_ds": "win:4, , corr_win: 1024, loss: corr, gradient: F",

        # "model_01_corr_mse_ucl": "win:2, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_02_corr_mse_ucl": "win:2, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_03_corr_mse_ucl": "win:2, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_04_corr_mse_ucl": "win:3, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_05_corr_mse_ucl": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_06_corr_mse_ucl": "win:3, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_07_corr_mse_ucl": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_08_corr_mse_ucl": "win:4, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_09_corr_mse_ucl": "win:4, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_10_mse_ucl": "win:2, loss: mse, batch: 32, gradient: F",
        # "model_11_mse_ucl": "win:3, loss: mse, batch: 32, gradient: F",
        # "model_12_mse_ucl": "win:4, loss: mse, batch: 32, gradient: F",
        # "model_01_corr_ucl": "win:2, , corr_win: 400, loss: corr, gradient: F",
        # "model_02_corr_ucl": "win:2, , corr_win: 512, loss: corr, gradient: F",
        # "model_03_corr_ucl": "win:2, , corr_win: 1024, loss: corr, gradient: F",
        # "model_04_corr_ucl": "win:3, , corr_win: 400, loss: corr, gradient: F",
        # "model_05_corr_ucl": "win:3, , corr_win: 512, loss: corr, gradient: F",
        # "model_06_corr_ucl": "win:3, , corr_win: 1024, loss: corr, gradient: F",
        # "model_07_corr_ucl": "win:4, , corr_win: 400, loss: corr, gradient: F",
        # "model_08_corr_ucl": "win:4, , corr_win: 512, loss: corr, gradient: F",
        # "model_09_corr_ucl": "win:4, , corr_win: 1024, loss: corr, gradient: F",
