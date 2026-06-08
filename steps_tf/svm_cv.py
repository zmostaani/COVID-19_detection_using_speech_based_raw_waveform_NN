#!/usr/bin/env python
# debug me with
# This code has been written based on the svm implementation provided by Interspeech 2021 ComParE subchallenge
# https://github.com/EIHW/ComParE2021/blob/CSS/src/svm.py
# Modification has been done to fit our own pipeline

from typing import ClassVar
from sklearn import metrics
from sklearn.svm import LinearSVC, SVC
from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, recall_score, make_scorer, roc_curve, auc
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from joblib import Parallel, delayed
from sklearn.utils import resample
import scipy
import json
import numpy as np
import pandas as pd
import pickle
import os
import errno

import random
import arff

from utils_evaluation import NumpyArrayEncoder


RANDOM_SEED = 42
PIPELINE = Pipeline([('scaler', StandardScaler()), ('estimator', LinearSVC())])

def create_grid(scalar, kernel):

    if scalar == "standard":
        scalar_method = StandardScaler()
    elif scalar == "robust":
        scalar_method = RobustScaler()

    GRID = [
        {'scaler': [scalar_method],
        'estimator__C': np.logspace(-1, -5, num=5),
        'estimator__class_weight': ['balanced', None],
        'estimator__max_iter': [10000]
        }
    ]

    if kernel == "rbf":
        GRID[0]["estimator"] = [SVC(random_state=RANDOM_SEED)]

    elif kernel == "linear":
        GRID[0]["estimator"] = [LinearSVC(random_state=RANDOM_SEED)]
        GRID[0]["estimator__loss"] = ['squared_hinge']

    elif kernel == "poly":
        GRID[0]["estimator"] = [SVC(kernel="poly", random_state=RANDOM_SEED)]
        GRID[0]["estimator__degree"] = np.arange(2,6)
    else:
        raise Exception(f"the kernel {kernel} is not defined.")

    return GRID




def make_dict_json_serializable(meta_dict: dict) -> dict:
    cleaned_meta_dict = meta_dict.copy()
    for key in cleaned_meta_dict:
        if type(cleaned_meta_dict[key]) not in [str, float, int, np.float]:
            cleaned_meta_dict[key] = str(cleaned_meta_dict[key])
    return cleaned_meta_dict

def make_embedding_mean_std(feature_folder, file_list_dir, setup, group):

    prediction_file = f"{feature_folder}/embedding_predictions_{group}.pkl"
    with open(prediction_file, "rb") as f:
        predictions_file = pickle.load(f)

    X_1 = np.asarray(predictions_file["embedding_resp"].apply(lambda x: np.mean(x, axis=0)).to_list())

    if setup == "mean-std":
        X_2 = np.asarray(predictions_file["embedding_resp"].apply(lambda x: np.std(x, axis=0)).to_list())
        X = np.concatenate((X_1, X_2), axis=1)
    elif setup == "mean":
        X = X_1

    file_name = f"{file_list_dir}/{group}.csv"
    df_file_list = pd.read_csv(file_name)
    y = df_file_list["label"].to_numpy(dtype='float')
    filenames = predictions_file["filename"].to_numpy(dtype='str')
    return X, y, filenames

def read_arff(feature_folder, comment, group):

    arff_file = f"{feature_folder}/embedding/boaw/clustering_kmeans++/codebook_{comment}/{group}.arff"
    loaded_arff = arff.load(arff_file)
    filenames = []
    X = []
    y = []
    for line in loaded_arff:
        listed = list(line)
        filenames.append(listed[0])
        X.append(listed[1:-1])
        y.append(float(listed[-1]))
    filenames = np.asarray(filenames)
    X = np.asarray(X)
    y = np.asarray(y)

    return X, y, filenames

def return_metrics(estimator, X, y, metrics, group, names, results_folder, kernel, setup, comment=None):
    preds = estimator.predict(X)
    uar = recall_score(y, preds, average='macro')
    cm = confusion_matrix(y, preds)

    decision_distance = estimator.decision_function(X)
    fpr, tpr, _ = roc_curve(y, decision_distance, pos_label=1)
    auc_metric = auc(fpr, tpr)

    print(f'AUC: {auc_metric}\nUAR: {uar}\n{classification_report(y, preds)}\n\nConfusion Matrix:\n\n{cm}')

    metrics[f'{group}']['uar'] = uar
    metrics[f'{group}']['cm'] = cm.tolist()
    metrics[f'{group}']['auc'] = auc_metric

    df_predictions = pd.DataFrame({'filename': names.tolist(), 'prediction': preds.tolist()})
    df_predictions.to_csv(os.path.join(results_folder, f"class_predictions_{group}_svm_{kernel}_{features}_{setup}_{comment}.csv"), index=False)

    df_predictions = pd.DataFrame({'filename': names.tolist(), 'decision_distance': decision_distance.tolist()})
    df_predictions.to_csv(os.path.join(results_folder, f"class_decision_distance_{group}_svm_{kernel}_{features}_{setup}_{comment}.csv"), index=False)

    return uar, auc_metric, metrics

def save_average_metrics(metrics, uars, aucs, group):

    metrics[f"{group}"]["uars"] = uars
    metrics[f"{group}"]["uars_mean"] = np.mean(uars)
    metrics[f"{group}"]["uars_std"] = np.std(uars)
    metrics[f"{group}"]["aucs"] = aucs
    metrics[f"{group}"]["aucs_mean"] = np.mean(aucs)
    metrics[f"{group}"]["aucs_std"] = np.std(aucs)

    return metrics


def run_svm(feature_folder, results_folder, params, file_list_dir):

    random.seed(RANDOM_SEED)

    # import ipdb; ipdb.set_trace()
    features = params["features"]
    setup = params["setup"]
    scalar = params["scalar"]
    kernel = params["kernel"]
    comment = params["comment"]
    train_mode = params["train_mode"]

    GRID = create_grid(scalar, kernel)

    print(GRID)


    if "mean" in setup:
        train_X, train_y, train_names = make_embedding_mean_std(feature_folder=feature_folder, file_list_dir=file_list_dir, setup=setup, group="train")
        devel_X, devel_y, devel_names = make_embedding_mean_std(feature_folder=feature_folder, file_list_dir=file_list_dir, setup=setup, group="devel")
        if train_mode == "on_all":
            test_X, test_y, test_names = make_embedding_mean_std(feature_folder=feature_folder, file_list_dir=file_list_dir, setup=setup, group="test")
    elif "boaw" in setup:
        train_X, train_y, train_names = read_arff(feature_folder=feature_folder, comment=comment, group="train")
        devel_X, devel_y, devel_names = read_arff(feature_folder=feature_folder, comment=comment, group="devel")
        if train_mode == "on_all":
            test_X, test_y, test_names = read_arff(feature_folder=feature_folder, comment=comment, group="test")
    # import ipdb; ipdb.set_trace()
    # fit on data. train -> devel first, then train+devel implicit
    if train_mode == "cv":
        X = train_X
        y = train_y
    elif train_mode == "on_all":
        X = np.append(train_X, devel_X, axis=0)
        y = np.append(train_y, devel_y, axis=0)


    grid_search = GridSearchCV(estimator=PIPELINE, param_grid=GRID,
                                scoring=make_scorer(recall_score, average='macro'),
                                n_jobs=-1, refit=True, verbose=1,
                                return_train_score=False)



    grid_search.fit(X, y)
    best_estimator = grid_search.best_estimator_
    estimator = clone(best_estimator, safe=False)

    metrics = {'train': {}, 'devel': {}, 'test': {}}
    metrics['params'] = make_dict_json_serializable(grid_search.best_params_)

    pd.DataFrame(grid_search.cv_results_).to_csv(
        os.path.join(results_folder, f'grid_search_svm_{kernel}_{features}_{setup}_{comment}.csv'), index=False)

    # fit clone of best estimator on train again for devel predictions
    # train metrics
    estimator.fit(train_X, train_y)
    uar_train, auc_train, metrics = return_metrics(estimator=estimator, X=train_X, y=train_y, metrics=metrics, group="train", names=train_names, results_folder=results_folder, kernel=kernel, setup=setup, comment=comment)

    # devel metrics
    uar_devel, auc_devel, metrics = return_metrics(estimator=estimator, X=devel_X, y=devel_y, metrics=metrics, group="devel", names=devel_names, results_folder=results_folder, kernel=kernel, setup=setup, comment=comment)




    # test metrics
    if train_mode == "on_all":
        print(f'Generating test predictions for optimised parameters {metrics["params"]}')

        uar_test, auc_test, metrics = return_metrics(estimator=best_estimator, X=test_X, y=test_y, metrics=metrics, group="devel", names=test_names, results_folder=results_folder, kernel=kernel, setup=setup, comment=comment)
    else:
        uar_test = 0
        auc_test = 0
    print(results_folder)

    with open(os.path.join(results_folder, f'metrics_svm_{kernel}_{features}_{setup}_{comment}.json'), 'w') as f:
        json.dump(metrics, f, indent=4, cls=NumpyArrayEncoder)

    return uar_train, auc_train, uar_devel, auc_devel, uar_test, auc_test


if __name__ == '__main__':

    params = {
        'features': "embedding",
        'scalar': "standard",
        # 'setup': "mean-std",
        # 'setup': "mean",
        'setup': "boaw",
        'kernel': "linear",
        # 'kernel': "rbf",
        # 'kernel': "poly",
        'comment': None,
        'train_mode': "cv",
    }
    features = params["features"]
    scalar = params["scalar"]
    setup = params["setup"]
    kernel = params["kernel"]
    train_mode = params["train_mode"]
    database_name = "dicova2_t3_speech"
    # trained_database = "philips_ds"
    trained_database = "ami"
    track = "cough"

    models_dir = f'/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/{database_name}/{track}/{trained_database}'

    if trained_database == "philips_ds":
        models = {
            "model_05_corr_mse_philips_ds": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
            "model_11_mse_philips_ds": "win:3, loss: mse, batch: 32, gradient: F",
            "model_05_corr_philips_ds": "win:3, , corr_win: 512, loss: corr, gradient: F",
        }
    elif trained_database == "ami":
        models = {"dnn_5_S_CNN_Raw_cnn10-no-norm_context12_ami": "context:250ms"}


    # This function found on a blog https://www.oreilly.com/library/view/python-cookbook/0596001673/ch03s07.html
    def containsAny(str, set):
        """ Check whether sequence str contains ANY of the items in set. """
        return True in [c in str for c in set]


    for model in models.keys():
        uars_train = []
        aucs_train = []
        uars_devel = []
        aucs_devel = []
        uars_test = []
        aucs_test = []

        for fold in range(5):
            feature_folder = f"{models_dir}/{model}/{train_mode}/fold_{fold+1}"
            if "embedding" in features:
                feature_folder = f"{feature_folder}/embedding_predictions"
            if setup == "boaw":
                params["comment"] = "50"
            comment = params["comment"]
            results_folder = f"{feature_folder}/svm_{kernel}_{features}_{setup}_{comment}"

            os.makedirs(results_folder, exist_ok=True)

            file_list_dir = f'/path_to_experiments/speech/icassp_2022_covid_detection/file_lists/{database_name}/{track}/train_mode_{train_mode}/fold_{fold+1}'

            uar_train, auc_train, uar_devel, auc_devel, uar_test, auc_test = run_svm(feature_folder=feature_folder, results_folder=results_folder, params=params, file_list_dir=file_list_dir)
            uars_train.append(uar_train)
            aucs_train.append(auc_train)
            uars_devel.append(uar_devel)
            aucs_devel.append(auc_devel)
            uars_test.append(uar_test)
            aucs_test.append(auc_test)

        metrics = {"train": {}, "devel": {}, "test": {}}

        metrics = save_average_metrics(metrics=metrics, uars=uars_train, aucs=aucs_train, group="train")
        metrics = save_average_metrics(metrics=metrics, uars=uars_devel, aucs=aucs_devel, group="devel")


        if train_mode == "on_all":
            metrics = save_average_metrics(metrics=metrics, uars=uars_test, aucs=aucs_test, group="test")

        out_dir = f"{models_dir}/{model}/{train_mode}"
        with open(os.path.join(out_dir, f'metrics_svm_{kernel}_{features}_{setup}_{comment}.json'), 'w') as f:
            json.dump(metrics, f, indent=4, cls=NumpyArrayEncoder)
        print(f"results for svm for model {model}, features {features}, for kernel {kernel} and setup {setup} with extra comment {comment}, dataset {database_name} and fold {fold+1} is saved")


        # print(feature_folder)
        # print(file_list_dir)
        # print(out_dir)

