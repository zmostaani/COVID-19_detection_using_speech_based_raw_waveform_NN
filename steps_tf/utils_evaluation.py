#!/usr/bin/env python
# debug me with
# python -m IPython --pdb -- train.py -vvv generated/config_model_13.py --debug
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from functools import partial
from bob.extension import rc
import json
from collections import defaultdict

from sklearn.metrics import mean_squared_error
import os
import errno

import itertools
import pickle

from glob import glob

from global_config import *
import utils



class NumpyArrayEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NumpyArrayEncoder, self).default(obj)


def mean_subtract_scale(x, drange=[-1, 1]):
    min_r = drange[0]
    max_r = drange[1]
    x = x - np.mean(x)
    scaled_x = ((max_r - min_r) * (x - np.min(x)) / (np.max(x) - np.min(x))) + min_r
    return scaled_x

def save_pickled_predictions(data, file_name, group):
    with open(file_name, "wb") as f:
        pickle.dump(data, f)
    print(f"predictions and metrics for group {group} is saved in {file_name}")
    return


def save_original_respiratory_predictions(
    ds, group, model, evaluate_dir, batch_size, verbose,
):

    # import ipdb; ipdb.set_trace()
    all_filenames = []
    all_resp_predictions = []
    df_out_csv = pd.DataFrame()

    for data in ds:
        filename = data["audio_name"].numpy().decode()
        all_filenames.append(filename)

        predictions = model.predict(
            data["audio"], batch_size=batch_size, verbose=verbose
        )[:, 0]

        all_resp_predictions.append(predictions)

    # save predictions, labels, pearson, and loss to csv file.
    df_out_csv["filename"] = all_filenames
    df_out_csv["resp_prediction"] = all_resp_predictions

    os.makedirs(evaluate_dir, exist_ok=True)

    predictions_file_name = f"{evaluate_dir}/predictions_{group}.pkl"
    save_pickled_predictions(df_out_csv, predictions_file_name, group)

    return predictions_file_name

def save_embedding_respiratory_predictions(
    ds, group, model, evaluate_dir, batch_size, verbose, loo=None,
):

    # import ipdb; ipdb.set_trace()
    all_filenames = []
    all_embedding_resp = []
    df_out_csv = pd.DataFrame()

    for data in ds:
        filename = data["audio_name"].numpy().decode()
        all_filenames.append(filename)

        predictions = model.predict(
            data["audio"], batch_size=batch_size, verbose=verbose
        )

        all_embedding_resp.append(predictions)

    # save predictions, labels, pearson, and loss to csv file.
    df_out_csv["filename"] = all_filenames
    df_out_csv["embedding_resp"] = all_embedding_resp

    evaluate_dir = f"{evaluate_dir}/embedding_predictions"
    os.makedirs(evaluate_dir, exist_ok=True)

    predictions_file_name = f"{evaluate_dir}/embedding_predictions_{group}.pkl"
    save_pickled_predictions(df_out_csv, predictions_file_name, group)

    return predictions_file_name


def evaluate_method(
    df,
    win,
    gradient,
    group,
    model,
    evaluate_dir,
    database_name,
    train_mode,
    verbose,
    batch_size,
    debug,
    embedding_flag,
    use_case="bpe",
    shift=0.04,
):

    if len(database_name) == 2:
        dss = []
        for i, database in enumerate(database_name):
            ds = utils.get_predict_dataset(df[i], win=win, use_case=use_case, shift=shift, database_name=database, gradient=gradient,)
            # .prefetch(
                # tf.data.experimental.AUTOTUNE)
            dss.append(ds)
        ds = dss[0].concatenate(dss[1])
    else:
        ds = utils.get_predict_dataset(df, win=win, use_case=use_case, shift=shift, database_name=database_name, gradient=gradient,)
        # .prefetch(
            # tf.data.experimental.AUTOTUNE)
    if debug:
        ds = ds.take(10)
    # import ipdb; ipdb.set_trace()
    metrics_original = defaultdict(dict)
    # import ipdb; ipdb.set_trace()
    if embedding_flag:
        predictions = save_embedding_respiratory_predictions(
            ds=ds,
            group=group,
            model=model,
            evaluate_dir=evaluate_dir,
            batch_size=batch_size,
            verbose=verbose,
        )
    else:
        predictions = save_original_respiratory_predictions(
            ds=ds,
            group=group,
            model=model,
            evaluate_dir=evaluate_dir,
            batch_size=batch_size,
            verbose=verbose,
        )
    # if group != "test":
    #     predictions_original = save_original_respiratory_predictions(
    #         ds=ds,
    #         group=group,
    #         model=model,
    #         evaluate_dir=evaluate_dir,
    #         batch_size=batch_size,
    #         verbose=verbose,
    #         gradient=gradient,
    #     )


    # elif not train_mode:
    #     predictions_original = save_original_respiratory_predictions(
    #         ds, group, model, evaluate_dir, batch_size, verbose, gradient
    #     )
    # elif train_mode == "on_all":
    #     predictions_original = save_original_predictions_on_all(
    #         ds, group, model, evaluate_dir, batch_size, verbose
    #     )
    #     save_required_format(predictions_original, original_df)

    return metrics_original


