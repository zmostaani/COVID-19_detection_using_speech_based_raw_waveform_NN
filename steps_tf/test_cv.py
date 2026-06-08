#!/usr/bin/env python
# debug me with
# python -m IPython --pdb -- test.py -vvv generated/config_model_test.py --debug
# python -m IPython --pdb -- test_cv.py -vvv generated_cdb/config_model_01_corr_mse_test_train_on_philips_ds_test_on_dicova_t2_count.py --debug

import tensorflow as tf
import pandas as pd
from bob.extension.scripts.click_helper import (
    ConfigCommand,
    ResourceOption,
    verbosity_option,
    log_parameters,
)
import click
# from pprint import pprint
# import os
import logging

from bob.extension import rc

import utils
import utils_evaluation

logger = logging.getLogger("bob")


@click.command(cls=ConfigCommand)
@click.option("--train-mode", required=False, cls=ResourceOption)
@click.option("--database-name", required=True, cls=ResourceOption)
@click.option("--model-dir", required=True, cls=ResourceOption)
@click.option("--evaluate-dir", required=False, cls=ResourceOption)
@click.option("--file-list-dir", required=True, cls=ResourceOption)
@click.option("--loss", default="mse", cls=ResourceOption)
@click.option("--win", required=True, type=click.FLOAT, cls=ResourceOption)
@click.option("--gradient", default=False, is_flag=True, cls=ResourceOption)
@click.option("--batch-norm", default=False, is_flag=True, cls=ResourceOption)
@click.option("--batch-size", default=32, type=click.INT, cls=ResourceOption)
@click.option("--debug", default=False, is_flag=True, cls=ResourceOption)
@click.option("--layer-embedding", required=False, cls=ResourceOption)
@click.option("--use-case", default="bpe", cls=ResourceOption)
@click.option("--track", default="speech", cls=ResourceOption)
@click.option("--shift", default=0.04, type=click.FLOAT, cls=ResourceOption)
@click.option("--embedding-flag", default=False, is_flag=True, cls=ResourceOption)
@verbosity_option(cls=ResourceOption)
def test(
    train_mode,
    database_name,
    model_dir,
    evaluate_dir,
    file_list_dir,
    loss,
    win,
    gradient,
    batch_norm,
    batch_size,
    debug,
    verbose,
    layer_embedding,
    embedding_flag,
    use_case,
    track,
    shift,
    config=None,
    dump_config=None,
):

    # import ipdb; ipdb.set_trace()
    log_parameters(logger)
    # load best model
    if use_case == "phone":
        checkpoint = f"{model_dir}/dnn.nnet.h5"
        model = tf.keras.models.load_model(checkpoint)
    else:
        checkpoint = f"{model_dir}/best/weights"
        model = utils.CNN(win=win, batch_norm=batch_norm)
        model.load_weights(
            checkpoint
        ).assert_existing_objects_matched().expect_partial()


    if layer_embedding != None:
        model = tf.keras.models.Model(
                inputs=model.inputs,
                outputs=model.get_layer(name=layer_embedding).output,
            )
        embedding_flag = True

    if not evaluate_dir:
        evaluate_dir = model_dir

    for fold in range(5):
    # for fold in [2]:

        evaluate_dir_new = f"{evaluate_dir}/cv/fold_{fold+1}"
        file_list_dir_new = (
            f"{file_list_dir}/{database_name}/{track}/train_mode_{train_mode}/fold_{fold+1}"
        )

        for group in ["train", "devel", "test"]: # "train", "devel", "test", "all"

            if type(database_name) == list:
                print("database_name is a list")
                if len(database_name) == 2:
                        dfs = []
                        for database in database_name:
                            df = utils.return_df(file_list_dir=file_list_dir_new, group=group, database_name=database, train_mode=train_mode)
                            dfs.append(df)
                        dfs = pd.concat(dfs, sort=False)

            else:
                dfs = utils.return_df(file_list_dir=file_list_dir_new, group=group, database_name=database_name, train_mode=train_mode)

        # for group in ["all"]:
            _ = utils_evaluation.evaluate_method(
                df=dfs,
                win=win,
                gradient=gradient,
                group=group,
                model=model,
                evaluate_dir=evaluate_dir_new,
                database_name=database_name,
                train_mode=train_mode,
                verbose=verbose,
                batch_size=batch_size,
                debug=debug,
                embedding_flag=embedding_flag,
                use_case=use_case,
                shift=shift,
                )


if __name__ == "__main__":
    test()
