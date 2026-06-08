#!/usr/bin/env python

import numpy as np
import pandas as pd
import os
import pickle
import arff

def prepare_header(num_features=10, time_frames=None):
    feature_names = []
    for i in range(num_features):
        feature_names.append(f"feature_{i}")
    if time_frames:
        names = [ "timeFrame", *feature_names, "class"]
    else:
        names = [*feature_names, "class"]

    return names

def prepare_utterance_df(data, label, column_names, time_frames=None, shift=0.04):
    out_name = data["filename"].split("/")[-1].split(".")[0]
    labels = np.ones(data["embedding_to_arff"].shape[0]) * label
    file_name = np.repeat(out_name, data["embedding_to_arff"].shape[0])

    if time_frames:
        timeFrame = np.asarray(np.round(np.arange(0,len(data["embedding_resp"]))*shift, 2))
        arrays = (timeFrame, data["embedding_resp"], labels) #file_name,
    else:
        arrays = (data["embedding_to_arff"], labels) #file_name,
    df_data = np.column_stack(arrays)

    df = pd.DataFrame(df_data, columns=column_names)
    df_names = pd.DataFrame(file_name, columns=["file_name"])

    df_utterance = pd.concat([df_names, df], axis=1)

    # print(out_name)

    return df_utterance, out_name

def get_relation_features(trained_database, setup):

    if trained_database == "philips_ds":
        models = {
            "model_05_corr_mse_philips_ds": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
            "model_11_mse_philips_ds": "win:3, loss: mse, batch: 32, gradient: F",
            "model_05_corr_philips_ds": "win:3, , corr_win: 512, loss: corr, gradient: F",
        }
        num_features = 10
        if setup == "embedding":
            relation = "Breathing Pattern Embedding"
        elif setup == "functionals/mean":
            relation = "Breathing Pattern Embedding Functionals (mean)"
        elif setup == "functionals/mean-std":
            relation = "Breathing Pattern Embedding Functionals (mean, std)"
            num_features = 20

    elif trained_database == "ami":
        models = {"dnn_5_S_CNN_Raw_cnn10-no-norm_context12_ami": "context:250ms"}
        num_features = 1024
        if setup == "embedding":
            relation = "Phoneme Embedding"
        elif setup == "functionals/mean":
            relation = "Phoneme Embedding Functionals (mean)"
        elif setup == "functionals/mean-std":
            relation = "Phoneme Embedding Functionals (mean, std)"
            num_features = 2048

    return models, relation, num_features

def prepare_utterance_arff(df_file_list, predictions_file, column_names, arff_dir_single, relation):
    dfs = []
    for loc in range(len(df_file_list)):

        label = df_file_list.loc[loc]["label"]
        data = predictions_file.loc[loc]

        df_utterance, out_name = prepare_utterance_df(data, label, column_names)
        dfs.append(df_utterance)

        if arff_dir_single:
            out_file = f"{arff_dir}/{out_name}.arff"
        # out_file = f"{arff_dir}/{out_name}.csv"
            # relation = "Breathing Pattern Embedding"

            arff.dump(out_file
              , df_utterance.values
              , relation=relation
              , names=df_utterance.columns)
            df_utterance.to_csv(out_file, index=False)

    return dfs

def create_down_sample(x, down_sample=10):
    out = x[::down_sample]
    return out

def create_mean_std(x):
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    concatenated = np.concatenate((mean, std), axis=0)
    return concatenated

def prepare_arff_functionals(predictions_file, df_file_list, column_names):
    predictions_file["embedding_to_arff"] = predictions_file["embedding_resp"].apply(lambda x: create_mean_std(x))
    predictions_file["filename"] = predictions_file["filename"].apply(lambda x: x.split("/")[-1].split(".")[0])
    predictions_file["class"] = df_file_list["label"]
    predictions_file = predictions_file.drop(["embedding_resp"], axis=1)

    columns = ["filename"] +  column_names

    df_to_series = predictions_file.embedding_to_arff.apply(pd.Series)
    df_for_arff = pd.concat([predictions_file["filename"], df_to_series, predictions_file["class"]], axis=1)
    df_for_arff.columns = columns

    return df_for_arff

if __name__ == '__main__':

    track = "cough"
    file_list_dir = '/path_to_experiments/speech/icassp_2022_covid_detection/file_lists'
    database_name = "dicova2"
    # trained_database = "philips_ds"
    trained_database = "ami"
    # evaluate_dir = f'/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/{database_name}/{track}/{trained_database}'
    evaluate_dir = f'/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/{database_name}/{track}/{trained_database}'
    train_mode = "cv"

    setup = "embedding"
    down_sample = None
    num_samples = 10
    save_aggegate = None

    # setup = "functionals/mean-std"
    # down_sample = None
    # save_aggegate = True


    models, relation, num_features = get_relation_features(trained_database=trained_database, setup=setup)

    for model in models.keys():
        column_names = prepare_header(num_features=num_features)

        for fold in range(1):
        # for fold in range(5):
            feature_folder = f"{evaluate_dir}/{model}/{train_mode}/fold_{fold+1}/embedding_predictions"
            arff_dir = f"{feature_folder}/{setup}/arff"
            os.makedirs(arff_dir, exist_ok=True)

            # for group in ["test"]: # "train", "devel", "test"
            for group in ["devel"]: # "train", "devel", "test"
                file_name = f"{file_list_dir}/{database_name}/{track}/train_mode_{train_mode}/fold_{fold+1}/{group}.csv"
                df_file_list = pd.read_csv(file_name)
                prediction_file = f"{feature_folder}/embedding_predictions_{group}.pkl"
                with open(prediction_file, "rb") as f:
                    predictions_file = pickle.load(f)
                if setup == "embedding":
                    if down_sample:
                        predictions_file["embedding_to_arff"] = predictions_file["embedding_resp"].apply(lambda x: create_down_sample(x, down_sample=num_samples))
                        arff_dir_single = None
                    else:
                        predictions_file["embedding_to_arff"] = predictions_file["embedding_resp"]
                        arff_dir_single = f"{evaluate_dir}/{model}/{train_mode}/embedding_arff"
                        if group == "test":
                            arff_dir_single = f"{arff_dir_single}/test"
                    dfs = prepare_utterance_arff(df_file_list, predictions_file, column_names, arff_dir_single, relation)
                    df_aggregate = pd.concat(dfs, ignore_index=True)

                elif setup == "functionals/mean-std":
                    df_aggregate = prepare_arff_functionals(predictions_file=predictions_file, df_file_list=df_file_list, column_names=column_names)


                out_file = f"{arff_dir}/{group}.arff"
                # print(out_file)
                if save_aggegate:
                    arff.dump(out_file
                    , df_aggregate.values
                    , relation=relation
                    , names=df_aggregate.columns)

                    print(f"arff file for group {group} is saved.")
