#!/usr/bin/env python
# This script prepares the list of files for interspeech compare ccs and css datasets experiments.
from bob.extension import rc
import pandas as pd
import numpy as np

def to_float(x):
    if x == "negative":
        x = float(0)
    elif x == "positive":
        x = float(1)
    else:
        x = float("nan")
    return x


def prepare_filelist(df, fraction, out_dir, train_mode):

    df_nocovid_train = df[(df['label'] == 0) & (df['audio_name'].str.contains("train"))]
    df_covid_train = df[(df['label'] == 1) & (df['audio_name'].str.contains("train"))]

    df_devel_nocovid_train = df_nocovid_train.sample(frac=fraction)
    df_train_nocovid_train = df_nocovid_train.drop(df_devel_nocovid_train.index)

    df_devel_covid_train = df_covid_train.sample(frac=fraction)
    df_train_covid_train = df_covid_train.drop(df_devel_covid_train.index)

    df_train_covid_train = pd.concat([df_train_covid_train] * int(np.floor(len(df_train_nocovid_train) / len(df_train_covid_train))))
    df_devel_covid_train = pd.concat([df_devel_covid_train] * int(np.floor(len(df_devel_nocovid_train) / len(df_devel_covid_train))))

    print(f"df_train_nocovid_train: {len(df_train_nocovid_train)}")
    print(f"df_devel_nocovid_train: {len(df_devel_nocovid_train)}")
    print(f"df_train_covid_train: {len(df_train_covid_train)}")
    print(f"df_devel_covid_train: {len(df_devel_covid_train)}")

    if not train_mode:

        df_train = pd.concat([df_train_covid_train, df_train_nocovid_train]).sort_index()
        df_devel = pd.concat([df_devel_covid_train, df_devel_nocovid_train]).sort_index()
        df_test = df[df['audio_name'].str.contains("devel")]

    elif train_mode == "on_all":

        df_nocovid_devel = df[(df['label'] == 0) & (df['audio_name'].str.contains("devel"))]
        df_covid_devel = df[(df['label'] == 1) & (df['audio_name'].str.contains("devel"))]

        df_devel_nocovid_devel = df_nocovid_devel.sample(frac=fraction)
        df_train_nocovid_devel = df_nocovid_devel.drop(df_devel_nocovid_devel.index)

        df_devel_covid_devel = df_covid_devel.sample(frac=fraction)
        df_train_covid_devel = df_covid_devel.drop(df_devel_covid_devel.index)

        df_train_covid_devel = pd.concat([df_train_covid_devel] * int(np.floor(len(df_train_nocovid_devel) / len(df_train_covid_devel))))
        df_devel_covid_devel = pd.concat([df_devel_covid_devel] * int(np.floor(len(df_devel_nocovid_devel) / len(df_devel_covid_devel))))

        print(f"df_train_nocovid_devel: {len(df_train_nocovid_devel)}")
        print(f"df_devel_nocovid_devel: {len(df_devel_nocovid_devel)}")
        print(f"df_train_covid_devel: {len(df_train_covid_devel)}")
        print(f"df_devel_covid_devel: {len(df_devel_covid_devel)}")

        df_train = pd.concat([df_train_covid_train, df_train_nocovid_train, df_train_covid_devel, df_train_nocovid_devel]).sort_index()
        df_devel = pd.concat([df_devel_covid_train, df_devel_nocovid_train, df_devel_covid_devel, df_devel_nocovid_devel]).sort_index()
        df_test = df[df['audio_name'].str.contains("test")]

    else:
        raise ValueError(str(train_mode))

    df_train.to_csv(f"{out_dir}/train_mode_{train_mode}/train.csv", index=False)
    df_devel.to_csv(f"{out_dir}/train_mode_{train_mode}/devel.csv", index=False)
    df_test.to_csv(f"{out_dir}/train_mode_{train_mode}/test.csv", index=False)

    # return df_train, df_devel, df_test


if __name__ == '__main__':

	root_dir = rc["ComParE2021_CCS"]
	train_mode = None
	fraction = 0.1
	out_dir = "/path_to_experiments/speech/interspeeh_compare_2021/file_lists/CCS"

	train_labels = pd.read_csv(f"{root_dir}/lab/train.csv", converters={"label": to_float},)
	devel_labels = pd.read_csv(f"{root_dir}/lab/devel.csv", converters={"label": to_float},)
	test_labels = pd.read_csv(f"{root_dir}/lab/test.csv", converters={"label": to_float},)

	df = pd.concat([train_labels, devel_labels, test_labels], ignore_index=True)
	df["audio_name"] = df["filename"].apply(lambda x: f"{root_dir}/wav/" + x)
	df = df.drop(["filename"], axis=1)
	df = df[['audio_name','label']]

	print(f"preparing filelist for database {root_dir} and train_mode {train_mode}")
	prepare_filelist(df=df, fraction=fraction, out_dir=out_dir, train_mode=train_mode)
