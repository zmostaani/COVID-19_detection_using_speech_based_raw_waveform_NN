#!/usr/bin/env python

import numpy as np
import pickle
import plot_utils



def plot_figures(models_dir, models, group, pearson_thr, criteria, scaling, start, stop, shift, breathing, histogram, speech):
    """
    This function plots
    ground truth vs predicted breathing signal if breathing==True.
    ground truth and speech signal if speech==True.
    histogram of ground truth and predicted values for breathing signal if histogram==True.
    """
    for item in models.keys():
        print(item)
        model_dir = models_dir + item

        prediction_test = f"{model_dir}/predictions_{group}_{scaling}.pkl"
        with open(prediction_test, "rb") as f:
            predictions_test = pickle.load(f)

        desired_pearson = plot_utils.find_criteria_pearson(
            predictions_test, thr=pearson_thr, criteria=criteria
        )
        pearson_wanted = np.sort(desired_pearson["pearson"].values)[-1]
        filename, label, prediction, audio_frames = plot_utils.return_data_for_plot(
            predictions_test, pearson_wanted
        )

        plot_filename = filename.split("/")[-1]
        figsize = (7, 5)

        if criteria == "lower":
            thr = pearson_thr
        else:
            thr = "None"

        if breathing:
            plot_utils.plot_breathing(
                prediction,
                label,
                start,
                stop,
                shift,
                plot_filename,
                pearson_wanted,
                model_dir,
                criteria,
                scaling,
                figsize,
                thr,
            )
            print(
                f"breathing signal figure for model {item} and criteria {criteria} is saved"
            )

        if histogram:
            plot_utils.plot_histogram(
                prediction,
                label,
                plot_filename,
                pearson_wanted,
                model_dir,
                criteria,
                scaling,
                figsize,
                thr,
            )
            print(
                f"histogram for breathing signal figure model {item} and criteria {criteria} is saved"
            )

        if speech:
            plot_utils.plot_speech(
                audio_frames,
                label,
                start,
                stop,
                shift,
                plot_filename,
                pearson_wanted,
                model_dir,
                criteria,
                scaling,
                figsize,
                thr,
            )
            print(f"speech signal model {item} and criteria {criteria} is saved")

    return

if __name__ == '__main__':

    # models_dir = "/path_to_experiments/speech/breathing_philips/downsampled/tf_models/"
    # models_dir = "/path_to_experiments/speech/breathing_philips/downsampled/gradient/tf_models/"
    # models_dir = "/path_to_experiments/speech/compare2020-bsc/tf_models/"
    # models_dir = "/path_to_experiments/speech/compare2020-bsc/gradient/tf_models/"
    # models_dir = "/path_to_experiments/speech/cross_database_ucl_philips/tf_models/mix/"
    # models_dir = "/path_to_experiments/speech/cross_database_ucl_philips/evaluations/philips_ds/"
    # models_dir = "/path_to_experiments/speech/cross_database_ucl_philips/evaluations/ucl/"


    models_dir = '/path_to_experiments/speech/compare2020-bsc/tf_models/Interspeech-report/used_models/'
    models = {
        "model_45_corr2": "win:3, , corr_win: 512, loss: corr2, gradient: F",
    }

    pearson_thr = 0.3
    group = "test"
    criterias = ["min", "max", "lower"]
    scaling = ["original", "scaled-one", "scaled-label", "original_shifted", "scaled-one_shifted", "scaled-label_shifted"]
    start = 100
    stop = 800
    shift = 0.04

    plot_figures(models_dir=models_dir, models=models, group=group, pearson_thr=pearson_thr, criteria=criterias[0], scaling=scaling[0], start=start, stop=stop, shift=shift, breathing=True, histogram=False, speech=True)
    print(f"plots for criteria {criterias[0]} and scaling {scaling[0]}")

    # plot_figures(models_dir, models, pearson_thr, criterias[0], scaling[1], start, stop, shift, breathing=True, histogram=False, speech=False)
    # print(f"plots for criteria {criterias[0]} and scaling {scaling[1]}")

    # plot_figures(models_dir, models, pearson_thr, criterias[0], scaling[2], start, stop, shift, breathing=True, histogram=False, speech=False)
    # print(f"plots for criteria {criterias[0]} and scaling {scaling[2]}")

    plot_figures(models_dir=models_dir, models=models, group=group, pearson_thr=pearson_thr, criteria=criterias[1], scaling=scaling[0], start=start, stop=stop, shift=shift, breathing=True, histogram=False, speech=True)
    print(f"plots for criteria {criterias[1]} and scaling {scaling[0]}")

    # plot_figures(models_dir, models, pearson_thr, criterias[1], scaling[1], start, stop, shift, breathing=True, histogram=False, speech=False)
    # print(f"plots for criteria {criterias[1]} and scaling {scaling[1]}")

    # plot_figures(models_dir, models, pearson_thr, criterias[1], scaling[2], start, stop, shift, breathing=True, histogram=False, speech=False)
    # print(f"plots for criteria {criterias[1]} and scaling {scaling[2]}")
    # plot_figures(models_dir, models, pearson_thr, criterias[1], scaling[2], start, stop, breathing=True, histogram=False, speech=True)
    # plot_figures(models_dir, models, pearson_thr, criterias[1], scaling[3], start, stop, breathing=True, histogram=False, speech=True)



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

        # "model_01_corr_mse_ucl_gradient": "win:2, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_02_corr_mse_ucl_gradient": "win:2, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_03_corr_mse_ucl_gradient": "win:2, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_04_corr_mse_ucl_gradient": "win:3, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_05_corr_mse_ucl_gradient": "win:3, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_06_corr_mse_ucl_gradient": "win:3, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_07_corr_mse_ucl_gradient": "win:4, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_08_corr_mse_ucl_gradient": "win:4, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_09_corr_mse_ucl_gradient": "win:4, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_10_mse_ucl_gradient": "win:2, loss: mse, batch: 32, gradient: T",
        # "model_11_mse_ucl_gradient": "win:3, loss: mse, batch: 32, gradient: T",
        # "model_12_mse_ucl_gradient": "win:4, loss: mse, batch: 32, gradient: T",
        # "model_01_corr_ucl_gradient": "win:2, , corr_win: 400, loss: corr, gradient: T",
        # "model_02_corr_ucl_gradient": "win:2, , corr_win: 512, loss: corr, gradient: T",
        # "model_03_corr_ucl_gradient": "win:2, , corr_win: 1024, loss: corr, gradient: T",
        # "model_04_corr_ucl_gradient": "win:3, , corr_win: 400, loss: corr, gradient: T",
        # "model_05_corr_ucl_gradient": "win:3, , corr_win: 512, loss: corr, gradient: T",
        # "model_06_corr_ucl_gradient": "win:3, , corr_win: 1024, loss: corr, gradient: T",
        # "model_07_corr_ucl_gradient": "win:4, , corr_win: 400, loss: corr, gradient: T",
        # "model_08_corr_ucl_gradient": "win:4, , corr_win: 512, loss: corr, gradient: T",
        # "model_09_corr_ucl_gradient": "win:4, , corr_win: 1024, loss: corr, gradient: T",

        # "model_01_corr_mse_mix": "win:2, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_02_corr_mse_mix": "win:2, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_03_corr_mse_mix": "win:2, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_04_corr_mse_mix": "win:3, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_05_corr_mse_mix": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_06_corr_mse_mix": "win:3, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_07_corr_mse_mix": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_08_corr_mse_mix": "win:4, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_09_corr_mse_mix": "win:4, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_10_mse_mix": "win:2, loss: mse, batch: 32, gradient: F",
        # "model_11_mse_mix": "win:3, loss: mse, batch: 32, gradient: F",
        # "model_12_mse_mix": "win:4, loss: mse, batch: 32, gradient: F",
        # "model_01_corr_mix": "win:2, , corr_win: 400, loss: corr, gradient: F",
        # "model_02_corr_mix": "win:2, , corr_win: 512, loss: corr, gradient: F",
        # "model_03_corr_mix": "win:2, , corr_win: 1024, loss: corr, gradient: F",
        # "model_04_corr_mix": "win:3, , corr_win: 400, loss: corr, gradient: F",
        # "model_05_corr_mix": "win:3, , corr_win: 512, loss: corr, gradient: F",
        # "model_06_corr_mix": "win:3, , corr_win: 1024, loss: corr, gradient: F",
        # "model_07_corr_mix": "win:4, , corr_win: 400, loss: corr, gradient: F",
        # "model_08_corr_mix": "win:4, , corr_win: 512, loss: corr, gradient: F",
        # "model_09_corr_mix": "win:4, , corr_win: 1024, loss: corr, gradient: F",

        # "model_01_corr_mse_mix_gradient": "win:2, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_02_corr_mse_mix_gradient": "win:2, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_03_corr_mse_mix_gradient": "win:2, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_04_corr_mse_mix_gradient": "win:3, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_05_corr_mse_mix_gradient": "win:3, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_06_corr_mse_mix_gradient": "win:3, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_07_corr_mse_mix_gradient": "win:4, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_08_corr_mse_mix_gradient": "win:4, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_09_corr_mse_mix_gradient": "win:4, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_10_mse_mix_gradient": "win:2, loss: mse, batch: 32, gradient: T",
        # "model_11_mse_mix_gradient": "win:3, loss: mse, batch: 32, gradient: T",
        # "model_12_mse_mix_gradient": "win:4, loss: mse, batch: 32, gradient: T",
        # "model_01_corr_mix_gradient": "win:2, , corr_win: 400, loss: corr, gradient: T",
        # "model_02_corr_mix_gradient": "win:2, , corr_win: 512, loss: corr, gradient: T",
        # "model_03_corr_mix_gradient": "win:2, , corr_win: 1024, loss: corr, gradient: T",
        # "model_04_corr_mix_gradient": "win:3, , corr_win: 400, loss: corr, gradient: T",
        # "model_05_corr_mix_gradient": "win:3, , corr_win: 512, loss: corr, gradient: T",
        # "model_06_corr_mix_gradient": "win:3, , corr_win: 1024, loss: corr, gradient: T",
        # "model_07_corr_mix_gradient": "win:4, , corr_win: 400, loss: corr, gradient: T",
        # "model_08_corr_mix_gradient": "win:4, , corr_win: 512, loss: corr, gradient: T",
        # "model_09_corr_mix_gradient": "win:4, , corr_win: 1024, loss: corr, gradient: T",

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
