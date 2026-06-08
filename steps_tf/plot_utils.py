#!/usr/bin/env python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import json


def find_criteria_pearson(predictions, thr=0.2, thr_range=0.01, criteria="lower"):
    if criteria == "lower":
        desired_pearson = predictions[predictions["pearson"] < thr]
    # if criteria == "higher":
    #     desired_pearson = predictions[predictions["pearson"] > thr]
    if criteria == "equal":
        desired_pearson = predictions[np.abs(predictions["pearson"] - thr) <= thr_range]
    if criteria == "max":
        desired_pearson = predictions[
            predictions["pearson"] == np.max(predictions["pearson"])
        ]
    if criteria == "min":
        desired_pearson = predictions[
            predictions["pearson"] == np.min(predictions["pearson"])
        ]
    return desired_pearson


def return_data_for_plot(prediction_data, pearson, shift=0.01):
    ind = prediction_data[prediction_data["pearson"] == pearson].index[0]
    filename = prediction_data["filename"][ind]
    label = prediction_data["label"][ind]
    prediction = prediction_data["prediction"][ind]

    raw = tf.io.read_file(filename)
    audio, sample_rate = tf.audio.decode_wav(
        raw, desired_channels=1,
    )
    # shift = 0.01
    frame_step = int(shift * float(sample_rate))
    audio = tf.reshape(audio, (audio.shape[0],))
    audio_frames = tf.signal.frame(
        audio, frame_length=frame_step, frame_step=frame_step
    )

    return filename, label, prediction, audio_frames


def plot_breathing(
    prediction,
    label,
    start,
    stop,
    shift,
    filename,
    pearson,
    out_dir,
    criteria,
    scaling,
    figsize,
    th=None,

):

    fig, ax = plt.subplots(1, constrained_layout=True, figsize=figsize)
    line1 = ax.plot(prediction[start:stop], "r", alpha=0.4, label="prediction")
    line2 = ax.plot(label[start:stop], alpha=1, label="ground truth", linewidth=2.0)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]

    plt.legend(lines, labels, numpoints=1, loc=1)

    time_start = start * shift
    time_stop = stop * shift
    num = 6
    labels = np.linspace(time_start, time_stop, num=num)
    labels = [f"{l:.1f}" for l in labels]
    locs = np.linspace(0, len(label[start:stop]), num=num)
    plt.xticks(locs, labels)
    plt.title("breathing signal")
    # plt.title(
    #     f"breathing for {filename} from {time_start}s to {time_stop}s. Pearson: {pearson:.4f}"
    # )
    plt.savefig(
        f"{out_dir}/breathing_{filename}_{scaling}_{criteria}_{th}.png",
        bbox_inches="tight",
    )
    plt.close()


def plot_speech(
    audio_frames,
    label,
    start,
    stop,
    shift,
    filename,
    pearson,
    out_dir,
    criteria,
    scaling,
    figsize,
    th=None,
):
    audio_cut = audio_frames[start:stop, :]
    audio_cut = tf.reshape(audio_cut, [-1])

    time_start = start * shift
    time_stop = stop * shift
    num = 6
    labels = np.linspace(time_start, time_stop, num=num)
    labels = [f"{l:.1f}" for l in labels]

    fig, (ax1, ax2) = plt.subplots(2, constrained_layout=True, figsize=figsize)
    plt.sca(ax1)
    ax1.plot(audio_cut, alpha=0.7, label="speech waveform")
    ax1.set_title("speech waveform")
    locs = np.linspace(0, len(audio_cut), num=num)
    plt.xticks(locs, labels)

    plt.sca(ax2)
    ax2.plot(label[start:stop], "r", label="breathing signal")
    ax2.set_title("breathing signal")
    locs = np.linspace(0, len(label[start:stop]), num=num)
    plt.xticks(locs, labels)

    # plt.suptitle(
    #     f"speech and breathing signal for {filename} from {time_start}s to {time_stop}s. Pearson: {pearson:.4f}",
    #     ha="center",
    #     va="bottom",
    # )
    plt.savefig(
        f"{out_dir}/speech_{filename}_{scaling}_{criteria}_{th}.png", bbox_inches="tight"
    )
    plt.close()


def plot_histogram(
    prediction,
    label,
    filename,
    pearson,
    out_dir,
    criteria,
    scaling,
    figsize,
    th=None,
):
    #     import matplotlib.pyplot as plt

    bins = np.linspace(-1, 1, 20)
    fig, ax = plt.subplots(1, constrained_layout=False, figsize=figsize)
    mean_pred = np.mean(prediction)
    mean_lab = np.mean(label)

    prediction_mean = prediction - mean_pred
    label_mean = label - mean_lab

    ax.hist([prediction_mean, label_mean], bins, label=["prediction", "ground truth"])
    plt.legend(loc="upper left")
    # plt.title(
    #     f"histogram for prediction and labels for breathing for {filename}. Pearson: {pearson:.4f}"
    # )
    plt.savefig(
        f"{out_dir}/histogram_{filename}_{scaling}_{criteria}_{th}.png",
        bbox_inches="tight",
    )
    plt.close()


def return_metrics_from_json(metrics_json_file):

    with open(metrics_json_file, "r") as f:
        metrics = json.load(f)

    mse_on_all = metrics["mse"]["on_all"]
    pearson_average = metrics["pearson"]["average"]
    pearson_on_all = metrics["pearson"]["on_all"]

    mse_shifted_on_all = metrics["mse_shifted"]["on_all"]
    pearson_shifted_average = metrics["pearson_shifted"]["average"]
    pearson_shifted_on_all = metrics["pearson_shifted"]["on_all"]

    return (
        mse_on_all,
        pearson_average,
        pearson_on_all,
        mse_shifted_on_all,
        pearson_shifted_average,
        pearson_shifted_on_all,
    )



## There lines have been used to prepare the plots for the interspeech 2021 paper. copied them from notebooks to deal with later.
# model_name = 'model_04_corr_ucl'
# # model_name = 'model_03_corr_philips_ds'
# database_name = "dicova_t2_count"
# trained_database = "ucl"
# # trained_database = "philips_ds"
# group = "test"
# folds = ["fold_1", "fold_2", "fold_3", "fold_4", "fold_5"]
# fold = "fold_2"

# evaluate_dir = f'/path_to_experiments/speech/interspeech-compare-2021/evaluations/until_April_2/{database_name}/{trained_database}/{model_name}'



# fig, ax = plt.subplots(figsize=(3, 3))
# tprs = []
# fprs = []
# aucs = []
# mean_fpr = np.linspace(0, 1, 100)
# for fold in folds:
#     predictions_decision = f'{evaluate_dir}/cv/{fold}/svm_original/class_decision_distance_{group}_svm_original_None_None.csv'
#     predictions = f'{evaluate_dir}/cv/{fold}/svm_original/class_predictions_{group}_svm_original_None_None.csv'
#     out_dir = f"/path_to_experiments/speech/interspeeh_compare_2021/file_lists/dicova_t2_count/train_mode_cv/{fold}"
#     labels = f'{out_dir}/test.csv'

#     predictions_df = pd.read_csv(predictions)
#     predictions_decision_df = pd.read_csv(predictions_decision)
#     labels_df = pd.read_csv(labels)

#     decision_distance = np.asarray(predictions_decision_df["decision_distance"])
#     preds = np.asarray(predictions_df["prediction"])
#     y = np.asarray(labels_df["label"])

#     fpr, tpr, thresholds = metrics.roc_curve(y, decision_distance, pos_label=1)
#     ax.plot(fpr, tpr, label=f'ROC {fold}', alpha=0.3, lw=1,)
#     interp_tpr = np.interp(mean_fpr, fpr, tpr)
#     interp_tpr[0] = 0.0
#     tprs.append(interp_tpr)
#     auc = metrics.auc(fpr, tpr)
#     aucs.append(auc)


# ax.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r',
#         label='Chance', alpha=.8)

# mean_tpr = np.mean(tprs, axis=0)
# mean_tpr[-1] = 1.0
# mean_auc = metrics.auc(mean_fpr, mean_tpr)
# std_auc = np.std(aucs)
# ax.plot(mean_fpr, mean_tpr, color='b',
#         label=r'Mean ROC (AUC = %0.2f $\pm$ %0.2f)' % (mean_auc, std_auc),
#         lw=2, alpha=.8)

# std_tpr = np.std(tprs, axis=0)
# tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
# tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
# ax.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=.2,
#                 label=r'$\pm$ 1 std. dev.')

# ax.set(xlim=[-0.05, 1.05], ylim=[-0.05, 1.05],
#        ) # title="Receiver operating characteristic",
# # ax.legend(loc="lower right")
# plt.legend(bbox_to_anchor=(1,1), loc="upper left")
# out_dir = f'/path_to_experiments/speech/reports/interspeech_2021/resp_prediction/imgs/paper'
# plt.savefig(
#     f"{out_dir}/auc_dicova_{model_name}_svm_original.pdf", bbox_inches="tight",
# )

# plt.show()


# def plot_speech_resp(
#     prediction_file,
#     model,
#     out_dir,
#     figsize=(7,5),
# ):

# #     print(prediction_file)
#     filename = prediction_file["filename"]
# #     print(filename)
#     sample_rate = 16000
#     raw = tf.io.read_file(filename)
#     audio, _ = tf.audio.decode_wav(raw, desired_channels=1)

#     # If the length of audio file is not at least 2*win, repeat the audio file.
#     # normally this shouldn't be necessary since I chose files without repetition for plotting but is here for caution
#     if tf.shape(audio)[0] < int(2 * win * sample_rate):
#         audio_original = audio
#         while tf.shape(audio)[0] < int(2 * win * sample_rate):
#             audio = tf.concat([audio, audio_original],axis=0)
#     audio = tf.reshape(audio, (-1,))

#     resp = prediction_file["resp_prediction"]
# #     print(resp.shape)

# #     print(prediction_file["label"])
#     if prediction_file["label"]==0:
#         covid_flag = "nocovid"
#     else:
#         covid_flag = "covid"
#     print(covid_flag)
#     start = 0
#     stop = resp.shape[0]
#     shift = 0.04


#     time_start = start * shift
#     time_stop = stop * shift
#     num = 6
#     labels = np.linspace(time_start, time_stop, num=num)
#     labels = [f"{l:.1f}" for l in labels]
#     fig, (ax1, ax2) = plt.subplots(2, constrained_layout=True, figsize=figsize)
#     plt.sca(ax1)
#     ax1.plot(audio, alpha=0.7, label="Audio")
#     ax1.set_title("Audio", fontweight="bold")
#     locs = np.linspace(0, len(audio), num=num)
#     plt.xticks(locs, labels)

#     plt.sca(ax2)
#     ax2.plot(resp, "r", label="Estimated Breathing Pattern")
#     ax2.set_title("Estimated Breathing Pattern", fontweight="bold" )
#     locs = np.linspace(0, len(resp[start:stop]), num=num)
#     plt.xticks(locs, labels)

#     filename = filename.split('/')[-1].split('.')[0]
# #     print(filename)
# #     plt.suptitle(
# #         f"speech and breathing signal for model {model} and file {filename}. {covid_flag}",
# #         ha="center",
# #         va="bottom",
# #     )
#     plt.savefig(
#         f"{out_dir}/speech_resp_{model}_{filename}_{covid_flag}.pdf", bbox_inches="tight"
#     )
# #     plt.close()
