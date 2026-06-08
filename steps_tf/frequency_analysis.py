#!/usr/bin/python3

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

import utils
os.system("export LD_LIBRARY_PATH=$HOME/.local/lib:$LD_LIBRARY_PATH")



# models = {
#     "model_27": "win:4, aug:0, 0.001, 0.002",
# }
# models_dir = "/path_to_experiments/speech/compare2020-bsc/tf_models/"


def load_save_weights(model_dir, use_case, win=3, batch_norm=32):

    model_name = model_dir.split('/')[-1]
    out_dir = f"{model_dir}/frequency_response"
    file_dir = f"{out_dir}/conv_1_ws_{model_name}.txt"

    if not os.path.exists(file_dir):
        os.makedirs(out_dir, exist_ok=True)
        if use_case == "phone":
            checkpoint = f"{model_dir}/dnn.nnet.h5"
            model = tf.keras.models.load_model(checkpoint)
            conv1_wts = np.squeeze(model.layers[2].get_weights()[0], axis=1)
        else:
            checkpoint = f"{model_dir}/best/weights"
            model = utils.CNN(win=win, batch_norm=batch_norm)
            model.load_weights(
                checkpoint
            ).assert_existing_objects_matched().expect_partial()
            conv1_wts = np.squeeze(model.layers[0].get_weights()[0], axis=1)
        # import ipdb; ipdb.set_trace()
        # model = tf.keras.models.load_model(f"{model_dir}/best", compile=False)

        with open(file_dir, 'w') as f:
            np.savetxt(f, conv1_wts)

        print(f"weights for model {item} has been saved in {file_dir}.")
    else:
        conv1_wts = np.loadtxt(file_dir)

    conv1_wts_t = conv1_wts.transpose()

    return conv1_wts_t


def plot_frequency_response(weights, model_dir, n_dft_points=4092, figsize=(7,5), ):
    model_name = model_dir.split('/')[-1]
    out_dir = f"{model_dir}/frequency_response"

    filters = 0;
    freq=np.arange(0,n_dft_points/2-1)*(16000/n_dft_points)
    n_filters=np.shape(weights)[0]
    for i in range(n_filters):
        f = np.abs(np.fft.fft(weights[i,:],n_dft_points))
        f=f[1:int(n_dft_points/2)]
        filters = filters + f

    filters_kw16_lp=filters/n_filters
    fig, ax = plt.subplots(1, constrained_layout=True, figsize=figsize)
    ax.plot(freq, filters_kw16_lp/max(filters_kw16_lp), label="ccumulative frequency response")
    ax.grid(True, lw=0.5)
    ax.yaxis.set_ticks(np.arange(0.1, 1.1, 0.1))
    # ax.set_title(f"Acumulative Frequency Response for model {model_name}")
    ax.set_title("Cumulative Frequency Response")
    plt.ylabel(r'$|X(\omega)|$')
    plt.xlabel("Frequency (Hz)")

    print(out_dir)
    plt.savefig(
        f"{out_dir}/frequency_response_{model_name}.png",
        bbox_inches="tight",
    )
    plt.close()



if __name__ == "__main__":

    # models_dir = "/path_to_experiments/speech/compare2020-bsc/gradient/tf_models/"
    # models_dir = "/path_to_experiments/speech/compare2020-bsc/tf_models/"
    # models_dir = "/path_to_experiments/speech/cross_database_ucl_philips/tf_models/mix/"
    # models_dir = "/path_to_experiments/speech/breathing_philips/downsampled/tf_models/"
    # models_dir =
    # "/path_to_experiments/speech/breathing_philips/downsampled/gradient/tf_models/"
    model_dir = '/path_to_experiments/speech/icassp_2022_covid_detection/pretrained_models/ami/dnn_5_S_CNN_Raw_cnn10-no-norm_context12_test_ami'
    use_case = "phone"
    # model_dir = '/path_to_experiments/speech/icassp_2022_covid_detection/pretrained_models/philips_ds/model_11_mse_philips_ds'
    # use_case = "bpe"
    # models = {
    #     "model_01_corr_mse_ucl" : "win: 2, corr_win: 400, loss: corr_mse, gradient: F",
    #     "model_02_corr_mse_ucl" : "win: 2, corr_win: 512, loss: corr_mse, gradient: F",
    #     "model_03_corr_mse_ucl" : "win: 2, corr_win: 1024, loss: corr_mse, gradient: F",
    #     "model_04_corr_mse_ucl" : "win: 3, corr_win: 400, loss: corr_mse, gradient: F",
    #     "model_05_corr_mse_ucl" : "win: 3, corr_win: 512, loss: corr_mse, gradient: F",
    #     "model_06_corr_mse_ucl" : "win: 3, corr_win: 1024, loss: corr_mse, gradient: F",
    #     "model_07_corr_mse_ucl" : "win: 4, corr_win: 400, loss: corr_mse, gradient: F",
    #     "model_08_corr_mse_ucl" : "win: 4, corr_win: 512, loss: corr_mse, gradient: F",
    #     "model_09_corr_mse_ucl" : "win: 4, corr_win: 1024, loss: corr_mse, gradient: F",
    #     "model_10_mse_ucl" : "win:2, corr_win: None, loss: mse, gradient: F",
    #     "model_11_mse_ucl" : "win:3, corr_win: None, loss: mse, gradient: F",
    #     "model_12_mse_ucl" : "win:4, corr_win: None, loss: mse, gradient: F",
    #     "model_01_corr_ucl" : "win:2, corr_win: 400, loss: corr, gradient: F",
    #     "model_02_corr_ucl" : "win:2, corr_win: 512, loss: corr, gradient: F",
    #     "model_03_corr_ucl" : "win:2, corr_win: 1024, loss: corr, gradient: F",
    #     "model_04_corr_ucl" : "win:3, corr_win: 400, loss: corr, gradient: F",
    #     "model_05_corr_ucl" : "win:3, corr_win: 512, loss: corr, gradient: F",
    #     "model_06_corr_ucl" : "win:3, corr_win: 1024, loss: corr, gradient: F",
    #     "model_07_corr_ucl" : "win:4, corr_win: 400, loss: corr, gradient: F",
    #     "model_08_corr_ucl" : "win:4, corr_win: 512, loss: corr, gradient: F",
    #     "model_09_corr_ucl" : "win:4, corr_win: 1024, loss: corr, gradient: F",
    # }

    # for item in models.keys():
        # model_dir = models_dir + item
    conv1_wts = load_save_weights(model_dir, use_case)

    plot_frequency_response(conv1_wts, model_dir, n_dft_points=4092, figsize=(7,5), )
    print(
            f"frequency response for model {use_case} is saved"
        )
