#!/bin/bash


# trained_database="philips_ds"
# models_name=("model_05_corr_mse_philips_ds" "model_05_corr_philips_ds" "model_11_mse_philips_ds")
# models_name=("model_05_corr_philips_ds" "model_11_mse_philips_ds")
# model_name="model_11_mse_philips_ds"
trained_database="ami"
model_name="dnn_5_S_CNN_Raw_cnn10-no-norm_context12_ami"
root_dir="/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2_t3_speech/${trained_database}/${model_name}/cv"

out_dir="/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2_t3_speech/fusion/ami_philips_ds_mse_compare_ll"

groups=("train" "devel" "test")
folds=("1" "2" "3" "4" "5")

for group in ${groups[*]}; do
    for fold in ${folds[*]}; do

		cp "${root_dir}/fold_${fold}/embedding_predictions/embedding/boaw/clustering_kmeans++/codebook_100/csv/${group}.csv" "${out_dir}/${trained_database}/${group}_fold_${fold}.csv"

	done
done
