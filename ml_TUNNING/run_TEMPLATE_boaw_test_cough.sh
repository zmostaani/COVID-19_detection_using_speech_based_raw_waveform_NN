#!/bin/bash

### template with paraters description
#########     python    -----  conda environment with all required dependecies

###############   Classifier_tunnning_gen.py  [#1 training arff file]  [#2 test arff file] [#3 outut path for temporary csv files] [#4 featureset Index defined in dictionry ***feat_conf****] [log file name, should include fold index] [{Robust} scatter if needed] [{short,long} setup]
track="cough"
root_dir="/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2/${track}"
# trained_database="philips_ds"
# models_name=("model_05_corr_mse_philips_ds" "model_05_corr_philips_ds" "model_11_mse_philips_ds")
# models_name=("model_05_corr_philips_ds" "model_11_mse_philips_ds")
# models_name=("model_11_mse_philips_ds")
trained_database="ami"
models_name=("dnn_5_S_CNN_Raw_cnn10-no-norm_context12_ami")

# folds=("1" "2" "3" "4" "5")
# folds=("1" "2")
folds=("5")
# codebooksizes=(25 50 100 125 150 200)
codebooksizes=(100)
for model_name in ${models_name[*]}; do
    for codebooksize in ${codebooksizes[*]}; do

        for fold in ${folds[*]}; do

            input_train="${root_dir}/${trained_database}/${model_name}/cv/fold_${fold}/embedding_predictions/embedding/boaw/clustering_kmeans++/codebook_${codebooksize}/train.arff"
            input_devel="${root_dir}/${trained_database}/${model_name}/cv/fold_${fold}/embedding_predictions/embedding/boaw/clustering_kmeans++/codebook_${codebooksize}/devel.arff"

            test_feat="${root_dir}/${trained_database}/${model_name}/cv/fold_${fold}/embedding_predictions/embedding/boaw/clustering_kmeans++/codebook_${codebooksize}/test.arff"
            temp_dir="/path_to_experiments/speech/icassp_2022_covid_detection/DiCOVA/csv/zoh_emb_boaw_test_cough"
            out_dir="${root_dir}/${trained_database}/${model_name}"
            scalar="Robust"
            # setting="short"
            setting="long"
            # features="bpe_fun_ms_20"
            features="phr_boaw_${codebooksize}"
            log_file="${features}_${scalar}_${setting}_fold_${fold}_test"

            echo ${input_train}
            echo ${log_file}

            python Classifier_tunning_gen_test.py ${input_train} ${input_devel} ${temp_dir} ${features} ${log_file} ${scalar} ${setting} ${test_feat} ${model_name} ${out_dir}

        done
    done
done
	    #  'bpe_boaw_200':      (200, 1, ',', 0),
	    #  'bpe_boaw_100':      (100, 1, ',', 0),
	    #  'bpe_boaw_50':      (50, 1, ',', 0),
	    #  'bpe_fun_ms_20':      (20, 1, ',', 0),
	    #  'phr_boaw_200':      (200, 1, ',', 0),
	    #  'phr_boaw_100':      (100, 1, ',', 0),
	    #  'phr_boaw_50':      (50, 1, ',', 0),
	    #  'phr_fun_ms_2048':      (2048, 1, ',', 0),


# #!/bin/bash

# ### template with paraters description
# #########     python    -----  conda environment with all required dependecies

# ###############   Classifier_tunnning_gen.py  [#1 training arff file]  [#2 test arff file] [#3 outut path for temporary csv files] [#4 featureset Index defined in dictionry ***feat_conf****] [log file name, should include fold index] [{Robust} scatter if needed] [{short,long} setup]

# root_dir="/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2_t3_speech"
# trained_database="philips_ds"
# # models_name=("model_05_corr_mse_philips_ds" "model_05_corr_philips_ds" "model_11_mse_philips_ds")
# # models_name=("model_05_corr_philips_ds" "model_11_mse_philips_ds")
# models_name=("model_11_mse_philips_ds")
# # trained_database="ami"
# # models_name=("dnn_5_S_CNN_Raw_cnn10-no-norm_context12_ami")

# # folds=("1" "2" "3" "4" "5")
# # folds=("1" "2")
# folds=("5")
# # codebooksizes=(25 50 100 125 150 200)
# codebooksizes=(100)
# for model_name in ${models_name[*]}; do
#     for codebooksize in ${codebooksizes[*]}; do

#         for fold in ${folds[*]}; do

#             input_train="${root_dir}/${trained_database}/${model_name}/cv/fold_${fold}/embedding_predictions/embedding/boaw/clustering_kmeans++/codebook_${codebooksize}/train.arff"
#             input_devel="${root_dir}/${trained_database}/${model_name}/cv/fold_${fold}/embedding_predictions/embedding/boaw/clustering_kmeans++/codebook_${codebooksize}/devel.arff"

#             test_feat="${root_dir}/${trained_database}/${model_name}/cv/fold_${fold}/embedding_predictions/embedding/boaw/clustering_kmeans++/codebook_${codebooksize}/test.arff"
#             temp_dir="/path_to_experiments/speech/icassp_2022_covid_detection/DiCOVA/csv/zoh_emb_boaw_test"

#             scalar="Robust"
#             # setting="short"
#             setting="long"
#             # features="bpe_fun_ms_20"
#             features="phr_boaw_${codebooksize}"
#             log_file="${features}_${scalar}_${setting}_fold_${fold}_test"

#             echo ${input_train}
#             echo ${log_file}

#             python Classifier_tunning_gen_test.py ${input_train} ${input_devel} ${temp_dir} ${features} ${log_file} ${scalar} ${setting} ${test_feat} ${model_name}

#         done
#     done
# done
