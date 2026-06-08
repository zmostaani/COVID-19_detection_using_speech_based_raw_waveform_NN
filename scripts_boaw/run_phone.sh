#!/bin/bash

# Runs BoAW
track="cough"
# track="speech"
trained_database="ami"
# trained_database="philips_ds"
# model="model_05_corr_philips_ds"
model="dnn_5_S_CNN_Raw_cnn10-no-norm_context12_ami"
folds=("1" "2" "3" "4" "5")
# folds=("3" "4" "5")
# folds=("5")

# codebooksizes=(50 100 200)
codebooksizes=(100)
for codebooksize in ${codebooksizes[*]}; do
    for fold in ${folds[*]}; do
        echo $fold
        echo $codebooksize
        feat_output_dir=/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2/${track}/${trained_database}/${model}/cv/fold_${fold}/embedding_predictions/embedding/arff
        feat_input_dir=/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2/${track}/${trained_database}/${model}/cv/embedding_arff/test
        # feat_input_dir=/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2/${track}/${trained_database}/${model}/cv/embedding_arff

        # echo $feat_output_dir
        # codebooksize=50
        # clustering="random"
        clustering="kmeans++"
        openXBOW_attributes_string="n1[1024]c" # used for phone classification embedding
        # openXBOW_attributes_string="n1[10]c"  # used for breathing pattern embedding
        num_jobs=50
        # num_jobs=200

        boaw_output_dir=/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2/${track}/${trained_database}/${model}/cv/fold_${fold}/embedding_predictions/embedding/boaw/clustering_${clustering}/codebook_${codebooksize}/

        codebook_file=clustering_${clustering}_codebook.size_$codebooksize

        # memory to allocate for the JVM
        # jvm_mem=240000m
        jvm_mem=64000m

        #. ./path.sh


        # echo $(which python)

        mkdir -p $feat_output_dir
            data_train="/path_to_experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/dicova2_t3_speech/philips_ds/${model}/cv/fold_1/embedding_predictions/train/"

            train_name=$(basename $data_train)

            mkdir -p $boaw_output_dir
            [ -s "$boaw_output_dir/$fold/${codebook_file}" ] || \
                java -Xmx$jvm_mem -jar boaw_entropy/openXBOW.jar \
                    -writeName \
                    -supervised \
                    -i "$feat_output_dir/${train_name}.arff" \
                    -standardizeInput \
                    -log \
                    -size "$codebooksize" \
                    -c $clustering \
                    -B "$feat_output_dir/${codebook_file}" \
                    -attributes "$openXBOW_attributes_string" || exit 1





        for file in "$feat_input_dir"/*.arff; do
            name=$(basename $file)
            echo $name
                        [ -s "$boaw_output_dir/${name}" ] || \
                            java -Xmx$jvm_mem -jar boaw_entropy/openXBOW.jar \
                                -writeName \
                                -supervised \
                                -i "$feat_input_dir/${name}" \
                                -o "$boaw_output_dir/${name}" \
                                -b "$feat_output_dir/${codebook_file}" \
                                -c $clustering \
                                -attributes "$openXBOW_attributes_string" \
                                -arffLabels "$label" || exit 1
                    done
                wait
            done
    done
done

