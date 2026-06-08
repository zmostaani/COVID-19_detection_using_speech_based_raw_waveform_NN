model_dir = '{{ rc.temp }}/experiments/speech/icassp_2022_covid_detection/pretrained_models/{{ crossdb.trained_database }}/{{crossdb.model}}_{{ crossdb.trained_database }}'
evaluate_dir = '{{ rc.temp }}/experiments/speech/icassp_2022_covid_detection/evaluations/feature_extraction/{{ crossdb.database_name }}/{{ crossdb.track }}/{{ crossdb.trained_database }}/{{crossdb.model}}_{{ crossdb.trained_database }}'
file_list_dir = '{{ rc.user }}/experiments/speech/icassp_2022_covid_detection/file_lists'
# {% if  train.tf_records is defined %}
# tf_records_dir = '{{ rc.temp }}/experiments/speech/breathing_philips/tf_records/{{ train.tf_records }}'
# {% endif %}
globals().update({{ crossdb }})
