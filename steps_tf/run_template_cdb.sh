#/bin/bash
set -ex
export PYTHONUNBUFFERED=1
export BOBRC=${BOBRC:-~/.bobrc}

{% for k in cfgset %}
# crossdb {{ k.crossdb.model }}
jman submit -q sgpu {% if "job_memory" in k.crossdb %}-m {{ k.crossdb.job_memory }} {% endif -%} -e="-l hostname='!(vgni*)'" --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name {{ k.crossdb.model }}_train_on_{{ k.crossdb.trained_database }}_test_on_{{ k.crossdb.database_name }}_{{ k.crossdb.track }} -- `which python` test_cv.py -vvv generated_cdb/config_{{ k.crossdb.model }}_train_on_{{ k.crossdb.trained_database }}_test_on_{{ k.crossdb.database_name }}_{{ k.crossdb.track }}_embedding.py
{% endfor %}
