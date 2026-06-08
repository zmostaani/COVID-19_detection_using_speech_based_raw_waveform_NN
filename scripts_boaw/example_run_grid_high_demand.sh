#/bin/bash
set -ex
export PYTHONUNBUFFERED=1
export BOBRC=${BOBRC:-~/.bobrc}


jman submit -q q1dm -p 16 run_phone_cough.sh -vvv
