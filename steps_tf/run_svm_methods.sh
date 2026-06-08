#/bin/bash
set -ex
export PYTHONUNBUFFERED=1
export BOBRC=${BOBRC:-~/.bobrc}


jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_linear_embedding_mean_ami_cough -- `which python` svm_cv_cough.py -vvv

# jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_linear_embedding_mean_ami -- `which python` svm_cv_linear_embedding_mean_ami.py -vvv
# jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_linear_embedding_mean_std_ami -- `which python` svm_cv_linear_embedding_mean_std_ami.py -vvv
# jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_rbf_embedding_mean_ami -- `which python` svm_cv_rbf_embedding_mean_ami.py -vvv
# jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_rbf_embedding_mean_std_ami -- `which python` svm_cv_rbf_embedding_mean_std_ami.py -vvv



# jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_linear_embedding_mean_philips_ds -- `which python` svm_cv_linear_embedding_mean_philips_ds.py -vvv
# jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_linear_embedding_mean_std_philips_ds -- `which python` svm_cv_linear_embedding_mean_std_philips_ds.py -vvv
# jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_rbf_embedding_mean_philips_ds -- `which python` svm_cv_rbf_embedding_mean_philips_ds.py -vvv
# jman submit --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name svm_cv_rbf_embedding_mean_std_philips_ds -- `which python` svm_cv_rbf_embedding_mean_std_philips_ds.py -vvv
