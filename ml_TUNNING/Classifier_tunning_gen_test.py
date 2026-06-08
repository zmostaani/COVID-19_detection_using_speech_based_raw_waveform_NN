#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 22 11:49:26 2021

@author: bogdan
"""
import sys
import time
import logging
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.model_selection import PredefinedSplit

from sklearn.model_selection import GridSearchCV

from sklearn.svm import LinearSVC
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import BaggingClassifier
#from xgboost import XGBClassifier

import argparse
import os
import pprint
import yaml
import logging
import random
import string

from shutil import copyfile


### defines structure of the csv file with parameters: dict: [index] <-> name of the feature (dimensionality,number non-related records, separator, header)
feat_conf = {'openSmile':      (6373, 1, ',', 0),
	     'BoAW_1000':      (1000, 1, ',', 0),
	     'bpe_boaw_200':      (200, 1, ',', 0),
	     'bpe_boaw_100':      (100, 1, ',', 0),
	     'bpe_boaw_50':      (50, 1, ',', 0),
	     'bpe_fun_ms_20':      (20, 1, ',', 0),
	     'phr_boaw_200':      (200, 1, ',', 0),
	     'phr_boaw_100':      (100, 1, ',', 0),
	     'phr_boaw_50':      (50, 1, ',', 0),
	     'phr_fun_ms_2048':      (2048, 1, ',', 0),
	     'phr_bpe_fun_ms_2068':      (2068, 1, ',', 0),
         'phr_bpe_lld_300':      (300, 1, ',', 0),
            }

def parse_arguments():
    arguments_parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    arguments_parser.add_argument('--config', help='yml config path', type=str, required=True)
    args = arguments_parser.parse_args()
    return args.config


def initial_configuration(prevent_logging=False, cfg_path=None):
    if cfg_path is None:
        cfg_path = parse_arguments()

    with open(cfg_path, 'r') as yaml_file:
        params = yaml.load(yaml_file, Loader=yaml.FullLoader)

    experiment_name = "{name}-{challenge}-{id}".format(name=params['experiment']['name'],
                                                       challenge=params['experiment']['challenge'],
                                                       id=id_generator())
    if not prevent_logging:
        create_logger(params['logging']['log_dir'],
                      experiment_name + '.log',
                      console_level=logging.CRITICAL,
                      file_level=logging.NOTSET)

        pp = pprint.PrettyPrinter(indent=4)
        logging.info("Configuration is:\n%s" % pp.pformat(params))
        experiment_path = os.path.join(params['logging']['log_dir'], experiment_name)
        if not os.path.exists(experiment_path):
            os.makedirs(experiment_path)

        copyfile(cfg_path, os.path.join(experiment_path, 'config.yml'))
    else:
        print("TEST RUN | Prevent logging and model saving")

    return params, experiment_name


def id_generator(size=6, chars=string.ascii_uppercase + string.digits):
    return ''.join(random.choice(chars) for _ in range(size))


def create_logger(output_folder, log_name, console_level=logging.ERROR, file_level=logging.WARNING):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    log_filename = os.path.join(output_folder, log_name)
    formatter = logging.Formatter('%(asctime)s:%(levelname)s:%(message)s')

    file_handler = logging.FileHandler(log_filename, 'a')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(file_level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(console_level)

    root_logger = logging.getLogger()
    for hdlr in root_logger.handlers[:]:  # remove all old handlers
        root_logger.removeHandler(hdlr)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    root_logger.setLevel(logging.DEBUG)




from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, confusion_matrix
import numpy as np
from sklearn.manifold import TSNE

def toCsv(content):
    data = False
    header = ""
    newContent = []
    for line in content:
        if not data:
            if "@attribute" in line:
                attri = line.split()
                columnName = attri[attri.index("@attribute")+1]
                header = header + columnName + ","
            elif "@data" in line:
                data = True
                header = header[:-1]+"\n"
                newContent.append(header)
        else:
            new_line = line.replace("n\n","0\n")
            new_line2 = new_line.replace("p\n","1\n")
            newContent.append(new_line2)

    return newContent


def arff2csv(arff_in, csv_out):
    with open(arff_in , "r") as inFile:
        content = inFile.readlines()
        name,ext = os.path.splitext(inFile.name)
        new = toCsv(content)
        with open(csv_out, "w") as outFile:
            outFile.writelines(new)

def data_format(csv_out, arff_tr, arff_te, arff_te2):
    if not os.path.exists(csv_out):
        os.makedirs(csv_out)
    csv_tr = csv_out + '/train.csv'
    csv_de = csv_out + '/devel.csv'
    csv_te = csv_out + '/test.csv'
    arff2csv(arff_tr, csv_tr)
    arff2csv(arff_te, csv_de)
    arff2csv(arff_te2, csv_te)

#### converting arff to csv + data load
def read_data(feature_set, features_path):

    num_feat = feat_conf[feature_set][0]
    ind_off  = feat_conf[feature_set][1]
    sep      = feat_conf[feature_set][2]
    header   = feat_conf[feature_set][3]

    csv_tr = features_path + '/train.csv'
    csv_te = features_path + '/test.csv'
    csv_de = features_path + '/devel.csv'

    X_train = pd.read_csv(csv_tr, sep=sep, header=header, usecols=range(ind_off,num_feat+ind_off), dtype=np.float32).values
    X_devel = pd.read_csv(csv_de, sep=sep, header=header, usecols=range(ind_off,num_feat+ind_off), dtype=np.float32).values
    X_test = pd.read_csv(csv_te, sep=sep, header=header, usecols=range(ind_off,num_feat+ind_off), dtype=np.float32).values


    y_train = pd.read_csv(csv_tr, sep=sep, header=header, usecols=range(num_feat+ind_off,num_feat+ind_off+1), dtype=np.float32).values
    y_devel = pd.read_csv(csv_de, sep=sep, header=header, usecols=range(num_feat+ind_off,num_feat+ind_off+1), dtype=np.float32).values
    test_list = pd.read_csv(csv_te, sep=sep, header=header, usecols=range(0,1)).values

    return X_train, y_train, X_devel, y_devel, X_test, test_list

def train(ID, estimators, feature_sets,
          features_path, scatter, classes, out_dir, show_posteriors=False):
    # Start
    logging.info('Running ... (this might take a while)\n')

    for feature_set in feature_sets:
        logging.info('Running {0} feature set'.format(feature_set))
        features_st_time = time.time()

        # Reading features

        x_train, y_train, x_devel, y_devel, x_test, names = read_data(feature_set=feature_set, features_path=features_path)

        # Feature normalisation
        if (scatter=="Robust"):
            scaler=RobustScaler()
        else:
            scaler = MinMaxScaler()

        x_train = scaler.fit_transform(x_train)
        x_devel = scaler.transform(x_devel)

        for estimator in estimators:
            logging.info('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
            logging.info('Running {0} estimator'.format(estimator['estimator'].__class__.__name__))
            estimator_st_time = time.time()

            # when using a validation set, set the test_fold to 0 for all samples
            # that are part of the validation set, and to -1 for all other samples.
            test_fold = np.hstack((np.full(len(x_train), -1), np.full(len(x_devel), 0)))
            x = np.concatenate((x_train, x_devel))
            y = np.concatenate((y_train, y_devel))

            clf = GridSearchCV(estimator=estimator['estimator'],
                               param_grid=estimator['parameters'],
                               n_jobs=32,
                               cv=PredefinedSplit(test_fold=test_fold),
                               scoring='roc_auc',
                               verbose=10)

            clf.fit(x, np.ravel(y))

            logging.info('Estimator results')
            for idx, value in enumerate(clf.cv_results_['params']):
                logging.info(
                    'Parameters: {0}. AUC on Devel: {1}'.format(value,
                                                                clf.cv_results_['mean_test_score'][idx]))

            logging.info('Best parameters are: {0}'.format(clf.best_params_))
            logging.info('Maximum AUC on Devel {0:.3f}'.format(clf.best_score_))

            logging.info(
                '--- Estimator {0} execution time {1} seconds ---\n'.format(estimator['estimator'].__class__.__name__,
                                                                            time.time() - estimator_st_time))

            if show_posteriors:
                logging.info('Probabilities (Devel):')
                best_estimator = clone(clf.best_estimator_)
                x = np.concatenate((x_train, x_devel))
                y = np.concatenate((y_train, y_devel))
                x_n = scaler.fit_transform(x)
                best_estimator.fit(x_n, y)
                x_test_n = scaler.fit_transform(x_test)
                posteriors = best_estimator.predict_proba(x_test_n)
                prob = pd.DataFrame(data=posteriors, columns=[0,1])
                prob["filename"]=names
                if not os.path.exists(f'{out_dir}/PROB/'):
                    os.makedirs(f'{out_dir}/PROB/')
#                os.mkdir("./PROB/")
                out_prob = f"{out_dir}/PROB/"+ID+str(estimator['estimator'])+".csv"
                prob = prob.reindex(columns=['filename',1])
                prob.drop(prob.columns[1], axis=1)
                prob.to_csv(out_prob, index = False, header=False)


                logging.info('\n{0}\n{1}'.format(classes, best_estimator.predict_proba(x_test_n)))

        logging.info('--- Feature set {0} execution time {1} seconds ---'.format(feature_set,
                                                                                 time.time() - features_st_time))
        logging.info('---------------------------------------------------')

def define_estimators_sh2():
    return [
        {
            'estimator': RandomForestClassifier(),
            'parameters': [
                {
                    'n_estimators': [2000], 'max_features': ['auto', 'log2'],
                    'criterion': ['gini', 'entropy'], 'random_state': [0]
                }
            ],
        },
                {
            'estimator': AdaBoostClassifier(),
            'parameters': [
               {'random_state': [0]},
               {
                    'n_estimators': [2000],
                    'learning_rate': [0.2], 'algorithm' : ['SAMME']}
            ],
        },
    ]


def define_estimators_sh():
    return [
        {
            'estimator': RandomForestClassifier(),
            'parameters': [
                {
                    'n_estimators': [2000], 'max_features': ['auto', 'sqrt', 'log2'],
                    'criterion': ['gini', 'entropy'],
                    'min_samples_leaf': [1, 2, 4], 'random_state': [0], 'n_jobs': [8]
                }
            ],
        },
                {
            'estimator': AdaBoostClassifier(),
            'parameters': [
               {'random_state': [0]},
               {
                    'n_estimators': [2000],
                    'learning_rate': [0.1, 0.2, 0.5, 1], 'algorithm' : ['SAMME', 'SAMME.R']}
            ],
        },
       {
            'estimator': GradientBoostingClassifier(),
            'parameters': [
                {'random_state': [0]},
                {
                    'loss': ['deviance'], 'n_estimators': [100], 'max_features': ['auto', 'sqrt', 'log2'],
                    'max_depth': [None, 3], 'criterion' : ['friedman_mse','mse'], 'min_samples_split': [2],
                    'min_samples_leaf': [1], 'random_state': [0]
                }
            ],
        },
    ]


def define_estimators_lo():
    return [
        {
            'estimator': RandomForestClassifier(),
            'parameters': [
                {
                    'n_estimators': [500,1000,2000], 'max_features': ['auto', 'sqrt', 'log2'],
                    'criterion': ['gini', 'entropy'],
                    'min_samples_leaf': [1, 2, 4], 'random_state': [0]
                }
            ],
        },
                {
            'estimator': AdaBoostClassifier(),
            'parameters': [
               {'random_state': [0]},
               {
                    'n_estimators': [500,1000,2000],
                    'learning_rate': [0.1, 0.2, 0.5, 1], 'algorithm' : ['SAMME', 'SAMME.R']}
            ],
        },
       {
            'estimator': GradientBoostingClassifier(),
            'parameters': [
                {'random_state': [0]},
                {
                    'loss': ['deviance'], 'n_estimators': [100,200,500], 'max_features': ['auto', 'sqrt', 'log2'],
                    'max_depth': [None, 3], 'criterion' : ['friedman_mse','mse'], 'min_samples_split': [2],
                    'min_samples_leaf': [1], 'random_state': [0]
                }
            ],
        },
    ]

def main():
# input parameters arff_tr, arff_te, features_path, parameters
    # Initialization

    arff_tr = sys.argv[1]
    arff_te = sys.argv[2]
    features_path = sys.argv[3]
# feature set ID
    param = sys.argv[4]
# LOG file ID
    out_f = sys.argv[5]
# Scatter = {Robust}
    scatter = sys.argv[6]
# setup={short,long}
    sh_lo = sys.argv[7]
# setup={short,long}
    test_feat = sys.argv[8]
    out_dir = sys.argv[9]

    feature_sets = [param]
    classes = [0,1]

    create_logger(f'{out_dir}/LOGs/',
                  'LOG_'+out_f+'.log',
                  console_level=logging.INFO,
                  file_level=logging.NOTSET)

    data_format(features_path,arff_tr,arff_te,test_feat)

    if (sh_lo=="short"):
        train(out_f, define_estimators_sh(), feature_sets,
              features_path, scatter, classes, show_posteriors=True)
    else:
        if (sh_lo=="short2"):
            train(out_f, define_estimators_sh2(), feature_sets,features_path, scatter, classes, show_posteriors=True)
        else:
            train(out_f, define_estimators_lo(), feature_sets,features_path, scatter, classes, show_posteriors=True)


if __name__ == "__main__":
    main()

