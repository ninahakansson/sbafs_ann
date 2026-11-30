#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2024 sbaf_ann developers
#
# This file is part of sbaf_ann.
#
# atrain_match is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# atrain_match is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with atrain_match.  If not, see <http://www.gnu.org/licenses/>.

import os
import numpy as np
from sklearn import preprocessing


# keras part of tensorflow 2.0
try:
    # keras again imported separately from tensorflow > 2.16
    import keras
    from keras.models import Sequential
    from keras.layers import Dense
    from keras.optimizers import SGD
except (ModuleNotFoundError, ImportError) as e:
    try:
        # keras part of tensorflow for versions 2.0 to 2.15
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense
        from tensorflow.keras.optimizers import SGD
    except (ModuleNotFoundError, ImportError) as e:
        # keras part of tensorflow < 2.0
        import keras
        from keras.models import Sequential
        from keras.layers.core import Dense
        from keras.optimizers import SGD


PERCENTILE = [16, 50, 84]
LEARNING_RATE = 0.02
ACTIVATION = 'tanh'
PATIENCE = 30
DECAY = 1e-6
MOMENTUM = 0.9
INIT_DIST = 'glorot_uniform'

import tensorflow as tf

@keras.saving.register_keras_serializable()
def get_tilted_loss(n_params, quantiles):
    s = len(quantiles)
    q = tf.constant(np.tile(quantiles, n_params), dtype=tf.float32)

    @keras.saving.register_keras_serializable()
    def tilted_loss_fn(y_true, y_pred):
        y_true_rep = tf.repeat(y_true[:, :n_params], repeats=s, axis=1)
        e = y_true_rep - y_pred
        v = tf.maximum(q * e, (q - 1.0) * e)
        return tf.reduce_mean(v)

    return tilted_loss_fn

"""
@keras.saving.register_keras_serializable()
class TiltedLoss(keras.losses.Loss):
    def __init__(self, n_params, quantiles, name="tilted_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.n_params = int(n_params)
        self.quantiles = list(np.asarray(quantiles, dtype=float))
        self.s = len(self.quantiles)
        # Pre-build the constant tensor once instead of every training step
        self.q = tf.constant(np.tile(self.quantiles, self.n_params), dtype=tf.float32)

    def call(self, y_true, y_pred):
        # Vectorized equivalent of your concat/expand_dims loop:
        # Repeats each column of y_true `s` times along axis 1
        y_true_rep = tf.repeat(y_true[:, :self.n_params], repeats=self.s, axis=1)
        e = y_true_rep - y_pred
        v = tf.maximum(self.q * e, (self.q - 1.0) * e)
        return tf.reduce_mean(v)

    def get_config(self):
        config = super().get_config()
        config.update({
            "n_params": self.n_params,
            "quantiles": self.quantiles,
        })
        return config
"""
    

def tilted_loss(n_params, quantiles, y_true, y_pred):
    import tensorflow as tf
    s = len(quantiles)
    q = tf.constant(np.tile(quantiles, n_params), dtype=tf.float32)
    e = tf.concat(
        [
            tf.expand_dims(y_true[:, i], 1) - y_pred[:, i * s: (i + 1) * s]
            for i in range(n_params)
        ],
        axis=1
    )
    v = tf.maximum(q * e, (q - 1) * e)
    return tf.reduce_mean(v)


def apply_network(nn_cfg, Xdata):
    n_perc = len(PERCENTILE)
    n_truths = nn_cfg["n_truths"]
    Xtrain_mean = np.asarray([np.loadtxt(nn_cfg["xmean"])]).astype(np.float32)
    Xtrain_scale = np.asarray([np.loadtxt(nn_cfg["xscale"])]).astype(np.float32)
    ytrain_mean = np.asarray([np.loadtxt(nn_cfg["ymean"])]).astype(np.float32)
    ytrain_scale = np.asarray([np.loadtxt(nn_cfg["yscale"])]).astype(np.float32)
    Xtrain_scale_inv = (1.0 / Xtrain_scale).astype(np.float32)
    #Ok_rows = [~np.isnan(Xdata[ind, :]).any() for ind in range(Xdata.shape[0])]
    Ok_rows = ~np.isnan(Xdata).any(axis=1)
    X_valid = np.asarray(Xdata[Ok_rows], dtype=np.float32)
    X_valid -= Xtrain_mean
    X_valid *= Xtrain_scale_inv
    model = Sequential()
    model.add(keras.Input(shape=(Xdata.shape[1],)))
    model.add(Dense(nn_cfg["n_hidden_layer_1"], activation=ACTIVATION))
    model.add(Dense(nn_cfg["n_hidden_layer_2"], activation=ACTIVATION))
    if nn_cfg["n_hidden_layer_3"] > 0:
        model.add(Dense(nn_cfg["n_hidden_layer_3"], activation=ACTIVATION))
    model.add(Dense(n_truths * n_perc, activation='linear'))
    model.load_weights(filepath=nn_cfg["coeff_file"])
    # out = model.predict(X_in[Ok_rows, :], batch_size=int(0.2 * Xdata.shape[0]))
    CHUNK = 65536
    n_valid = X_valid.shape[0]
    out = np.empty((n_valid, n_truths * n_perc), dtype=np.float32)
    for start in range(0, n_valid, CHUNK):
        end = min(start + CHUNK, n_valid)
        out[start:end] = model(X_valid[start:end], training=False).numpy()
    
    out = out.reshape(-1, n_truths, n_perc)
    out = out * ytrain_scale[:, :, np.newaxis] + ytrain_mean[:, :, np.newaxis]
    out_full = np.full((Xdata.shape[0], n_truths, n_perc), np.nan, dtype=np.float32)
    out_full[Ok_rows, :, :] = out
    return out_full


def train_network(nn_cfg, Xtrain, ytrain, Xvalid, yvalid):

    n_truths = ytrain.shape[1]
    # Scale data
    scaler = preprocessing.StandardScaler().fit(Xtrain)
    Xtrain = scaler.transform(Xtrain)
    Xvalid = scaler.transform(Xvalid)
    scaler2 = preprocessing.StandardScaler().fit(ytrain)
    ytrain = scaler2.transform(ytrain)
    yvalid = scaler2.transform(yvalid)

    np.savetxt(nn_cfg["xmean"], scaler.mean_, delimiter=',')
    np.savetxt(nn_cfg["xscale"], scaler.scale_, delimiter=',')
    np.savetxt(nn_cfg["ymean"], scaler2.mean_, delimiter=',')
    np.savetxt(nn_cfg["yscale"], scaler2.scale_, delimiter=',')

    np.random.seed(3)

    # Multilayer Perceptron
    Xtrain = Xtrain.astype(np.float32)
    Xvalid = Xvalid.astype(np.float32)
    ytrain = ytrain.astype(np.float32)
    yvalid = yvalid.astype(np.float32)
    # https://en.wikipedia.org/wiki/Quantile_regression
    # https://sachinruk.github.io/blog/Quantile-Regression/

    sgd = SGD(learning_rate=LEARNING_RATE, momentum=MOMENTUM, nesterov=False)
    model = Sequential()

    model.add(Dense(nn_cfg["n_hidden_layer_1"], kernel_initializer=INIT_DIST,
                    activation=ACTIVATION, input_dim=Xtrain.shape[1]))
    model.add(Dense(nn_cfg["n_hidden_layer_2"],
              kernel_initializer=INIT_DIST, activation=ACTIVATION))
    if nn_cfg["n_hidden_layer_3"] > 0:
        model.add(Dense(nn_cfg["n_hidden_layer_3"],
                  kernel_initializer=INIT_DIST, activation=ACTIVATION))
    model.add(Dense(n_truths * len(PERCENTILE),
                    kernel_initializer=INIT_DIST, activation='linear'))
    #model.compile(loss=lambda y, f: tilted_loss(n_truths,
    #                                            0.01 * np.array(PERCENTILE),
    #                                            # , optimizer='adagrad')
    #                                            y, f), optimizer=sgd)
    #model.compile(
    #loss=TiltedLoss(n_params=n_truths, quantiles=0.01 * np.array(PERCENTILE)),
    #optimizer=sgd,
    #)
    model.compile(
    loss=get_tilted_loss(n_truths, 0.01 * np.array(PERCENTILE)),
    optimizer=sgd,
    )
    checkpointer = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=PATIENCE, verbose=1, mode='auto')
    checkpointer2 = keras.callbacks.ModelCheckpoint(
        filepath=nn_cfg["coeff_file"],
        monitor='val_loss',
        verbose=0,
        save_best_only=True,
        mode='min')

    # checkpointer3 = keras.callbacks.LambdaCallback(on_epoch_end=lambda batch, logs: print(model.layers[3].get_weights()))

    nnet = model.fit(
        Xtrain,
        ytrain,
        batch_size=250,
        epochs=2650,
        validation_data=(
            Xvalid,
            yvalid),
        callbacks=[
            checkpointer,
            checkpointer2,
        ],
        shuffle=True,
        verbose=2)

    training_loss = nnet.history['loss']
    validation_loss = nnet.history['val_loss']
    np.savetxt(nn_cfg["t_loss_file"], training_loss, delimiter=',')
    np.savetxt(nn_cfg["v_loss_file"], validation_loss, delimiter=',')
    print(min(training_loss))
    print(min(validation_loss))

    # epoch at which validation loss is minimum
    validation_loss.index(min(validation_loss))
    [training_loss[i]
     for i in (np.where(validation_loss == min(validation_loss))[0]).tolist()]
    min(validation_loss)


if __name__ == '__main__':
    pass
