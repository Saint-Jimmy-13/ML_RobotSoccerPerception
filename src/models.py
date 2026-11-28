"""CNN model architectures and loading helpers for Task 1 and Task 2."""

import tensorflow as tf
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Concatenate,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Model, load_model


def r2_keras(y_true, y_pred):
    """Custom R2 coefficient of determination metric for Keras training."""
    ss_res = tf.reduce_sum(tf.square(y_true - y_pred))
    ss_tot = tf.reduce_sum(tf.square(y_true - tf.reduce_mean(y_true)))
    return 1.0 - ss_res / (ss_tot + tf.keras.backend.epsilon())


def _conv_bn_block(x, filters):
    """Apply Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D."""
    x = Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return MaxPooling2D((2, 2))(x)


def build_classification_model(input_shape=(64, 64, 3), num_classes=5):
    """Build and compile the Task 1 object classification CNN."""
    inputs = Input(shape=input_shape)
    x = inputs
    for filters in (32, 64, 128):
        x = _conv_bn_block(x, filters)

    x = Flatten()(x)
    x = Dense(128, use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_regression_model(input_shape=(128, 128, 3), num_classes=5):
    """Build and compile the Task 2 multi-input bounding box center regression network."""
    in_img = Input(shape=input_shape, name="img_in")
    x = in_img
    for filters in (32, 64, 128, 256):
        x = _conv_bn_block(x, filters)

    x = Flatten()(x)
    x = Dense(128, use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    in_cls = Input(shape=(num_classes,), name="cls_in")
    y = Dense(32, activation="relu")(in_cls)

    combined = Concatenate()([x, y])
    z = Dense(64, use_bias=False)(combined)
    z = BatchNormalization()(z)
    z = Activation("relu")(z)
    z = Dropout(0.2)(z)
    out = Dense(2, activation="sigmoid")(z)

    model = Model(inputs=[in_img, in_cls], outputs=out)
    model.compile(optimizer="adam", loss="mse", metrics=["mae", r2_keras])
    return model


def load_trained_model(model_path, include_r2=False):
    """Load a saved Keras .h5/.keras model with optional custom r2_keras metric."""
    custom_objects = {"r2_keras": r2_keras} if include_r2 else None
    return load_model(str(model_path), custom_objects=custom_objects)
