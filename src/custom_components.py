#====================
#Imports
#====================

import tensorflow as tf
from tensorflow.keras import layers


#====================
#Swish Activation
#====================

@tf.keras.utils.register_keras_serializable()

class Swish(layers.Layer):
    def __init__(
            self, 
            learnable_beta=False, 
            **kwargs
    ): 
        super().__init__(**kwargs)
        self.learnable_beta = learnable_beta

    def build(self, input_shape):
        if self.learnable_beta: 
            self.log_beta = self.add_weight(
                name="log_beta", 
                shape=(),
                initializer="zeros", 
                trainable=True     
            )
        super().build(input_shape)

    def call(self, inputs):
        if self.learnable_beta:
            beta = tf.exp(self.log_beta)
            beta = tf.cast(
                beta,
                inputs.dtype
            )
        else:
            beta = tf.cast(1.0, inputs.dtype)
        return inputs * tf.nn.sigmoid(beta * inputs)

    def get_config(self):
        config = super().get_config()
        config.update({
            "learnable_beta": self.learnable_beta
        })
        return config

#====================
#HardSwish Activation
#====================

@tf.custom_gradient
def hard_swish(x):
    y = x * tf.clip_by_value(
        (x+3.0)/6.0, 
        0.0, 
        1.0
    )

    def grad(dy):
        gradient = tf.where(
            x <= -3.0, 
            tf.zeros_like(x), 
            tf.where(
                x >= 3.0, 
                tf.ones_like(x), 
                (2.0 * x + 3.0) / 6.0
            )
        )

        return dy * gradient

    return y, grad

@tf.keras.utils.register_keras_serializable()
class HardSwish(layers.Layer):
    def call(self, inputs):
        return hard_swish(inputs)

#====================
#ResidualConv Layer
#====================

@tf.keras.utils.register_keras_serializable()
class ResidualConv(layers.Layer):
    def __init__(
            self, 
            filters, 
            dropout_rate=0.2, 
            **kwargs
    ): 
        super().__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate
        self.conv = layers.Conv2D(
            filters, 
            3, 
            padding="same", 
            kernel_initializer="he_normal"
        )
        self.bn = layers.BatchNormalization()
        self.dropout = layers.Dropout(dropout_rate)

    def build(self, input_shape):
        if input_shape[-1] != self.filters: 
            raise ValueError(
                "ResidualConv requires matching input"
                "channels and filers"
            )
        self.log_alpha = self.add_weight(
            name="log_alpha", 
            shape=(), 
            initializer="zeros", 
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        alpha = tf.exp(self.log_alpha)
        alpha = tf.cast(alpha, inputs.dtype)
        x = self.conv(inputs)
        x = self.bn(x, training=training)
        x = tf.nn.swish(x)
        x = self.dropout(x, training=training)
        return inputs + alpha * x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "filters":self.filters, 
            "dropout_rate":self.dropout_rate
        })
        return config

#====================
#SqueezeExcite2D Layer
#====================

@tf.keras.utils.register_keras_serializable()
class SqueezeExcite2D(layers.Layer):
    def __init__(
            self, 
            reduction=16, 
            **kwargs
    ):
        super().__init__(**kwargs)
        self.reduction = reduction

    def build(self, input_shape):
        channels = int(input_shape[-1])
        reduced_channels = max(1,channels//self.reduction)
        self.gap = layers.GlobalAveragePooling2D()
        self.fc1 = layers.Dense(
            reduced_channels,
            activation="relu"
        )
        self.fc2 = layers.Dense(
            channels, 
            activation="sigmoid"
        )
        super().build(input_shape)

    def call(self, inputs):
        weights = self.gap(inputs)
        weights = self.fc1(weights)
        weights = self.fc2(weights)
        weights = tf.reshape(
            weights, 
            (-1, 1, 1, tf.shape(inputs)[-1])
        )
        return inputs * weights

    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction": self.reduction
        })
        return config

#====================
#Custom Loss Functions
#====================

@tf.keras.utils.register_keras_serializable()
class LabelSmoothingCE(tf.keras.losses.Loss):
    def __init__(
        self,
        epsilon=0.1,
        name="label_smoothing_ce", 
        **kwargs
    ):
        super().__init__(name=name, **kwargs)
        if not 0.0 <= epsilon <= 0.2:
            raise ValueError("epsilon must be between 0 and 0.2")
        self.epsilon = epsilon

    def call(self, y_true, logits):
        y_true = tf.reshape(
            tf.cast(y_true, tf.int32),
            [-1]
        )
        logits = tf.cast(logits,tf.float32)
        num_classes = tf.shape(logits)[-1]
        labels = tf.one_hot(
            y_true,
            depth=num_classes
        )
        labels = (
            labels * (1.0 - self.epsilon)
            + self.epsilon / tf.cast(
                num_classes, tf.float32
            )
        )
        loss = tf.nn.softmax_cross_entropy_with_logits(
            labels=labels,
            logits=logits
        )
        return loss

    def get_config(self):
        config = super().get_config()
        config.update({"epsilon": self.epsilon})
        return config

@tf.keras.utils.register_keras_serializable()
class FocalLossMulticlass(tf.keras.losses.Loss):
    def __init__(
            self, 
            gamma=2.0, 
            alpha=0.25, 
            name="focal_loss", 
            **kwargs
    ): 
        super().__init__(name=name, **kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, logits): 
        y_true = tf.reshape(
            tf.cast(y_true, tf.int32), 
            [-1]
        )
        logits = tf.cast(logits, tf.float32)
        log_probs = tf.nn.log_softmax(logits, axis=-1)
        labels = tf.one_hot(
            y_true, 
            depth=tf.shape(logits)[-1]
        )
        log_pt = tf.reduce_sum(
            labels * log_probs, 
            axis=-1
        )
        pt = tf.exp(log_pt)
        focal_factor = tf.pow(
            1.0 -  pt, 
            self.gamma
        )
        loss = -focal_factor * log_pt
        if self.alpha is not None: 
            loss = self.alpha * loss
        return loss

    def get_config(self):
        config = super().get_config()
        config.update({
            "gamma":self.gamma, 
            "alpha":self.alpha
        })
        return config

#====================
#Macro F1 Metric
#====================

@tf.keras.utils.register_keras_serializable()
class MacroF1Meter(tf.keras.metrics.Metric):
    def __init__(
        self, 
        num_classes=7, 
        name="macro_f1",
        **kwargs
    ): 
        super().__init__(name=name,**kwargs)
        self.num_classes = num_classes
        self.conf_matrix = self.add_weight(
            name="conf_matrix",
            shape=(num_classes,num_classes), 
            initializer="zeros",
            dtype=tf.float32
        )

    def update_state(
            self, 
            y_true, 
            y_pred, 
            sample_weight = None
    ): 
        y_true = tf.reshape(
            tf.cast(y_true, tf.int32), 
            [-1]
        )
        y_pred = tf.argmax(
            y_pred, 
            axis=-1, 
            output_type=tf.int32
        )
        y_pred = tf.reshape(y_pred, [-1])
        weights = None
        if sample_weight is not None: 
            weights = tf.reshape(
                tf.cast(sample_weight, tf.float32), 
                [-1]
            )
        cm = tf.math.confusion_matrix(
            y_true, 
            y_pred, 
            num_classes=self.num_classes, 
            weights=weights, 
            dtype=tf.float32
        )
        self.conf_matrix.assign_add(cm)

    def result(self):
        tp = tf.linalg.diag_part(self.conf_matrix)
        predicted = tf.reduce_sum(
            self.conf_matrix,
            axis=0
        )
        actual = tf.reduce_sum(
            self.conf_matrix, 
            axis=1
        )
        precision = tf.math.divide_no_nan(
            tp, 
            predicted
        )
        recall = tf.math.divide_no_nan(
            tp, 
            actual
        )
        f1 = tf.math.divide_no_nan(
            2.0 * precision * recall, 
            precision + recall
        )
        return tf.reduce_mean(f1)

    def reset_state(self):
        self.conf_matrix.assign(tf.zeros_like(self.conf_matrix))

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes":self.num_classes
        })
        return config