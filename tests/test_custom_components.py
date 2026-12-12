#=========
#Imports
#=========

import numpy as np 
import tensorflow as tf

from src.custom_components import (
    Swish, 
    HardSwish, 
    ResidualConv, 
    SqueezeExcite2D, 
    LabelSmoothingCE, 
    FocalLossMulticlass, 
    MacroF1Meter
)

#=================
#Activation Tests
#=================

def test_swish_shape():
    x = tf.random.normal((4,10))
    layer = Swish()
    output = layer(x)
    assert output.shape == x.shape
    assert np.all(np.isfinite(output.numpy()))

def test_hardswish_shape():
    x = tf.random.normal((4,10))
    layer = HardSwish()
    output = layer(x)
    assert output.shape == x.shape
    assert np.all(np.isfinite(output.numpy()))

#===================
#Custom Layer Tests
#===================

def test_residualconv_shape():
    x = tf.random.normal((2,16,16,32))
    layer = ResidualConv(32)
    output = layer(x, training=False)
    assert output.shape == x.shape
    assert np.all(np.isfinite(output.numpy()))

def test_squeezeexcite_shape():
    x = tf.random.normal((2, 16, 16, 32))
    layer = SqueezeExcite2D()
    output = layer(x)
    assert output.shape == x.shape
    assert np.all(np.isfinite(output.numpy()))

#====================
#Loss Function Tests
#====================

def test_label_smoothing():
    labels = tf.constant([0, 1, 2])
    logits = tf.constant([
        [2.0, 0.5, 0.1],
        [0.2, 2.5, 0.3],
        [0.1, 0.4, 2.0]
    ])
    loss = LabelSmoothingCE(epsilon=0.1)
    result = loss(labels, logits)
    assert np.isfinite(result.numpy())

def test_focal_loss():
    labels = tf.constant([0, 1, 2])
    logits = tf.random.normal((3, 7))
    loss = FocalLossMulticlass()
    result = loss(labels, logits)
    assert np.isfinite(result.numpy())

#====================
#Macro F1 Test
#====================

def test_macro_f1():
    metric = MacroF1Meter(num_classes=7)
    labels = tf.constant([0, 1, 2, 3, 4, 5, 6])
    predictions = tf.one_hot(labels,depth=7)
    metric.update_state(labels, predictions)
    result = metric.result().numpy()
    assert np.isclose(result, 1.0)

#====================
#Gradient Tests
#====================

def test_swish_gradient():
    x = tf.Variable(
        [-2.0, -1.0, 0.0, 1.0, 2.0]
    )
    with tf.GradientTape() as tape:
        y = Swish()(x)
        loss = tf.reduce_sum(y)
    gradients = tape.gradient(loss, x)
    assert gradients is not None
    assert np.all(np.isfinite(gradients.numpy()))

def test_hardswish_gradient():
    x = tf.Variable(
        [-2.0, -1.0, 0.0, 1.0, 2.0]
    )
    with tf.GradientTape() as tape:
        y = HardSwish()(x)
        loss = tf.reduce_sum(y)
    gradients = tape.gradient(loss, x)
    assert gradients is not None
    assert np.all(np.isfinite(gradients.numpy()))

def test_residualconv_gradient():
    x = tf.Variable(
        tf.random.normal((2, 16, 16, 32))
    )
    layer = ResidualConv(32)
    with tf.GradientTape() as tape:
        y = layer(x, training=False)
        loss = tf.reduce_sum(y)
    gradients = tape.gradient(loss, x)
    assert gradients is not None
    assert np.all(np.isfinite(gradients.numpy()))

def test_squeezeexcite_gradient():
    x = tf.Variable(
        tf.random.normal((2, 16, 16, 32))
    )
    layer = SqueezeExcite2D()
    with tf.GradientTape() as tape:
        y = layer(x)
        loss = tf.reduce_sum(y)
    gradients = tape.gradient(loss, x)
    assert gradients is not None
    assert np.all(np.isfinite(gradients.numpy()))