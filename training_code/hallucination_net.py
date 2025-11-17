"""
 " License:
 " -----------------------------------------------------------------------------
 " Copyright (c) 2017, Gabriel Eilertsen.
 " All rights reserved.
 "
 " Redistribution and use in source and binary forms, with or without
 " modification, are permitted provided that the following conditions are met:
 "
 " 1. Redistributions of source code must retain the above copyright notice,
 "    this list of conditions and the following disclaimer.
 "
 " 2. Redistributions in binary form must reproduce the above copyright notice,
 "    this list of conditions and the following disclaimer in the documentation
 "    and/or other materials provided with the distribution.
 "
 " 3. Neither the name of the copyright holder nor the names of its contributors
 "    may be used to endorse or promote products derived from this software
 "    without specific prior written permission.
 "
 " THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 " AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 " IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 " ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 " LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 " CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 " SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 " INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 " CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 " ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 " POSSIBILITY OF SUCH DAMAGE.
 " -----------------------------------------------------------------------------
 "
 " Description: TensorFlow autoencoder CNN for HDR image reconstruction.
 " Author: Gabriel Eilertsen, gabriel.eilertsen@liu.se
 " Date: Aug 2017
"""

import tensorflow as tf
from tensorflow.keras import layers
import tensorlayer as tl
import numpy as np


# The HDR reconstruction autoencoder fully convolutional neural network
def model(x, batch_size=1, is_training=False):
    # Encoder network (VGG16, until pool5)
    x_in = tf.scalar_mul(255.0, x)
    # For TF2.x, skip InputLayer and work directly with the tensor
    # Create a wrapper object that has outputs attribute
    class TensorWrapper:
        def __init__(self, tensor):
            self.outputs = tensor
    print(x_in)
    print(x_in.shape)
    net_in = tf.keras.layers.Input(x_in, shape = (8, 256, 256, 30), name='input_layer')
    conv_layers, skip_layers = encoder(net_in)

    # Fully convolutional layers on top of VGG16 conv layers
    network = tl.layers.Conv2d(
        n_filter=512,
        filter_size=(3, 3),
        strides=(1, 1),
        act=tf.identity,
        padding='same',
        in_channels=512,
        name='encoder/h6/conv'
    )(conv_layers.outputs)
    
    class TensorWrapper:
        def __init__(self, tensor):
            self.outputs = tensor
    
    network = TensorWrapper(network)
    network = tl.layers.BatchNorm(name='encoder/h6/batch_norm')(network.outputs, is_train=is_training)
    network = TensorWrapper(tf.nn.relu(network, name='encoder/h6/relu'))

    # Decoder network
    network = decoder(network, skip_layers, batch_size, is_training)

    """if is_training:
        return network, conv_layers"""

    return network, conv_layers


# Final prediction of the model, including blending with input
def get_final(network, x_in):
    sb, sy, sx, sf = x_in.get_shape().as_list()
    y_predict = network.outputs

    # Highlight mask
    thr = 0.05
    alpha = tf.reduce_max(x_in, reduction_indices=[3])
    alpha = tf.minimum(1.0, tf.maximum(0.0, alpha - 1.0 + thr) / thr)
    alpha = tf.reshape(alpha, [-1, sy, sx, 1])
    alpha = tf.tile(alpha, [1, 1, 1, 3])

    # Linearied input and prediction
    x_lin = tf.pow(x_in, 2.0)
    y_predict = tf.exp(y_predict) - 1.0 / 255.0

    # Alpha blending
    y_final = (1 - alpha) * x_lin + alpha * y_predict

    return y_final


# Convolutional layers of the VGG16 model used as encoder network
def encoder(input_layer):
    VGG_MEAN = [103.939, 116.779, 123.68]

    # Convert RGB to BGR
    red, green, blue = tf.split(input_layer.outputs, 3, 3)
    bgr = tf.concat([blue - VGG_MEAN[0], green - VGG_MEAN[1], red - VGG_MEAN[2]], axis=3)

    # For TF2.x, skip InputLayer and work directly with tensor
    class TensorWrapper:
        def __init__(self, tensor):
            self.outputs = tensor
    
    network = TensorWrapper(bgr)

    # Convolutional layers size 1
    network = conv_layer(network, [3, 64], 'encoder/h1/conv_1')
    beforepool1 = conv_layer(network, [64, 64], 'encoder/h1/conv_2')
    network = pool_layer(beforepool1, 'encoder/h1/pool')

    # Convolutional layers size 2
    network = conv_layer(network, [64, 128], 'encoder/h2/conv_1')
    beforepool2 = conv_layer(network, [128, 128], 'encoder/h2/conv_2')
    network = pool_layer(beforepool2, 'encoder/h2/pool')

    # Convolutional layers size 3
    network = conv_layer(network, [128, 256], 'encoder/h3/conv_1')
    network = conv_layer(network, [256, 256], 'encoder/h3/conv_2')
    beforepool3 = conv_layer(network, [256, 256], 'encoder/h3/conv_3')
    network = pool_layer(beforepool3, 'encoder/h3/pool')

    # Convolutional layers size 4
    network = conv_layer(network, [256, 512], 'encoder/h4/conv_1')
    network = conv_layer(network, [512, 512], 'encoder/h4/conv_2')
    beforepool4 = conv_layer(network, [512, 512], 'encoder/h4/conv_3')
    network = pool_layer(beforepool4, 'encoder/h4/pool')

    # Convolutional layers size 5
    network = conv_layer(network, [512, 512], 'encoder/h5/conv_1')
    network = conv_layer(network, [512, 512], 'encoder/h5/conv_2')
    beforepool5 = conv_layer(network, [512, 512], 'encoder/h5/conv_3')
    network = pool_layer(beforepool5, 'encoder/h5/pool')

    return network, (input_layer, beforepool1, beforepool2, beforepool3, beforepool4, beforepool5)


# Decoder network
def decoder(input_layer, skip_layers, batch_size=1, is_training=False):
    sb, sx, sy, sf = input_layer.outputs.get_shape().as_list()
    alpha = 0.0

    # Upsampling 1
    network = deconv_layer(input_layer, (batch_size, sx, sy, sf, sf), 'decoder/h1/decon2d', alpha, is_training)

    # Upsampling 2
    network = skip_connection_layer(network, skip_layers[5], 'decoder/h2/fuse_skip_connection', is_training)
    network = deconv_layer(network, (batch_size, sx, sy, sf, sf), 'decoder/h2/decon2d', alpha, is_training)

    # Upsampling 3
    network = skip_connection_layer(network, skip_layers[4], 'decoder/h3/fuse_skip_connection', is_training)
    network = deconv_layer(network, (batch_size, sx, sy, sf, sf / 2), 'decoder/h3/decon2d', alpha, is_training)

    # Upsampling 4
    network = skip_connection_layer(network, skip_layers[3], 'decoder/h4/fuse_skip_connection', is_training)
    network = deconv_layer(network, (batch_size, sx, sy, sf / 2, sf / 4), 'decoder/h4/decon2d', alpha,
                           is_training)

    # Upsampling 5
    network = skip_connection_layer(network, skip_layers[2], 'decoder/h5/fuse_skip_connection', is_training)
    network = deconv_layer(network, (batch_size, sx, sy, sf / 4, sf / 8), 'decoder/h5/decon2d', alpha,
                           is_training)

    # Skip-connection at full size
    network = skip_connection_layer(network, skip_layers[1], 'decoder/h6/fuse_skip_connection', is_training)

    # Final convolution
    class TensorWrapper:
        def __init__(self, tensor):
            self.outputs = tensor
    
    # Use Keras/TF2.x functional API
    xavier_init = tf.keras.initializers.GlorotNormal()
    final_conv = tl.layers.Conv2d(
        filters=3,
        kernel_size=(1, 1),
        strides=(1, 1),
        padding='SAME',
        activation=None,
        kernel_initializer=xavier_init,
        bias_initializer=tf.constant_initializer(value=0.0),
        name='decoder/h7/conv2d'
    )(network.outputs)
    
    network = TensorWrapper(final_conv)
    
    # Final skip-connection batch norm
    batch_norm = tl.layers.BatchNorm(name='decoder/h7/batch_norm')(network.outputs, is_train=is_training)
    leaky_relu = tf.maximum(alpha * batch_norm, batch_norm, name='decoder/h7/leaky_relu')
    network = TensorWrapper(leaky_relu)
    network = skip_connection_layer(network, skip_layers[0], 'decoder/h7/fuse_skip_connection')

    return network


# Load weights for VGG16 encoder convolutional layers
# Weights are from a .npy file generated with the caffe-tensorflow tool
def load_vgg_weights(network, weight_file, session):
    params = []

    if weight_file.lower().endswith('.npy'):
        npy = np.load(weight_file, encoding='latin1')
        for key, val in sorted(npy.item().items()):
            if (key[:4] == "conv"):
                print("  Loading %s" % (key))
                print("  weights with size %s " % str(val['weights'].shape))
                print("  and biases with size %s " % str(val['biases'].shape))
                params.append(val['weights'])
                params.append(val['biases'])
    else:
        print('No weights in suitable .npy format found for path ', weight_file)

    print('Assigning loaded weights..')
    tl.files.assign_params(session, params, network)

    return network


# === Layers ==================================================================

# Convolutional layer
def conv_layer(input_layer, sz, str):
    # TF2.x: Conv2d uses functional API - apply layer to tensor
    print(input_layer.outputs)
    network = tl.layers.Conv2d(
        n_filter=sz[1],
        filter_size=(3, 3),
        strides=(1, 1),
        act=tf.nn.relu,
        padding='SAME',
        in_channels=sz[0],
        name=str
    )(input_layer.outputs)
    
    # Wrap output in tensor wrapper for compatibility with rest of code
    class TensorWrapper:
        def __init__(self, tensor):
            self.outputs = tensor
    return TensorWrapper(network)


# Max-pooling layer
def pool_layer(input_layer, str):
    # TF2.x: MaxPooling2d uses functional API
    network = tl.layers.MaxPooling2d(
        pool_size=(2, 2),
        strides=(2, 2),
        padding='SAME',
        name=str
    )(input_layer.outputs)
    
    # Wrap output in tensor wrapper for compatibility
    class TensorWrapper:
        def __init__(self, tensor):
            self.outputs = tensor
    return TensorWrapper(network)


# Concatenating fusion of skip-connections
def skip_connection_layer(input_layer, skip_layer, str, is_training=False):
    _, sx, sy, sf = input_layer.outputs.get_shape().as_list()
    _, sx_, sy_, sf_ = skip_layer.outputs.get_shape().as_list()

    #assert (sx_, sy_, sf_) == (sx, sy, sf)

    # skip-connection domain transformation, from LDR encoder to log HDR decoder
    # skip_layer.outputs = tf.log(tf.pow(tf.scalar_mul(1.0 / 255, skip_layer.outputs), 2.0) + 1.0 / 255.0)
    skip_layer.outputs = tf.scalar_mul(1.0 / 255, skip_layer.outputs)

    # specify weights for fusion of concatenation, so that it performs an element-wise addition
    weights = np.zeros((1, 1, sf + sf_, sf))
    for i in range(sf):
        weights[0, 0, i, i] = 1
        weights[:, :, i + sf_, i] = 1
    add_init = tf.constant_initializer(value=weights, dtype=tf.float32)

    # concatenate layers using TF2.x functional API
    concatenated = tf.concat([input_layer.outputs, skip_layer.outputs], axis=3, name='%s/skip_connection' % str)

    class TensorWrapper:
        def __init__(self, tensor):
            self.outputs = tensor

    # fuse concatenated layers using the specified weights for initialization
    fused = tl.layers.Conv2d(
        filters=sf,
        kernel_size=(1, 1),
        strides=(1, 1),
        padding='SAME',
        activation=None,
        kernel_initializer=tf.constant_initializer(value=weights),
        bias_initializer=tf.constant_initializer(value=0.0),
        name=str
    )(concatenated)

    return TensorWrapper(fused)


# Deconvolution layer
def deconv_layer(input_layer, sz, str, alpha, is_training=False):
    scale = 2

    filter_size = (2 * scale - scale % 2)
    num_in_channels = int(sz[3])
    num_out_channels = int(sz[4])

    class TensorWrapper:
        def __init__(self, tensor):
            self.outputs = tensor

    # Upsampling using TF2.x functional API
    upsampled = tf.image.resize(input_layer.outputs, 
                                 (tf.shape(input_layer.outputs)[1] * scale, 
                                  tf.shape(input_layer.outputs)[2] * scale),
                                 method='nearest')
    
    # Reflection padding
    padded = tf.pad(upsampled, [[0, 0], [1, 1], [1, 1], [0, 0]], mode='REFLECT')
    
    # Convolution layer
    convolved = tl.layers.Conv2d(
        filters=num_out_channels,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding='VALID',
        activation=tf.nn.relu,
        name=str
    )(padded)
    
    # Batch normalization
    batch_normed = tl.layers.BatchNorm(name='%s/batch_norm_dc' % str)(convolved, is_train=is_training)
    
    # Leaky ReLU
    leaky_relu = tf.maximum(alpha * batch_normed, batch_normed, name='%s/leaky_relu_dc' % str)
    
    return TensorWrapper(leaky_relu)