import numpy as np
import tensorflow as tf
from keras.layers import Layer, Dropout
from .transformer_block import TransformerBlockLayer


def get_positional_encoding(seq_len: int, embed_dim: int) -> tf.Tensor:
    positions = np.arange(seq_len)[:, np.newaxis]
    dims = np.arange(embed_dim)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (dims // 2)) / np.float32(embed_dim))
    angle_rads = positions * angle_rates

    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    pos_encoding = angle_rads[np.newaxis, ...]
    return tf.cast(pos_encoding, dtype=tf.float32)


class TransformerEncoder(Layer):

    def __init__(self, num_layers: int, embed_dim: int, num_heads: int, ff_dim: int,
                 max_len: int = 5000, rate: float = 0.1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.pos_encoding = get_positional_encoding(max_len, embed_dim)
        self.enc_layers = [
            TransformerBlockLayer(embed_dim, num_heads, ff_dim, rate)
            for _ in range(num_layers)
        ]
        self.dropout = Dropout(rate)

    def call(self, inputs, training=None):
        seq_len = tf.shape(inputs)[1]
        x = inputs * tf.math.sqrt(tf.cast(self.embed_dim, tf.float32))
        x += self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x, training=training)

        for layer in self.enc_layers:
            x = layer(x, training=training)
        return x