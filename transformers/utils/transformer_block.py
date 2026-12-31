import tensorflow as tf
from keras.layers import Layer, Dense, LayerNormalization, Dropout
from keras.models import Sequential
from .multihead import MultiHeadAttentionLayer

"""
    params: embed_dim, num_heads, ff_dim, rate

    - attention
    - feed-forward net

    - 2 normalizization layers
    - 2 dropout layers
"""

class TransformerBlockLayer(Layer):

    def __init__(self, embed_dim, num_heads, ff_dim, rate: float = 0.1, **kwargs) -> None:

        super().__init__(**kwargs)

        self.att = MultiHeadAttentionLayer(embed_dim, num_heads=num_heads)
        self.ffn = Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim),
        ])

        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)

        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, inputs, training=None):
        attn_output = self.att(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    