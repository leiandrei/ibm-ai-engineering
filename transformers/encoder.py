from keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Dense
from keras.layers import Layer
from keras.models import Sequential

class Encoder(Layer):

    def __init__(self, dmodel, num_heads, dff, rate=0.1) -> None:

        super(Encoder, self).__init__()

        # multi-head attention and feed-forward net layers
        self.mha = MultiHeadAttention(num_heads=num_heads, key_dim=dmodel)
        self.ffn = Sequential([
            Dense(dff, activation='relu'),
            Dense(dmodel)
        ])

        self.layer_norm1 = LayerNormalization(epsilon=1e-6)
        self.layer_norm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, x, training, mask):

        attn_output = self.mha(x, x, x, attention_mask=mask)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layer_norm1(x + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)

        return self.layer_norm2(out1 + ffn_output)