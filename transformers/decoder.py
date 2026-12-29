from keras.layers import MultiHeadAttention, LayerNormalization, Dense, Dropout
from keras.layers import Layer
from keras.models import Sequential

class Decoder(Layer):

    def __init__(self, dmodel, dff, num_heads, rate=0.1) -> None:

        super(Decoder, self).__init__()

        # two multi-head attention layers, ffn layer
        self.mha1 = MultiHeadAttention(num_heads=num_heads, key_dim=dmodel)
        self.mha2 = MultiHeadAttention(num_heads=num_heads, key_dim=dmodel)

        self.ffn = Sequential([
            Dense(dff, activation='relu'),
            Dense(dmodel)
        ])

        # three layer-norm layers and a dropout layer

        self.layer_norm1 = LayerNormalization(epsilon=1e-6)
        self.layer_norm2 = LayerNormalization(epsilon=1e-6)
        self.layer_norm3 = LayerNormalization(epsilon=1e-6)

        self.dropout_layer1 = Dropout(rate)
        self.dropout_layer2 = Dropout(rate)
        self.dropout_layer3 = Dropout(rate)

    def call(self, x, enc_output, training, lookahead_mask, padding_mask):

        # first attention layer
        attn1 = self.mha1(x, x, x, attention_mask=lookahead_mask)
        attn1 = self.dropout_layer1(attn1, training=training)
        out1 = self.layer_norm1(x + attn1)

        # second attention layer
        attn2 = self.mha2(out1, enc_output, enc_output, attention_mask=padding_mask)
        attn2 = self.dropout_layer2(attn2, training=training)
        out2 = self.layer_norm2(out1 + attn2)

        # feed-forward network output for the decoder
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout_layer3(ffn_output, training=training)
        return self.layer_norm3(out2 + ffn_output)