from keras.layers import Layer, Dense, LayerNormalization, Dropout
from keras.layers import MultiHeadAttention, TimeDistributed
from keras.models import Sequential, Model
import tensorflow as tf

class TranformerBlock(Layer):

    def __init__(self, num_heads, ff_dim, embed_dim, rate=0.1, **kwargs) -> None:

        super().__init__(**kwargs)
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn =Sequential([
            Dense(ff_dim, activation='relu'),
            Dense(embed_dim)
        ])

        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, inputs, training, mask=None):

        attn_output = self.att(inputs, inputs, inputs, attention_mask=None)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)

        return self.layernorm2(out1 + ffn_output)

class DecisionTransformer(Model):

    def __init__(self, state_dim, action_dim, embedding_dim, 
                 ff_dim, num_layers, num_heads, **kwargs) -> None:

        super().__init__(**kwargs)

        self.state_embed= Dense(state_dim, activation='relu')
        self.action_embed = Dense(action_dim, activation='relu')
        self.tranformer_layers = [TranformerBlock(num_heads, ff_dim, embedding_dim) for _ in range(num_layers)]
        self.dense = TimeDistributed(Dense(action_dim))

    def call(self, states, actions):

        state_embs = self.state_embed(states)
        action_embs = self.action_embed(actions)
        x = state_embs + action_embs

        for layers in self.tranformer_layers:
            x = self.tranformer_layers(x)

        return self.dense(x)