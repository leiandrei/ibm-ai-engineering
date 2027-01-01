from keras.layers import Layer, Dense, LayerNormalization, Dropout
from keras.layers import MultiHeadAttention, Flatten
from keras.models import Sequential, Model
import tensorflow as tf

class PatchEmbedding(Layer):

    def __init__(self, n_patches, embedding_dim, **kwargs) -> None:

        super().__init__(**kwargs)
        self.n_patches = n_patches
        self.embedding_dim = embedding_dim
        self.projection = Dense(embedding_dim)

    def call(self, patches):
        return self.projection(patches)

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

class SpeechTransformer(Model):

    def __init__(self, num_patches, emb_dim, ff_dim, n_heads, n_layers, 
                 n_classes, **kwargs) -> None:
        
        super().__init__(**kwargs)

        self.patch_embed = PatchEmbedding(num_patches, emb_dim)
        self.transformer_layers = [TranformerBlock(num_heads=n_heads, ff_dim=ff_dim, embed_dim=emb_dim) for _ in range(n_layers)]
        self.flattening = Flatten()

        if n_classes > 1:
            self.dense = Dense(n_classes, activation='softmax')
        else:
            self.dense = Dense(n_classes, activation='sigmoid')

    def extract_patches(self, images):

        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images, sizes=[1, 16, 16, 1], 
            strides=[1, 16, 16, 1], rates=[1, 1, 1, 1],
            padding='VALID'
        )

        return tf.reshape(patches, [batch_size, -1, 16*16*3])


    def call(self, images, training):

        patches = self.extract_patches(images)
        x = self.patch_embed(patches)

        for layers in self.transformer_layers:
            x = self.transformer_layers(x, training)

        x = self.flattening(x)
        return self.dense(x)

    
