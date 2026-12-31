import tensorflow as tf
from keras.layers import Layer, Dense


class MultiHeadAttentionLayer(Layer):

    def __init__(self, embed_dim: int, num_heads: int = 8, **kwargs) -> None:
        super().__init__(**kwargs)
        
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.projection_dim = embed_dim // num_heads

        self.query = Dense(embed_dim)
        self.key = Dense(embed_dim)
        self.value = Dense(embed_dim)
        self.combine_heads = Dense(embed_dim)

    def attention(self, query, key, value):
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)

        # Normalize across the key sequence dimension (axis=-1), not across heads
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)

        return output, weights

    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]

        query = self.split_heads(self.query(inputs), batch_size)
        key = self.split_heads(self.key(inputs), batch_size)
        value = self.split_heads(self.value(inputs), batch_size)

        attention, _ = self.attention(query, key, value)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat_attn = tf.reshape(attention, (batch_size, -1, self.embed_dim))

        return self.combine_heads(concat_attn)