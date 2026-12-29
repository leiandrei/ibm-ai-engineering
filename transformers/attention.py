import tensorflow as tf
from keras.layers import Layer, Dense

class SelfAttention(Layer):

    def __init__(self, d_model) -> None:

        # attention(q, k, v)

        super(SelfAttention, self).__init__()
        self.d_model = d_model
        self.query = Dense(d_model)
        self.key = Dense(d_model)
        self.value(d_model)

    def call(self, inputs):

        q = self.query(inputs)
        k = self.key(inputs)
        v = self.value(inputs)

        attention_weights = tf.nn.softmax(tf.matmul(q, k, transpose_b=True) / 
                                          tf.math.sqrt(tf.cast(self.d_model, tf.float32)), axis=1)

        return tf.matmul(attention_weights, v)
