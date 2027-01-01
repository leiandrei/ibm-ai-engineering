import tensorflow as tf 
import numpy as np 
from tensorflow.keras.layers import TextVectorization, Embedding, MultiHeadAttention, Dense, LayerNormalization, Dropout
from tensorflow.keras.utils import get_file 
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import seaborn as sns

vocab_size = 10000 
seq_length = 100 
embed_dim = 256 
num_heads = 4 
ff_dim = 512 
num_layers = 4 

class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim),
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs, use_causal_mask=True)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

class TransformerModel(Model):
    def __init__(self, vocab_size, embed_dim, num_heads, ff_dim, num_layers, seq_length):
        super(TransformerModel, self).__init__()
        self.embedding = Embedding(vocab_size, embed_dim)
        self.pos_encoding = self.positional_encoding(seq_length, embed_dim)
        self.transformer_blocks = [TransformerBlock(embed_dim, num_heads, ff_dim) for _ in range(num_layers)]
        self.dense = Dense(vocab_size)

    def positional_encoding(self, seq_length, embed_dim):
        angle_rads = self.get_angles(np.arange(seq_length)[:, np.newaxis], np.arange(embed_dim)[np.newaxis, :], embed_dim)
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        pos_encoding = angle_rads[np.newaxis, ...]
        return tf.cast(pos_encoding, dtype=tf.float32)

    def get_angles(self, pos, i, embed_dim):
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(embed_dim))
        return pos * angle_rates

    def call(self, inputs, training=False):
        seq_len = tf.shape(inputs)[1]
        x = self.embedding(inputs)
        x += self.pos_encoding[:, :seq_len, :]
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, training=training) 
        return self.dense(x)

def pull_data(filename: str, url: str):
    path_to_file = get_file(filename, url) 
    with open(path_to_file, 'rb') as f:
        text = f.read().decode(encoding='utf-8') 
    return text

def preprocess(text: str, n_vocab: int):
    vectorizer = TextVectorization(max_tokens=n_vocab, output_mode='int') 
    text_ds = tf.data.Dataset.from_tensor_slices([text]).batch(1) 
    vectorizer.adapt(text_ds)
    vectorized_text = vectorizer([text])[0]
    return vectorizer, vectorized_text

def create_sequences(text, seq_length): 
    input_seqs = [] 
    target_seqs = [] 
    for i in range(len(text) - seq_length): 
        input_seq = text[i:i + seq_length] 
        target_seq = text[i + 1:i + seq_length + 1] 
        input_seqs.append(input_seq) 
        target_seqs.append(target_seq) 
    return np.array(input_seqs), np.array(target_seqs) 

def generate_text(model, vectorizer, start_string, num_generate=100, temperature=1.0):
    input_eval = vectorizer([start_string]).numpy()
    vocab = vectorizer.get_vocabulary()
    text_generated = []

    for _ in range(num_generate):
        input_cond = input_eval[:, -seq_length:]
        predictions = model(input_cond, training=False)
        predictions = predictions[:, -1, :] / temperature
        predicted_id = tf.random.categorical(predictions, num_samples=1)[0, 0].numpy()
        input_eval = np.append(input_eval, [[predicted_id]], axis=1)
        text_generated.append(vocab[predicted_id])

    return start_string + ' ' + ' '.join(text_generated)

def main() -> None:
    text = pull_data('shakespeare.txt', 'https://googleapis.com')
    vectorizer, vectorized_text = preprocess(text, vocab_size) 

    X, Y = create_sequences(vectorized_text.numpy(), seq_length)
    X = tf.convert_to_tensor(X[:10000]) 
    Y = tf.convert_to_tensor(Y[:10000]) 

    print("Shape of X:", X.shape) 
    print("Shape of Y:", Y.shape)

    model = TransformerModel(vocab_size, embed_dim, num_heads, ff_dim, num_layers, seq_length)
    _ = model(tf.random.uniform((1, seq_length), maxval=vocab_size, dtype=tf.int32))
    
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer='adam', loss=loss_fn)
    model.summary()

    early_stopping = EarlyStopping(monitor='loss', patience=2, restore_best_weights=True)
    history = model.fit(X, Y, epochs=2, batch_size=32, callbacks=[early_stopping])

    sns.set_style('whitegrid')
    plt.plot(history.history['loss'])
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.show()

    start_string = "To be, or not to be"
    generated_text = generate_text(model, vectorizer, start_string, temperature=0.7)
    print(generated_text)

if __name__ == "__main__":
    main()
