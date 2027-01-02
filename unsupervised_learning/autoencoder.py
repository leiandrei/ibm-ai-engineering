from keras.layers import Layer, Input, Dense
from keras.models import Model, Sequential
from keras.datasets import mnist
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

class AE(Model):

    def __init__(self, inp_shape, n_layers, reconstructed, **kwargs) -> None:

        super().__init__(**kwargs)
        self.encoding_layer = Dense(n_layers, activation='relu')
        self.bottleneck = Dense(reconstructed, activation='relu')
        self.decoding_layer = Dense(n_layers, activation='relu')
        self.output_layer = Dense(inp_shape, activation='sigmoid')

    def call(self, inputs):

        x = self.encoding_layer(inputs)
        x = self.bottleneck(x)
        x = self.decoding_layer(x)
        return self.output_layer(x)

def plot_reconstructions(originals, reconstructions, n=10) -> None:
    plt.figure(figsize=(20, 4))
    for i in range(n):
        
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(originals[i].reshape(28, 28), cmap='gray')
        ax.set_title('Original')
        ax.axis('off')

        
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(reconstructions[i].reshape(28, 28), cmap='gray')
        ax.set_title('Reconstructed')
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def main() -> None:

    (xtrain, _), (xtest, _) = mnist.load_data()

    xtrain = xtrain.astype('float32') / 255.
    xtest = xtest.astype('float32') / 255.

    input_dim = np.prod(xtrain.shape[1:])

    xtrain_reshaped = xtrain.reshape((len(xtrain), input_dim))
    xtest_reshaped = xtest.reshape((len(xtest), input_dim))

    autoenc = AE(inp_shape=input_dim, n_layers=128, reconstructed=32)
    autoenc.compile(loss='binary_crossentropy', optimizer='adam')

    history = autoenc.fit(xtrain_reshaped, xtrain_reshaped, epochs=10,
                          batch_size=256, shuffle=True, validation_data=(xtest_reshaped, xtest_reshaped))

    reconstructed_imgs = autoenc.predict(xtest_reshaped[:10])
    plot_reconstructions(xtest_reshaped, reconstructed_imgs, n=10)

if __name__ == "__main__":
    main()
