from keras.layers import Dense, Conv2D
from keras.datasets import mnist
from keras.layers import Reshape, Flatten
from keras.models import Model
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np

class Diffusion(Model):

    def __init__(self, inp_shape, **kwargs) -> None:

        super().__init__(**kwargs)
        self.conv1 = Conv2D(32, (3, 3), activation='relu', padding='same')
        self.conv2 = Conv2D(64, (3, 3), activation='relu', padding='same')
        self.flattening = Flatten()

        self.dense1 = Dense(128, activation='relu')
        self.dense2 = Dense(int(np.prod(inp_shape)), activation='sigmoid')
        self.output_layer = Reshape((inp_shape))

    def call(self, inputs) -> tf.Tensor:

        x = self.conv1(inputs)
        x = self.conv2(x)
        x = self.flattening(x)
        x = self.dense1(x)
        x = self.dense2(x)

        return self.output_layer(x)

def preprocess():

    (xtrain, _), (xtest, _) = mnist.load_data()

    xtrain = xtrain.astype('float32') / 255.
    xtest = xtest.astype('float32') / 255.
    xtrain = np.expand_dims(xtrain, axis=-1)
    xtest = np.expand_dims(xtest, axis=-1)

    noise_factor = 0.5

    xtrain_noisy = xtrain + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=xtrain.shape)
    xtest_noisy = xtest + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=xtest.shape)

    xtrain_noisy = np.clip(xtrain_noisy, 0., 1.)
    xtest_noisy = np.clip(xtest_noisy, 0., 1.)

    return xtrain, xtest, xtrain_noisy, xtest_noisy

def evaluate(denoised_images, xtest, xtest_noisy, n: int = 10):

    plt.figure(figsize=(20, 6))

    for i in range(n):

        ax = plt.subplot(3, n, i +1)
        plt.imshow(xtest[i].reshape(28, 28), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        ax = plt.subplot(3, n, i + 1 + n)
        plt.imshow(xtest_noisy[i].reshape(28, 28), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        ax = plt.subplot(3, n, i + 1 + 2*n)
        plt.imshow(denoised_images[i].reshape(28, 28), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

    plt.tight_layout()
    plt.savefig("denoised_results.png")
    plt.show() 

if __name__ == "__main__":


    diff_model = Diffusion(inp_shape=(28, 28, 1))
    xtrain, xtest, xtrain_noisy, xtest_noisy = preprocess()
    diff_model.compile(optimizer='adam', loss='binary_crossentropy')

    diff_model.fit(
        xtrain_noisy, xtrain, epochs=50, batch_size=128,
        shuffle=True, validation_data=(xtest_noisy, xtest)
    )

    denoised_images = diff_model.predict(xtest_noisy)

    evaluate(denoised_images, xtest, xtest_noisy)

    for layer in diff_model.layers[-4:]:
        layer.trainable = True

    diff_model.fit(
        xtrain_noisy, xtrain, epochs=10, batch_size=128,
        shuffle=True, validation_data=(xtest_noisy, xtest)
    )


    



