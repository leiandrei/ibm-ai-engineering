import tensorflow as tf
import tensorflow_datasets as tfds
from keras.layers import Conv2D, Conv2DTranspose
from keras.models import Model
import matplotlib.pyplot as plt

IMG_SIZE = 64
BATCH_SIZE = 64


class ConvAE(Model):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.enc1 = Conv2D(16, 3, strides=2, padding='same', activation='relu')
        self.enc2 = Conv2D(32, 3, strides=2, padding='same', activation='relu')
        self.bottleneck = Conv2D(64, 3, strides=2, padding='same', activation='relu')

        self.dec1 = Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')
        self.dec2 = Conv2DTranspose(16, 3, strides=2, padding='same', activation='relu')
        self.output_layer = Conv2DTranspose(3, 3, strides=2, padding='same', activation='sigmoid')

    def call(self, inputs): 
        x = self.enc1(inputs)
        x = self.enc2(x)
        x = self.bottleneck(x)
        x = self.dec1(x)
        x = self.dec2(x)
        return self.output_layer(x)


def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0
    return image, image


def plot_reconstructions(originals, reconstructions, n=8) -> None:
    plt.figure(figsize=(16, 4))
    for i in range(n):
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(originals[i])
        ax.set_title('Original')
        ax.axis('off')

        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(reconstructions[i])
        ax.set_title('Reconstructed')
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def main() -> None:
    (train_ds, test_ds) = tfds.load(
        'stanford_dogs',
        split=['train', 'test'],
        as_supervised=True,
    )

    train_ds = (
        train_ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(1000)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_ds = (
        test_ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    autoenc = ConvAE()
    autoenc.compile(optimizer='adam', loss='mse')

    autoenc.fit(
        train_ds,
        epochs=15,
        validation_data=test_ds,
    )

    for sample_images, _ in test_ds.take(1):
        reconstructed_imgs = autoenc.predict(sample_images[:8])
        plot_reconstructions(sample_images.numpy(), reconstructed_imgs, n=8)


if __name__ == '__main__':
    main()
