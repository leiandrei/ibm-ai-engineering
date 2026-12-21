from keras.models import Model
from keras.layers import Conv2D, MaxPool2D, Dense, Flatten

# vgg architecture of a convolutional network
class VGG(Model):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # pairs of conv2d: 64 -> 128 -> 256, with 3x3 kernel, and 2x2 pool size
        # 1st conv - pooling layer
        self.conv1 = Conv2D(64, (3, 3), activation='relu', input_shape=(64, 64, 3))
        self.conv2 = Conv2D(64, (3, 3), activation='relu')
        self.pool1 = MaxPool2D(pool_size=(2, 2))

        # 2nd conv - pooling layer
        self.conv3 = Conv2D(128, (3, 3), activation='relu')
        self.conv4 = Conv2D(128, (3, 3), activation='relu')
        self.pool2 = MaxPool2D(pool_size=(2, 2))

        # 3rd conv - pool layer
        self.conv5 = Conv2D(256, (3, 3), activation='relu')
        self.conv6 = Conv2D(256, (3, 3), activation='relu')
        self.pool3 = MaxPool2D(pool_size=(2, 2))

        # flattening layer
        self.flattening = Flatten()

        # hidden layers
        self.hidden1 = Dense(512, activation='relu')
        self.hidden2 = Dense(512, activation='relu')
        self.classifer = Dense(10, activation='softmax')

    def build(self, inputs):

        x = inputs
        for layer in self.layers:
            x = layer(x)
        return x