from keras.models import Model, Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

class Convolutional(Model):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 2 paired-layers of conv 2d and maxpooling

        self.conv1 = Conv2D(16, (5, 5), strides=(2, 2), activation='relu')
        self.max_pool1 = MaxPooling2D(strides=(2, 2), pool_size=(2, 2))

        self.conv2 = Conv2D(8, (2, 2), activation='relu')
        self.max_pool2 = MaxPooling2D(strides=(2, 2), pool_size=(2, 2))

        # flattening and dense layers 

        self.flatten = Flatten()
        self.hidden_layer = Dense(128, activation='relu')
        self.classifier = Dense(num_classes, activation='softmax')

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.max_pool1(x)
        x = self.conv2(x)
        x = self.max_pool2(x)
        x = self.flatten(x)
        x = self.hidden_layer(x)
        return self.classifier(x)

    def train(self, xtrain, ytrain, epochs, batch_n, validation_n):

        self.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return self.fit(
            xtrain,
            ytrain,
            epochs=epochs,
            batch_size=batch_n,
            validation_split=validation_n
        )

        