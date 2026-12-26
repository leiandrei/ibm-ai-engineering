from keras.models import Model
from keras.layers import Conv2D, BatchNormalization, ReLU, Add

# Resnet arch: conv -> batch -> relu -> conv -> batch -> addition -> relu
class ResNet(Model):

    def __init__(self, filters, kernel_size, 
                 strides, padding='same', *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.filters = filters
        self.kernel_size = self.kernel_size
        self.strides = strides
        self.padding = padding

        self.conv1 = Conv2D(self.filters, self.strides, 
                            self.kernel_size, self.padding)
        self.bn1 = BatchNormalization()
        self.relu1 = ReLU()

        self.conv2 = Conv2D(self.filters, self.strides, 
                            self.kernel_size, self.padding)
        self.bn2 = BatchNormalization()
        self.addition = Add()
        self.relu2 = ReLU()

    def call(self, inputs):
        x = inputs
        for layer in self.main_layers:
            x = layer(x)
        return self.relu2(self.addition([inputs, x]))