# Traffic Sign Classification with Neural Networks

## Overview

This project uses TensorFlow and a convolutional neural network (CNN) to classify traffic signs from the German Traffic Sign Recognition Benchmark (GTSRB) dataset. The dataset contains 43 categories of traffic signs, with thousands of labeled images.

The goal was to build a model capable of accurately identifying the category of a traffic sign based on an input image.

## Data Preprocessing

The `load_data` function loads all images from the dataset directories. Each image is:

* Read using OpenCV (`cv2.imread`)
* Resized to 30 × 30 pixels
* Normalized by dividing pixel values by 255.0

This normalization helps the neural network train more efficiently by scaling pixel values to the range [0, 1].

## Model Architecture

I experimented with several neural network architectures, including:

* A simple CNN with one convolutional layer
* A deeper CNN with two convolutional layers
* A three-layer CNN with dropout

The final model performed best and consists of:

1. Convolutional layer with 32 filters (3 × 3), ReLU activation
2. Max-pooling layer (2 × 2)
3. Convolutional layer with 64 filters (3 × 3), ReLU activation
4. Max-pooling layer (2 × 2)
5. Convolutional layer with 128 filters (3 × 3), ReLU activation
6. Max-pooling layer (2 × 2)
7. Flatten layer
8. Dense hidden layer with 128 neurons and ReLU activation
9. Dropout layer (0.5) to reduce overfitting
10. Output layer with 43 neurons and softmax activation

The model was compiled using:

* Optimizer: Adam
* Loss function: Categorical Crossentropy
* Metric: Accuracy

## Results

After training for 10 epochs, the model achieved:

* Training accuracy: approximately 95.3%
* Testing accuracy: approximately 96.5%
* Testing loss: approximately 0.13

These results indicate that the model generalizes well to unseen data.

## Observations

* Adding more convolutional layers significantly improved performance.
* Normalizing image data improved training stability.
* Dropout helped reduce overfitting.
* A shallow network performed worse and achieved lower accuracy.

## Conclusion

The final CNN architecture provides excellent performance for traffic sign classification, achieving over 96% accuracy on the test set. This demonstrates the effectiveness of convolutional neural networks for image recognition tasks, particularly in the context of autonomous driving and computer vision applications.
