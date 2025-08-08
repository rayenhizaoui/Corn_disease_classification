def resize_image(image, target_size):
    """Resize the image to the target size."""
    return tf.image.resize(image, target_size)

def normalize_image(image):
    """Normalize the image to the range [0, 1]."""
    return image / 255.0

def augment_image(image):
    """Apply data augmentation techniques to the image."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    return image

def preprocess_image(image, target_size):
    """Preprocess the image by resizing, normalizing, and augmenting."""
    image = resize_image(image, target_size)
    image = normalize_image(image)
    image = augment_image(image)
    return image

def preprocess_dataset(dataset, target_size):
    """Preprocess a dataset of images."""
    return dataset.map(lambda x, y: (preprocess_image(x, target_size), y))